from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch

from .. import thermo
from ..config import AppConfig, BOConfig
from ..geometry import format_mixture_name
from ..logging_setup import get_logger
from ..pipelines.common import TKWARGS
from ..scbo import best_feasible_index, run_scbo
from .base import System

logger = get_logger(__name__)

OP_DIM = 3


class MembraneResult(NamedTuple):

    eta: float
    g_flux: float
    g_mech: float


def black_box_properties(ffv: float, d: float, mem) -> Tuple[float, float, float]:
    p_a = mem.perm_scale * math.exp((ffv - mem.perm_ffv_ref) / mem.perm_ffv_tau) \
        * (1.0 + mem.perm_d_coef * d)
    alpha = mem.sel_scale * math.exp(-(ffv - mem.perm_ffv_ref) / mem.sel_ffv_tau) \
        * math.exp(-((d - mem.sel_d_center) ** 2) / mem.sel_d_width)
    sigma = mem.strength_scale * (mem.strength_ffv_ref - ffv) * (mem.strength_d_ref - d)
    return p_a, alpha, sigma


class MembraneSimulator:

    def __init__(self, mem) -> None:
        self.mem = mem
        self.infeasible_penalty = mem.infeasible_penalty

    @staticmethod
    def parse_wf(wf: str) -> Tuple[float, float]:
        ffv, d = wf.split("|")
        return float(ffv), float(d)

    def can_evaluate(self, wf: str) -> bool:
        return True

    def simulate(self, wf: str, a_m: float, delta: float, dp: float) -> MembraneResult:
        mem = self.mem
        ffv, d = self.parse_wf(wf)
        p_a, alpha, sigma = black_box_properties(ffv, d, mem)
        j_a = p_a * dp / delta * mem.barrer_si
        recovery = j_a * a_m * alpha
        objective = mem.w_rec * recovery - mem.area_cost * a_m - mem.pressure_cost * dp
        return MembraneResult(
            eta=objective,
            g_flux=mem.min_flux - j_a,
            g_mech=dp * a_m / sigma - mem.pressure_area_limit,
        )


def load_polymer_library(csv_path: Path):
    from ..pipelines.common import Fluid

    items: List = []
    _DESCRIPTORS.clear()
    with open(csv_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            name = row["polymer_id"].strip()
            if not name or name in _DESCRIPTORS:
                continue
            _DESCRIPTORS[name] = (float(row["FFV"]), float(row["d_spacing"]))
            items.append(Fluid(name=name, refprop=name))
    if not items:
        raise RuntimeError(f"No polymers found in {csv_path}")
    return items


_DESCRIPTORS: Dict[str, Tuple[float, float]] = {}


def _blend_descriptors(f1: str, f2: Optional[str], x1: float) -> Tuple[float, float]:
    ffv1, d1 = _DESCRIPTORS[f1]
    if f2 is None:
        return ffv1, d1
    ffv2, d2 = _DESCRIPTORS[f2]
    return x1 * ffv1 + (1.0 - x1) * ffv2, x1 * d1 + (1.0 - x1) * d2


def _feature_matrix(items, config: AppConfig) -> torch.Tensor:
    rep = config.bo.chem_representation
    if rep == "onehot":
        return torch.eye(len(items), **TKWARGS)
    if rep == "descriptor":
        raw = torch.tensor([_DESCRIPTORS[f.name] for f in items], **TKWARGS)
        lo, hi = raw.min(dim=0).values, raw.max(dim=0).values
        return (raw - lo) / (hi - lo)
    raise ValueError(f"unknown chem_representation {rep!r}; expected 'onehot' or 'descriptor'")


def _prop_vector(ffv: float, d: float, mem) -> torch.Tensor:
    p_a, alpha, _ = black_box_properties(ffv, d, mem)
    return torch.tensor([math.log10(p_a), alpha], **TKWARGS)


def _measure(selection, items, config: AppConfig) -> Optional[torch.Tensor]:
    j1, j2, x1 = selection
    f1 = items[j1].name
    f2 = items[j2].name if j2 is not None else None
    thermo.mark_screen(f1, f2, x1 if f2 is not None else 1.0)
    ffv, d = _blend_descriptors(f1, f2, x1)
    return _prop_vector(ffv, d, config.membrane)


def _realize(mode: str, j1: int, j2: Optional[int], x1: float, items, feat,
             config: AppConfig):
    from ..pipelines.common import Candidate

    f1 = items[j1].name
    f2 = items[j2].name if (mode != "pure" and j2 is not None) else None
    if f2 is None:
        thermo.mark_screen(f1, None, 1.0)
        x_feat = feat[j1].clone()
        x1_eff = 1.0
    else:
        thermo.mark_screen(f1, f2, x1)
        x_feat = x1 * feat[j1] + (1.0 - x1) * feat[j2]
        x1_eff = x1
    ffv, d = _blend_descriptors(f1, f2, x1_eff)
    props = _prop_vector(ffv, d, config.membrane)
    name = format_mixture_name(f1, f2, x1_eff)
    return Candidate(j1, j2 if f2 is not None else None, x1_eff, f1, f2, name,
                     wf=f"{ffv:.10f}|{d:.10f}", tc=float(props[0]), pc=float(props[1]),
                     ptriple=0.0, x_feat=x_feat)


def _op_bounds(cand, simulator: MembraneSimulator, bo: BOConfig) -> Optional[torch.Tensor]:
    mem = simulator.mem
    return torch.tensor([[mem.area_lo, mem.thickness_lo, mem.dp_lo],
                         [mem.area_hi, mem.thickness_hi, mem.dp_hi]], **TKWARGS)


def _evaluate(cand, u, simulator: MembraneSimulator, bo: BOConfig
              ) -> Tuple[float, Tuple[float, ...]]:
    penalty = simulator.infeasible_penalty
    box = _op_bounds(cand, simulator, bo)
    frac = torch.as_tensor(u, **TKWARGS).reshape(-1).clamp(0.0, 1.0)

    lo, hi = box[0], box[1]
    a_m = float(torch.exp(math.log(float(lo[0]))
                          + frac[0] * (math.log(float(hi[0])) - math.log(float(lo[0])))))
    delta = float(torch.exp(math.log(float(lo[1]))
                            + frac[1] * (math.log(float(hi[1])) - math.log(float(lo[1])))))
    dp = float(lo[2] + frac[2] * (hi[2] - lo[2]))

    try:
        r = simulator.simulate(cand.wf, a_m, delta, dp)
    except Exception as exc:
        logger.debug("membrane simulate failed for %s at (%.4g, %.4g, %.4g): %s",
                     cand.name, a_m, delta, dp, exc)
        return penalty, (a_m, delta, dp)

    if r.g_flux > 0 or r.g_mech > 0:
        return penalty, (a_m, delta, dp)
    return r.eta, (a_m, delta, dp)


def optimize_module(cand, simulator: MembraneSimulator, bo: BOConfig,
                    seed_offset: int = 0) -> Tuple[float, float, float, float]:
    mem = simulator.mem
    lo = torch.tensor([math.log(mem.area_lo), math.log(mem.thickness_lo), mem.dp_lo],
                      **TKWARGS)
    hi = torch.tensor([math.log(mem.area_hi), math.log(mem.thickness_hi), mem.dp_hi],
                      **TKWARGS)

    def to_real(x_unit: torch.Tensor) -> Tuple[float, float, float]:
        real = lo + (hi - lo) * x_unit
        return float(torch.exp(real[0])), float(torch.exp(real[1])), float(real[2])

    def observe(xs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ys, cs = [], []
        for x in xs:
            a_m, delta, dp = to_real(x)
            r = simulator.simulate(cand.wf, a_m, delta, dp)
            ys.append(r.eta)
            cs.append([r.g_flux, r.g_mech])
        return (torch.tensor(ys, **TKWARGS).unsqueeze(-1),
                torch.tensor(cs, **TKWARGS))

    x, y, c, state = run_scbo(3, observe, bo, seed_offset=seed_offset, n_constraints=2)

    if (state.best_constraint_values <= 0).all():
        idx = best_feasible_index(y.squeeze(-1), c)
        a_m, delta, dp = to_real(x[idx])
        return float(y[idx].item()), a_m, delta, dp
    return mem.infeasible_penalty, -1.0, -1.0, -1.0


def optimize_module_robust(cand, simulator: MembraneSimulator, bo: BOConfig
                           ) -> Tuple[float, float, float, float]:
    penalty = simulator.infeasible_penalty
    for attempt in range(bo.scbo_max_retries):
        try:
            result = optimize_module(cand, simulator, bo, seed_offset=attempt)
            if result[0] > penalty:
                return result
        except Exception as exc:
            logger.warning("Membrane SCBO attempt %d raised %s; retrying", attempt + 1, exc)
    return penalty, -1.0, -1.0, -1.0


def _target_band(normalizer, config: AppConfig):
    return ((float(normalizer.bounds["lower"][0]), float(normalizer.bounds["upper"][0])),
            (float(normalizer.bounds["lower"][1]), float(normalizer.bounds["upper"][1])))


def membrane_system(config: AppConfig) -> System:
    return System(
        name="membrane",
        prop_names=("log10PA", "alpha"),
        prop_cols=("log10_PA_barrer", "alpha"),
        op_cols=("A_m_m2", "delta_um", "dp_bar"),
        op_dim=OP_DIM,
        load_library=load_polymer_library,
        feature_matrix=_feature_matrix,
        realize=_realize,
        measure=_measure,
        make_simulator=lambda cfg: MembraneSimulator(cfg.membrane),
        inner_optimize=optimize_module_robust,
        op_bounds=_op_bounds,
        evaluate=lambda cand, u, simulator, bo: _evaluate(cand, u, simulator, bo),
        infeasible_penalty=lambda simulator: simulator.infeasible_penalty,
        is_valid=lambda eta: eta > config.membrane.infeasible_penalty + 1e-6,
        target_band=_target_band,
        reports=lambda simulator: [],
    )
