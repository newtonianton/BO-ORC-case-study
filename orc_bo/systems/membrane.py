"""The membrane case study (Hammond et al., arXiv 2608.03045, Appendix A.12) as a System.

Integrated design of a gas-separation membrane module and the polymer it is made from.
The library is N synthetic base polymers, each a point in descriptor space
``(FFV, d_spacing)``; a binary blend is the convex combination of its ends' descriptors
(the analogue of REFPROP taking a mole fraction — linear in composition space, nonlinear
through the property map). The measurement map (one "property screen" = one
structure->property evaluation) is Hammond's analytic black-box:

    P_A   = 1000 * exp((FFV - 0.15)/0.05) * (1 + 0.1 * d)      [Barrer]  (permeability)
    alpha = 50 * exp(-(FFV - 0.15)/0.1) * exp(-(d - 5)^2 / 4)            (selectivity)
    sigma = 100 * (0.4 - FFV) * (10 - d)                       [MPa]     (strength)

which encodes the Robeson permeability/selectivity trade-off. The targeted property vector
is ``(log10 P_A, alpha)`` — P_A spans ~76x across the box (exponential in FFV), so the log
keeps min-max normalization from squashing the axis. ``sigma`` is not targeted; it enters
the inner problem's mechanical-stability constraint.

The inner (white-box) problem optimizes the module ``(A_m, delta, dp)`` for a realized
polymer, maximizing

    objective = w_rec * F_A * alpha - 0.1 * A_m - 10 * dp
    F_A = J_A * A_m,   J_A = P_A * dp / delta * 1e-10          [mol/(m^2 s)]

subject to g1: J_A >= min_flux and g2: dp * A_m / sigma <= 100.

SHAPED VARIANT (user-approved 2026-08-13; see CLAUDE.md / plan): Hammond's published
weights make the material worth 0.03 % of the objective (recovery 3.4e-3 vs costs 11.0 at
his own optimum) and leave every polymer feasible somewhere — useless for a material-search
comparison. Two documented deviations, both config knobs: ``w_rec`` (paper: 1) scales the
recovery term to O(costs), and ``min_flux`` (paper: 1e-6) is raised so low-permeability
polymers are genuinely infeasible. ``tests/test_membrane.py`` pins fidelity at the ORIGINAL
values (w_rec=1, min_flux=1e-6): our inner solver must reproduce Hammond's J* = 10.997 at
(A_m, delta, dp) = (10, 0.1, 1).

Validity convention: a feasible membrane can still have a NEGATIVE objective (costs exceed
recovery), so ORC's "eta > 0 = valid" does not transfer. Infeasibility is reported as the
sentinel ``config.membrane.infeasible_penalty`` (far below any reachable objective), and
``System.is_valid`` tests against it.
"""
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
from ..scbo import run_scbo, best_feasible_index
from .base import System

logger = get_logger(__name__)

TKWARGS = {"device": "cpu", "dtype": torch.double}


class MembraneResult(NamedTuple):
    """One module evaluation: objective plus constraint values (feasible when <= 0)."""

    eta: float        # the maximized objective (recorded in the `eta` results column)
    g_flux: float     # min_flux - J_A
    g_mech: float     # dp * A_m / sigma - pressure_area_limit


def black_box_properties(ffv: float, d: float, mem) -> Tuple[float, float, float]:
    """Hammond's f_BB: descriptors -> (P_A [Barrer], alpha, sigma [MPa])."""
    p_a = mem.perm_scale * math.exp((ffv - mem.perm_ffv_ref) / mem.perm_ffv_tau) \
        * (1.0 + mem.perm_d_coef * d)
    alpha = mem.sel_scale * math.exp(-(ffv - mem.perm_ffv_ref) / mem.sel_ffv_tau) \
        * math.exp(-((d - mem.sel_d_center) ** 2) / mem.sel_d_width)
    sigma = mem.strength_scale * (mem.strength_ffv_ref - ffv) * (mem.strength_d_ref - d)
    return p_a, alpha, sigma


class MembraneSimulator:
    """White-box module model. Duck-types the simulator interface the pipelines expect."""

    def __init__(self, mem) -> None:
        self.mem = mem
        self.infeasible_penalty = mem.infeasible_penalty

    @staticmethod
    def parse_wf(wf: str) -> Tuple[float, float]:
        """The candidate's 'working fluid' string is its blended descriptors 'FFV|d'."""
        ffv, d = wf.split("|")
        return float(ffv), float(d)

    def can_evaluate(self, wf: str) -> bool:  # analytic: everything evaluates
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


# ---------------------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------------------

def load_polymer_library(csv_path: Path):
    """Read the committed polymer library CSV (``polymer_id, FFV, d_spacing``).

    Returns Fluid items (name doubling as the backend alias) and fills the module-level
    descriptor table the realize/measure closures read. The pipelines always call
    ``load_library`` before anything else, so the table is in place when needed.
    """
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
    """The representation the GPs see, by ``config.bo.chem_representation``.

    ``"onehot"`` (default): identity over the N polymers -- blends are convex rows, every
    distinct polymer is sqrt(2) from every other, byte-identical to every campaign so far.

    ``"descriptor"``: the two library descriptors ``(FFV, d_spacing)`` min-max scaled to
    ``[0, 1]`` per column. A blend's row is then the (scaled) descriptor average, which IS
    the physics of ``_blend_descriptors`` -- so this representation hands the GP the
    black box's own inputs. It is the "what if the descriptors were free" upper bound
    (the 2026-09-11 ablation), not a cheap encoding: in this testbed the descriptors
    determine everything, and in practice d-spacing costs a diffraction measurement.
    """
    rep = config.bo.chem_representation
    if rep == "onehot":
        return torch.eye(len(items), **TKWARGS)
    if rep == "descriptor":
        raw = torch.tensor([_DESCRIPTORS[f.name] for f in items], **TKWARGS)   # (N, 2)
        lo, hi = raw.min(dim=0).values, raw.max(dim=0).values
        return (raw - lo) / (hi - lo)
    raise ValueError(f"unknown chem_representation {rep!r}; expected 'onehot' or 'descriptor'")


def _prop_vector(ffv: float, d: float, mem) -> torch.Tensor:
    """The targeted 2-D property vector: (log10 P_A, alpha)."""
    p_a, alpha, _ = black_box_properties(ffv, d, mem)
    return torch.tensor([math.log10(p_a), alpha], **TKWARGS)


def _measure(selection, items, config: AppConfig) -> Optional[torch.Tensor]:
    """One property screen: evaluate f_BB at the (blended) descriptors.

    Registered with :func:`thermo.mark_screen` so the RunWriter cost model bills it exactly
    like an ORC screen (once per distinct chemical, failed attempts included -- though the
    analytic map cannot fail).
    """
    j1, j2, x1 = selection
    f1 = items[j1].name
    f2 = items[j2].name if j2 is not None else None
    thermo.mark_screen(f1, f2, x1 if f2 is not None else 1.0)
    ffv, d = _blend_descriptors(f1, f2, x1)
    return _prop_vector(ffv, d, config.membrane)


def _realize(mode: str, j1: int, j2: Optional[int], x1: float, items, feat,
             config: AppConfig):
    """Turn a snapped selection into a Candidate. Analytic, so it cannot fail.

    Mirrors the ORC realize contract: registers the property screen, stores the two targeted
    properties in ``tc``/``pc``, and encodes the design in ``wf`` for the simulator.
    """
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


# ---------------------------------------------------------------------------------------
# Inner problem
# ---------------------------------------------------------------------------------------

def optimize_module(cand, simulator: MembraneSimulator, bo: BOConfig,
                    seed_offset: int = 0) -> Tuple[float, float, float, float]:
    """SCBO over the module design ``(A_m, delta, dp)`` for a realized polymer.

    Same generic trust-region core as the ORC pressures (:func:`orc_bo.scbo.run_scbo`),
    dim=3, two constraints. ``A_m`` and ``delta`` search in log-space (each spans 2 decades);
    ``dp`` is linear. Analytic evaluations make a grid backstop unnecessary.

    Returns ``(objective, A_m, delta, dp)``; the infeasible sentinel with ``(-1,-1,-1)``
    when no feasible module exists for this polymer.
    """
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
    """Retry wrapper mirroring the ORC robust inner call (fresh seeds until feasible)."""
    penalty = simulator.infeasible_penalty
    for attempt in range(bo.scbo_max_retries):
        try:
            result = optimize_module(cand, simulator, bo, seed_offset=attempt)
            if result[0] > penalty:
                return result
        except Exception as exc:  # noqa: BLE001 - GP failures are retried, as in ORC
            logger.warning("Membrane SCBO attempt %d raised %s; retrying", attempt + 1, exc)
    return penalty, -1.0, -1.0, -1.0


def _target_band(normalizer, config: AppConfig):
    """Targets span the observed property ranges (no band prior; mirrors use_tc_band=False)."""
    return ((float(normalizer.bounds["lower"][0]), float(normalizer.bounds["upper"][0])),
            (float(normalizer.bounds["lower"][1]), float(normalizer.bounds["upper"][1])))


def membrane_system(config: AppConfig) -> System:
    """The membrane case study System (select with ``ORC_BO_SYSTEM=membrane``)."""
    return System(
        name="membrane",
        prop_names=("log10PA", "alpha"),
        prop_cols=("log10_PA_barrer", "alpha"),
        op_cols=("A_m_m2", "delta_um", "dp_bar"),
        load_library=load_polymer_library,
        feature_matrix=_feature_matrix,
        realize=_realize,
        measure=_measure,
        make_simulator=lambda cfg: MembraneSimulator(cfg.membrane),
        inner_optimize=optimize_module_robust,
        infeasible_penalty=lambda simulator: simulator.infeasible_penalty,
        # Feasible objectives can be negative here, so validity tests against the sentinel,
        # not zero. Any real objective is bounded below by -(max module cost) >> sentinel.
        is_valid=lambda eta: eta > config.membrane.infeasible_penalty + 1e-6,
        target_band=_target_band,
        reports=lambda simulator: [],
    )
