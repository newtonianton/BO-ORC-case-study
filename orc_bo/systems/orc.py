from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .. import thermo
from ..config import AppConfig, BOConfig
from ..constraints import orc_constraints
from ..descriptors import feature_matrix
from ..geometry import format_mixture_name
from ..logging_setup import get_logger
from ..orc_model import ORCSimulator
from ..pipelines.common import TKWARGS
from ..scbo import _derive_pressure_bounds, optimize_operating_conditions_robust
from .base import System

logger = get_logger(__name__)

OP_DIM = 2

_BOX_CACHE: Dict[Tuple, Optional[torch.Tensor]] = {}
_BOX_NOTES: Dict[str, int] = {
    "boxes": 0, "unusable": 0, "degenerate": 0,
    "p_evap_lo": 0, "p_evap_hi": 0, "p_cond_lo": 0, "p_cond_hi": 0,
}


def reset_box_cache() -> None:
    _BOX_CACHE.clear()
    for key in _BOX_NOTES:
        _BOX_NOTES[key] = 0


def box_report() -> str:
    n = _BOX_NOTES["boxes"]
    if n == 0:
        return "pressure box: no chemical was bounded"
    single = sum(_BOX_NOTES[k] for k in ("p_evap_lo", "p_evap_hi", "p_cond_lo", "p_cond_hi"))
    return (
        f"pressure box: {n} distinct chemical(s) bounded, {_BOX_NOTES['unusable']} unusable, "
        f"{_BOX_NOTES['degenerate']} degenerate (failed closed, not simulated), "
        f"{single} single-bound fallback(s) "
        f"(evap_lo {_BOX_NOTES['p_evap_lo']}, evap_hi {_BOX_NOTES['p_evap_hi']}, "
        f"cond_lo {_BOX_NOTES['p_cond_lo']}, cond_hi {_BOX_NOTES['p_cond_hi']})"
    )


def _note_fallbacks(lo_e: float, hi_e: float, lo_c: float, hi_c: float,
                    ptr_bar: float, pcrit_bar: float) -> bool:
    def same(a: float, b: float) -> bool:
        return abs(a - b) <= 1e-12 * max(1.0, abs(b))

    degenerate = ((same(lo_e, ptr_bar) and same(hi_e, pcrit_bar))
                  or (same(lo_c, ptr_bar) and same(hi_c, pcrit_bar)))
    if degenerate:
        _BOX_NOTES["degenerate"] += 1
        return True
    if same(lo_e, ptr_bar):
        _BOX_NOTES["p_evap_lo"] += 1
    if same(hi_e, pcrit_bar):
        _BOX_NOTES["p_evap_hi"] += 1
    if same(lo_c, ptr_bar):
        _BOX_NOTES["p_cond_lo"] += 1
    if same(hi_c, pcrit_bar):
        _BOX_NOTES["p_cond_hi"] += 1
    return False


def _op_bounds(cand, simulator: ORCSimulator, bo: BOConfig) -> Optional[torch.Tensor]:
    o = simulator.orc
    key = (
        simulator.backend, cand.wf,
        o.t_in_source_c, o.t_in_sink_c, o.pinch_evap_k, o.pinch_cond_k,
        bo.bounds_temp_buffer_k,
    )
    if key in _BOX_CACHE:
        return _BOX_CACHE[key]

    ptr_bar = 1.01 * cand.ptriple / 1e5
    pcrit_bar = 0.99 * cand.pc / 1e5
    if not (math.isfinite(ptr_bar) and math.isfinite(pcrit_bar)) or ptr_bar >= pcrit_bar:
        logger.warning("Unusable pressure envelope for %s: p_triple=%.4g bar, p_crit=%.4g bar",
                       cand.name, ptr_bar, pcrit_bar)
        _BOX_NOTES["unusable"] += 1
        _BOX_CACHE[key] = None
        return None

    lo_e, hi_e, lo_c, hi_c = _derive_pressure_bounds(cand.wf, simulator, bo, ptr_bar, pcrit_bar)
    _BOX_NOTES["boxes"] += 1
    if _note_fallbacks(lo_e, hi_e, lo_c, hi_c, ptr_bar, pcrit_bar):
        logger.warning("Degenerate pressure box for %s: both ends of a variable fell back to "
                       "[p_triple, p_crit], which is ~0.2%% feasible. Failing closed rather "
                       "than spending a simulation on a box known to be dead.", cand.name)
        _BOX_CACHE[key] = None
        return None

    box = torch.tensor([[lo_e, lo_c], [hi_e, hi_c]], **TKWARGS)
    _BOX_CACHE[key] = box
    return box


def _evaluate(cand, u, simulator: ORCSimulator, bo: BOConfig) -> Tuple[float, Tuple[float, ...]]:
    penalty = simulator.orc.infeasible_penalty
    box = _op_bounds(cand, simulator, bo)
    if box is None:
        return penalty, (-1.0, -1.0)

    frac = torch.as_tensor(u, **TKWARGS).reshape(-1).clamp(0.0, 1.0)
    real = box[0] + frac * (box[1] - box[0])
    p_evap_bar, p_cond_bar = float(real[0]), float(real[1])

    if p_cond_bar >= p_evap_bar:
        return penalty, (p_evap_bar, p_cond_bar)
    if not simulator.can_evaluate(cand.wf):
        return penalty, (-1.0, -1.0)

    try:
        result = simulator.simulate(cand.wf, p_evap_bar, p_cond_bar)
    except Exception as exc:
        logger.debug("simulate failed for %s at (%.4g, %.4g) bar: %s",
                     cand.name, p_evap_bar, p_cond_bar, exc)
        return penalty, (p_evap_bar, p_cond_bar)

    order, sink_pinch, source_pinch = orc_constraints(result, p_evap_bar, p_cond_bar)
    if result.eta <= 0 or order > 0 or sink_pinch > 0 or source_pinch > 0:
        return penalty, (p_evap_bar, p_cond_bar)
    return result.eta, (p_evap_bar, p_cond_bar)


def _measure(selection, fluids: List, config: AppConfig) -> Optional[torch.Tensor]:
    j1, j2, x1 = selection
    f1 = fluids[j1]
    f2 = fluids[j2] if j2 is not None else None
    try:
        tc, pc = thermo.critical_properties(
            f1.name, f2.name if f2 else None, x1, config.thermo,
            refprop1=f1.refprop, refprop2=f2.refprop if f2 else None,
        )
    except thermo.ThermoError as exc:
        logger.warning("Property screen failed for %s: %s",
                       format_mixture_name(f1.name, f2.name if f2 else None, x1), exc)
        return None
    if not np.isfinite(tc) or not np.isfinite(pc):
        logger.warning("Property screen: invalid properties for %s",
                       format_mixture_name(f1.name, f2.name if f2 else None, x1))
        return None
    return torch.tensor([tc, pc], **TKWARGS)


def _target_band(normalizer, config: AppConfig):
    ts = config.twostage
    source_k = config.orc.t_in_source_c + 273.15
    obs_tc_lo = float(normalizer.bounds["lower"][0])
    obs_tc_hi = float(normalizer.bounds["upper"][0])
    if ts.use_tc_band:
        tc_lo = max(ts.tc_min_k if ts.tc_min_k is not None else source_k, obs_tc_lo)
        tc_hi = min(ts.tc_max_k if ts.tc_max_k is not None else source_k + 200.0, obs_tc_hi)
        if tc_hi <= tc_lo:
            logger.warning("Operable Tc band collapsed; falling back to full observed Tc range")
            tc_lo, tc_hi = obs_tc_lo, obs_tc_hi
    else:
        tc_lo, tc_hi = obs_tc_lo, obs_tc_hi
    logger.info("Property-target Tc range: [%.1f, %.1f] K (band=%s, source %.1f K)",
                tc_lo, tc_hi, "on" if ts.use_tc_band else "off", source_k)
    pc_bounds = (float(normalizer.bounds["lower"][1]), float(normalizer.bounds["upper"][1]))
    return (tc_lo, tc_hi), pc_bounds


def orc_system(architecture: str = "nested") -> System:
    from ..pipelines.common import load_fluids, realize_candidate

    def _reports(simulator: ORCSimulator) -> List[str]:
        notes = [simulator.carnot_report(), simulator.backend_failure_report()]
        if architecture == "joint":
            notes.append(box_report())
        if simulator.orc.use_recuperator:
            notes.append(simulator.recuperator_report())
        return notes

    def _make_simulator(config: AppConfig) -> ORCSimulator:
        reset_box_cache()
        return ORCSimulator(orc=config.orc, backend=config.thermo.backend)

    return System(
        name="orc",
        prop_names=("Tc", "Pc"),
        prop_cols=("Tc_K", "Pc_Pa"),
        op_cols=("p_evap_bar", "p_cond_bar"),
        op_dim=OP_DIM,
        load_library=load_fluids,
        feature_matrix=feature_matrix,
        realize=realize_candidate,
        measure=_measure,
        make_simulator=_make_simulator,
        inner_optimize=lambda cand, simulator, bo: optimize_operating_conditions_robust(
            cand.wf, cand.pc, cand.ptriple, simulator, bo),
        op_bounds=_op_bounds,
        evaluate=lambda cand, u, simulator, bo: _evaluate(cand, u, simulator, bo),
        infeasible_penalty=lambda simulator: simulator.orc.infeasible_penalty,
        is_valid=lambda eta: eta > 0.0,
        target_band=_target_band,
        reports=_reports,
    )
