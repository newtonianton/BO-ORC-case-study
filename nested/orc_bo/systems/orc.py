from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from .. import thermo
from ..config import AppConfig, BOConfig
from ..descriptors import feature_matrix
from ..geometry import format_mixture_name
from ..logging_setup import get_logger
from ..orc_model import ORCSimulator
from ..scbo import optimize_operating_conditions_robust
from .base import System

logger = get_logger(__name__)

TKWARGS = {"device": "cpu", "dtype": torch.double}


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


def orc_system() -> System:
    from ..pipelines.common import load_fluids, realize_candidate

    return System(
        name="orc",
        prop_names=("Tc", "Pc"),
        prop_cols=("Tc_K", "Pc_Pa"),
        op_cols=("p_evap_bar", "p_cond_bar"),
        load_library=load_fluids,
        feature_matrix=feature_matrix,
        realize=realize_candidate,
        measure=_measure,
        make_simulator=lambda config: ORCSimulator(
            orc=config.orc, backend=config.thermo.backend),
        inner_optimize=lambda cand, simulator, bo: optimize_operating_conditions_robust(
            cand.wf, cand.pc, cand.ptriple, simulator, bo),
        infeasible_penalty=lambda simulator: simulator.orc.infeasible_penalty,
        is_valid=lambda eta: eta > 0.0,
        target_band=_target_band,
        reports=lambda simulator: [simulator.carnot_report(),
                                   simulator.backend_failure_report()]
        + ([simulator.recuperator_report()] if simulator.orc.use_recuperator else []),
    )
