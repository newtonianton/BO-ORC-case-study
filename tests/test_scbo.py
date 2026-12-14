"""Tests for the SCBO inner-loop optimizer's search-space parametrization.

Covers the physically-derived pressure bounds (:func:`orc_bo.scbo._derive_pressure_bounds`)
and the log-pressure reparametrization, both via :class:`~orc_bo.config.BOConfig` toggles.
No prior test file covered :mod:`orc_bo.scbo` at all before this one.
"""
from __future__ import annotations

import math

import pytest

from orc_bo.config import AppConfig
from orc_bo.orc_model import ORCSimulator
from orc_bo.scbo import _derive_pressure_bounds, optimize_operating_conditions
from orc_bo import thermo


@pytest.fixture(scope="module")
def simulator() -> ORCSimulator:
    return ORCSimulator(backend="HEOS")


def _pure_bounds_bar(fluid: str) -> tuple[float, float, float]:
    """``(wf, ptr_bar, pcrit_bar)`` for a pure HEOS fluid, matching realize_candidate's path."""
    _, pcrit = thermo.pure_critical_properties(fluid, "HEOS")
    ptriple = thermo.triple_pressure(fluid, "HEOS")
    return fluid, 1.01 * ptriple / 1e5, 0.99 * pcrit / 1e5


def test_derive_pressure_bounds_tighter_than_generic(simulator):
    """The physically-derived range should be a strict sub-range of the generic one for a
    well-behaved fluid (R245fa: known feasible under default pinch, see Table-4 validation)."""
    wf, ptr_bar, pcrit_bar = _pure_bounds_bar("R245fa")
    config = AppConfig()
    p_evap_lo, p_evap_hi, p_cond_lo, p_cond_hi = _derive_pressure_bounds(
        wf, simulator, config.bo, ptr_bar, pcrit_bar
    )
    # Strictly narrower than the generic triple-to-critical range on at least one side.
    assert (p_evap_lo, p_evap_hi) != (ptr_bar, pcrit_bar)
    assert (p_cond_lo, p_cond_hi) != (ptr_bar, pcrit_bar)
    # p_cond in particular should be pulled well below the critical pressure (it sits at a
    # median of ~3% of the generic range empirically).
    assert p_cond_hi < 0.5 * pcrit_bar


def test_derive_pressure_bounds_ordering(simulator):
    """Every derived range must satisfy lo < hi and stay within [ptr_bar, pcrit_bar]."""
    config = AppConfig()
    for fluid in ("R245fa", "Propane", "Toluene"):
        wf, ptr_bar, pcrit_bar = _pure_bounds_bar(fluid)
        p_evap_lo, p_evap_hi, p_cond_lo, p_cond_hi = _derive_pressure_bounds(
            wf, simulator, config.bo, ptr_bar, pcrit_bar
        )
        assert ptr_bar <= p_evap_lo < p_evap_hi <= pcrit_bar
        assert ptr_bar <= p_cond_lo < p_cond_hi <= pcrit_bar


def test_derive_pressure_bounds_falls_back_gracefully(simulator):
    """An unbuildable working-fluid string must not raise -- every bound falls back to the
    generic physical extreme instead."""
    config = AppConfig()
    ptr_bar, pcrit_bar = 1e-3, 40.0
    p_evap_lo, p_evap_hi, p_cond_lo, p_cond_hi = _derive_pressure_bounds(
        "NotARealFluid", simulator, config.bo, ptr_bar, pcrit_bar
    )
    assert (p_evap_lo, p_evap_hi) == (ptr_bar, pcrit_bar)
    assert (p_cond_lo, p_cond_hi) == (ptr_bar, pcrit_bar)


@pytest.mark.parametrize("log_pressure_scale", [True, False])
@pytest.mark.parametrize("physical_bounds", [True, False])
def test_optimize_operating_conditions_smoke(simulator, log_pressure_scale, physical_bounds):
    """optimize_operating_conditions must run to completion (not raise, not hang) under all
    four combinations of the new toggles, on a fluid known to have a real feasible point."""
    from dataclasses import replace

    config = AppConfig()
    bo = replace(config.bo, log_pressure_scale=log_pressure_scale, physical_bounds=physical_bounds)
    wf, ptr_bar, pcrit_bar = _pure_bounds_bar("R245fa")
    pcrit_pa, ptriple_pa = pcrit_bar / 0.99 * 1e5, ptr_bar / 1.01 * 1e5

    eta, p_evap_bar, p_cond_bar = optimize_operating_conditions(
        wf, pcrit_pa, ptriple_pa, simulator, bo, seed_offset=0
    )
    assert math.isfinite(eta)
    if eta > 0:
        assert ptr_bar <= p_cond_bar < p_evap_bar <= pcrit_bar
