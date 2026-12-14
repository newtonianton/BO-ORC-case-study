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


def test_run_scbo_preserves_feasible_initial_sobol_point():
    """If the initial Sobol batch finds a feasible point and every subsequent TS batch is
    infeasible, ScboState must retain the initial feasible point rather than discarding it."""
    from dataclasses import replace

    import torch

    from orc_bo.scbo import run_scbo

    bo = replace(AppConfig().bo, scbo_n_init=4, batch_size=2, n_candidates=64,
                 tr_length_init=0.1, tr_length_min=0.06)
    calls = {"n": 0}

    def observe(xs):
        calls["n"] += 1
        n = xs.shape[0]
        if calls["n"] == 1:
            y = torch.tensor([[0.05], [0.11], [0.06], [0.04]], dtype=torch.double)
            c = torch.tensor([[1.0, 1.0], [-1.0, -1.0], [1.0, 1.0], [1.0, 1.0]],
                             dtype=torch.double)
            return y, c
        y = torch.full((n, 1), -0.05, dtype=torch.double)
        c = torch.full((n, 2), 5.0, dtype=torch.double)
        return y, c

    _, _, _, state = run_scbo(2, observe, bo, seed_offset=0, n_constraints=2)
    assert (state.best_constraint_values <= 0).all()
    assert math.isclose(state.best_value, 0.11, rel_tol=1e-9)


def test_optimize_operating_conditions_handles_tied_best_eta(simulator, monkeypatch):
    """Tied best_value rows in y must not crash optimize_operating_conditions with a multi-element
    tensor .item() error."""
    from dataclasses import replace

    import torch

    from orc_bo import scbo as scbo_mod
    from orc_bo.scbo import ScboState

    def fake_run_scbo(dim, observe, bo, seed_offset=0, n_constraints=3):
        x = torch.tensor([[0.5, 0.2], [0.6, 0.2], [0.7, 0.1]], dtype=torch.double)
        y = torch.tensor([[0.10], [0.10], [0.10]], dtype=torch.double)
        c = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [5.0, 5.0, 5.0]],
                         dtype=torch.double)
        st = ScboState(dim=dim, batch_size=bo.batch_size, n_constraints=n_constraints,
                       best_value=0.10,
                       best_constraint_values=torch.tensor([-1.0, -1.0, -1.0], dtype=torch.double))
        return x, y, c, st

    monkeypatch.setattr(scbo_mod, "run_scbo", fake_run_scbo)
    bo = replace(AppConfig().bo, grid_polish=False, physical_bounds=False)
    eta, pe, pc = optimize_operating_conditions("R245fa", 3.6e6, 1.0e4, simulator, bo)
    assert math.isclose(eta, 0.10, rel_tol=1e-9)
    assert pe > 0 and pc > 0
