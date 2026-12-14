"""Golden-value and behavioral tests for the ORC simulation (HEOS backend)."""
from __future__ import annotations

import math
import warnings

import pytest

from orc_bo.orc_model import ORCSimulator, SimulationResult


@pytest.fixture(scope="module")
def simulator() -> ORCSimulator:
    return ORCSimulator(backend="HEOS")


def test_golden_orc_values_reproduce(simulator, golden):
    """The refactored simulation reproduces the captured golden efficiencies/pinches."""
    assert golden["backend"] == "HEOS"
    for case in golden["orc"]:
        result = simulator.simulate(case["wf"], case["p_evap"], case["p_cond"])
        assert math.isclose(result.eta, case["eta"], rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(result.sink_pinch, case["sink_pinch"], rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(result.source_pinch, case["source_pinch"], rel_tol=1e-9, abs_tol=1e-9)


def test_result_is_indexable_and_named(simulator):
    result = simulator.simulate("R134a", 23.0, 4.0)
    assert isinstance(result, SimulationResult)
    assert result[0] == result.eta
    assert result[1] == result.sink_pinch
    assert result[2] == result.source_pinch


def test_condenser_above_evaporator_is_infeasible(simulator):
    result = simulator.simulate("R134a", 4.0, 23.0)  # p_cond > p_evap
    assert result.eta == simulator.orc.infeasible_penalty


def test_unknown_fluid_returns_penalty(simulator):
    result = simulator.simulate("NotAFluid", 10.0, 1.0)
    assert result.eta == simulator.orc.infeasible_penalty


def test_efficiency_within_physical_bounds(simulator):
    result = simulator.simulate("Propane", 18.0, 3.0)
    assert 0.0 <= result.eta <= simulator.orc.eta_max


def test_recuperator_off_by_default(simulator):
    assert simulator.orc.use_recuperator is False


def test_enabling_the_recuperator_warns_that_it_is_deprecated():
    """The recuperator is deprecated (campaigns run the plain subcritical cycle), but the code
    path is retained for ``scripts/validate_chys.py`` -- Chys et al. Table 4 is a recuperated
    cycle, so deleting it would delete the project's only external validation of the model.
    A caller that switches it on must hear about it, whichever route they take."""
    from orc_bo.config import ORCConfig, load_config

    with pytest.warns(DeprecationWarning, match="use_recuperator is deprecated"):
        ORCSimulator(orc=ORCConfig(use_recuperator=True), backend="HEOS")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ORC_BO_RECUPERATOR", "1")
        with pytest.warns(DeprecationWarning, match="use_recuperator is deprecated"):
            assert load_config().orc.use_recuperator is True


def test_disabling_the_recuperator_is_silent():
    """Only *enabling* the deprecated path is noisy; the supported setting must stay quiet or
    every campaign log fills with a warning about a feature it is not using."""
    from orc_bo.config import load_config

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ORC_BO_RECUPERATOR", "0")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            assert load_config().orc.use_recuperator is False


def test_recuperator_raises_efficiency():
    """With the recuperator on, efficiency must be at least as high (strictly higher for a
    fluid with superheated turbine exhaust). Note: with the full-profile pinch, the recuperator
    changes the evaporator inlet (and, by the same heat, the condenser inlet), so the pinch
    margins may shift too -- they are no longer recuperator-independent.

    Deprecated, but still pinned: ``validate_chys.py`` depends on this path being correct."""
    from orc_bo.config import ORCConfig

    base = ORCSimulator(orc=ORCConfig(use_recuperator=False), backend="HEOS")
    with pytest.warns(DeprecationWarning):
        recup = ORCSimulator(orc=ORCConfig(use_recuperator=True), backend="HEOS")
    # Toluene at a feasible operating point: a dry fluid, superheated turbine exhaust ->
    # real recuperator benefit.
    p_evap, p_cond = 1.3, 0.1
    r0 = base.simulate("Toluene", p_evap, p_cond)
    r1 = recup.simulate("Toluene", p_evap, p_cond)
    if r0.eta > 0:  # only compare where the base cycle is feasible
        assert r1.eta >= r0.eta - 1e-9
        assert r1.eta > r0.eta  # Toluene's exhaust is hot enough to give a real benefit


def test_feasible_point_respects_local_carnot(simulator):
    """A legitimate cycle's eta stays below Carnot between its own dew/bubble temps."""
    import CoolProp.CoolProp as CP

    from orc_bo import thermo

    result = simulator.simulate("Propane", 18.0, 3.0)
    state = thermo.make_abstract_state("Propane", "HEOS")
    state.update(CP.PQ_INPUTS, 18.0e5, 1)
    t_max = state.T()
    state.update(CP.PQ_INPUTS, 3.0e5, 0)
    t_min = state.T()
    assert 0.0 < result.eta < 1.0 - t_min / t_max


@pytest.mark.refprop
@pytest.mark.parametrize(
    "wf, p_evap_bar, p_cond_bar",
    [
        # Regression: butene+HeavyWater mixtures where REFPROP's estimated interaction
        # parameters produce an inconsistent two-phase surface, so the (P,S) turbine
        # flash fabricates a huge enthalpy drop across a ~1.2 pressure ratio (recorded
        # etas of 0.24-0.27, versus a per-point Carnot bound of ~0.02-0.03). Observed in
        # campaign_v2/twostage_mixture/seed_023 and hard_library/cull20/twostage_mixture
        # seeds 018 and 041; they slipped under the global (source vs sink) ceiling.
        ("REFPROP::cis-2-Butene[0.71]&HeavyWater[0.29]", 12.230524380412989, 10.042214148393862),
        ("REFPROP::trans-2-Butene[0.72]&HeavyWater[0.28]", 12.27324597330332, 11.377586286875228),
        ("REFPROP::HeavyWater[0.28]&cis-2-Butene[0.72]", 9.044487650200923, 7.514707093799692),
    ],
)
def test_d2o_butene_impossible_eta_rejected(wf, p_evap_bar, p_cond_bar):
    """Physically impossible efficiencies from corrupt D2O-mixture surfaces are rejected."""
    sim = ORCSimulator(backend="REFPROP")
    result = sim.simulate(wf, p_evap_bar, p_cond_bar)
    assert result.eta == sim.orc.infeasible_penalty
    assert sim.n_simulations == 1
