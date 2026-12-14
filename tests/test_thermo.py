"""Tests for the thermodynamic property layer (HEOS pure props, REFPROP-only mixtures)."""
from __future__ import annotations

import math

import pytest

from orc_bo import thermo
from orc_bo.config import ThermoConfig


def test_parse_pure_fluid():
    assert thermo.parse_fluid_string("REFPROP::R134a") == ("R134a", None)
    assert thermo.parse_fluid_string("R134a") == ("R134a", None)


def test_parse_mixture_normalizes_fractions():
    fluid_str, fracs = thermo.parse_fluid_string("REFPROP::R32[0.6]&R125[0.2]")
    assert fluid_str == "R32&R125"
    assert fracs is not None
    assert math.isclose(sum(fracs), 1.0)
    assert math.isclose(fracs[0], 0.75)  # 0.6 / (0.6 + 0.2)


def test_pure_critical_properties_heos():
    tc, pc = thermo.pure_critical_properties("R134a", "HEOS")
    assert 370 < tc < 378  # ~374 K
    assert 4.0e6 < pc < 4.1e6


def test_saturation_pressure_at_temperature_heos():
    # R134a boils at ~247 K at 1 atm (101325 Pa); a known reference point.
    p = thermo.saturation_pressure_at_temperature("R134a", 247.0, "HEOS", quality=0.0)
    assert 0.9e5 < p < 1.1e5


def test_saturation_pressure_monotonic_in_temperature():
    # Saturation pressure increases with temperature -- a basic physical sanity check
    # the SCBO bounds derivation (orc_bo.scbo._derive_pressure_bounds) relies on.
    p_lo = thermo.saturation_pressure_at_temperature("R245fa", 300.0, "HEOS")
    p_hi = thermo.saturation_pressure_at_temperature("R245fa", 350.0, "HEOS")
    assert p_lo < p_hi


def test_saturation_pressure_raises_outside_valid_range():
    with pytest.raises(thermo.ThermoError):
        thermo.saturation_pressure_at_temperature("R134a", 10.0, "HEOS")  # far below triple point


def test_critical_properties_pure_passthrough():
    cfg = ThermoConfig(backend="HEOS")
    tc, pc = thermo.critical_properties("R134a", None, 1.0, cfg)
    tc_ref, pc_ref = thermo.pure_critical_properties("R134a", "HEOS")
    assert tc == tc_ref and pc == pc_ref


def test_mixture_without_refprop_raises():
    # No mixing-rule fallback exists: mixtures on a non-REFPROP backend must raise.
    cfg = ThermoConfig(backend="HEOS")
    with pytest.raises(RuntimeError):
        thermo.critical_properties("R32", "R125", 0.5, cfg)


def test_a_failed_screen_is_charged_and_reported():
    # Cost policy (changed 2026-08-07): a screen is the ATTEMPT to characterise a chemical, so
    # an attempt that comes back empty is still charged -- the lab effort was spent. A mixture
    # on a non-REFPROP backend cannot be evaluated (no mixing-rule fallback), raises, and counts.
    # The chemical is recorded either way, so a retry is free like any other repeat.
    thermo.reset_screen_count()
    cfg = ThermoConfig(backend="HEOS")
    with pytest.raises(RuntimeError):
        thermo.critical_properties("R32", "R125", 0.5, cfg)
    assert thermo.screen_count() == 1            # the attempt is billed
    assert thermo.failed_screen_count() == 1     # and identifiable as a failure
    with pytest.raises(RuntimeError):
        thermo.critical_properties("R32", "R125", 0.5, cfg)
    assert thermo.screen_count() == 1            # retrying the same pair is free
    thermo.critical_properties("R134a", None, 1.0, cfg)
    assert thermo.screen_count() == 2            # successful screen counts too
    assert thermo.failed_screen_count() == 1


@pytest.mark.refprop
def test_refprop_mixture_matches_within_tolerance():
    cfg = ThermoConfig(backend="REFPROP")
    tc, pc = thermo.critical_properties("R32", "R125", 0.5, cfg)
    # REFPROP mixture critical point should be physically sensible.
    assert 330 < tc < 355
    assert 3.5e6 < pc < 5.9e6


def test_h_isentropic_superheated_fallback_matches_direct(monkeypatch):
    """When direct (P, S) fails on a dry fluid's superheated turbine exhaust, the bisection
    fallback must bracket in the superheated vapor region instead of clamping into the dome."""
    import CoolProp.CoolProp as CP

    wf = "n-Pentane"
    st = thermo.make_abstract_state(wf, "HEOS")
    st.update(CP.PQ_INPUTS, 8.0e5, 1)
    s_in = st.smass()
    p_cond = 1.0e5
    h_direct = thermo.h_isentropic_from_s_p(s_in, p_cond, wf, "HEOS", "turbine")

    st.update(CP.PQ_INPUTS, p_cond, 1)
    assert s_in > st.smass(), "n-Pentane expansion 8->1 bar should be superheated"

    real_make = thermo.make_abstract_state

    class _NoPSState:
        def __init__(self, inner):
            self._inner = inner

        def update(self, pair, a, b):
            if pair == CP.PSmass_INPUTS:
                raise ValueError("forced PSmass failure")
            return self._inner.update(pair, a, b)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(thermo, "make_abstract_state",
                        lambda *a, **k: _NoPSState(real_make(*a, **k)))
    h_fallback = thermo.h_isentropic_from_s_p(s_in, p_cond, wf, "HEOS", "turbine")
    assert math.isclose(h_fallback, h_direct, rel_tol=1e-5, abs_tol=1.0)
