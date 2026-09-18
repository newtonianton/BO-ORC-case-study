"""Tests for the membrane case study (Hammond A.12) and the System seam.

The load-bearing guarantees:

1. **Paper fidelity at the ORIGINAL constants** (w_rec=1, min_flux=1e-6): our white-box
   model reproduces Hammond's reported optimum exactly at his operating point, and our
   inner SCBO recovers it from scratch. The shaped variant (w_rec=1e3, min_flux=4e-5) is a
   documented deviation; this test is what keeps it honest.
2. The property map has the Robeson structure the case study is built on.
3. The shaped library has the engineered structure: a real infeasible fraction and a hole
   no pure polymer occupies (blends must reach into it).
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from orc_bo.config import AppConfig, MembraneConfig, load_config
from orc_bo.systems.membrane import (
    MembraneSimulator,
    black_box_properties,
    load_polymer_library,
    membrane_system,
    optimize_module,
    _blend_descriptors,
    _realize,
)

LIBRARY = Path(__file__).resolve().parents[1] / "orc_bo" / "data" / "polymer_library.csv"

# Hammond A.12 published optimum: minimize -F_A*alpha + 0.1*A_m + 10*dp -> J* = 10.9966
# at (A_m, delta, dp) = (10, 0.1, 1), (FFV, d) = (0.3, 5.13). Our objective is the
# maximized negation, so the target value is -10.9966.
PAPER = MembraneConfig(w_rec=1.0, min_flux=1e-6)
PAPER_OPT_WF = f"{0.3:.10f}|{5.13:.10f}"
PAPER_OBJ = -10.9966


def test_white_box_reproduces_the_papers_optimum_exactly():
    sim = MembraneSimulator(PAPER)
    r = sim.simulate(PAPER_OPT_WF, 10.0, 0.1, 1.0)
    assert r.eta == pytest.approx(PAPER_OBJ, abs=2e-3)
    assert r.g_flux <= 0 and r.g_mech <= 0


class _Cand:  # minimal candidate stub: optimize_module only reads .wf
    wf = PAPER_OPT_WF


def test_inner_scbo_recovers_the_papers_optimum():
    """At the paper's constants the inner SCBO must reproduce Hammond's objective value.

    Only (A_m, dp) are asserted: at the ORIGINAL weights the recovery term is 3e-3 against
    costs of 11, and delta appears in the objective ONLY through that term, so the optimum
    thickness is unidentifiable to any solver at 3e-3 resolution (this degeneracy is exactly
    why the campaign runs the shaped variant). The shaped test below pins delta.
    """
    sim = MembraneSimulator(PAPER)
    obj, a_m, delta, dp = optimize_module(_Cand, sim, AppConfig().bo)
    assert obj == pytest.approx(PAPER_OBJ, abs=0.35)   # ~3 % of |J*|
    assert a_m < 30.0 and dp < 2.5


def test_shaped_inner_scbo_drives_thickness_down():
    """Under the shaped weights the recovery term dominates, delta becomes identifiable
    (thinner membrane -> more flux -> more recovery), and the optimum must be near-optimal
    against the enumerated ground truth for this polymer (grid value ~1526 at the best pure
    library point; here we use the paper-optimal descriptors, enumerated ~1546)."""
    sim = MembraneSimulator(MembraneConfig())
    obj, a_m, delta, dp = optimize_module(_Cand, sim, AppConfig().bo)
    assert delta < 0.4
    assert obj > 1300.0


def test_property_map_has_the_robeson_structure():
    mem = MembraneConfig()
    pa_lo, al_lo, _ = black_box_properties(0.12, 5.0, mem)
    pa_hi, al_hi, _ = black_box_properties(0.28, 5.0, mem)
    assert pa_hi > pa_lo          # permeability rises with free volume...
    assert al_hi < al_lo          # ...selectivity falls: the Robeson trade-off
    # selectivity peaks at the optimal chain spacing d = 5
    _, a4, _ = black_box_properties(0.2, 4.0, mem)
    _, a5, _ = black_box_properties(0.2, 5.0, mem)
    _, a6, _ = black_box_properties(0.2, 6.0, mem)
    assert a5 > a4 and a5 > a6
    # mechanical strength is positive across the whole descriptor box
    for ffv in (0.1, 0.3):
        for d in (3.0, 8.0):
            assert black_box_properties(ffv, d, mem)[2] > 0


def test_library_loads_with_hole_and_infeasible_fraction():
    items = load_polymer_library(LIBRARY)
    assert len(items) == 160
    mem = MembraneConfig()
    sim = MembraneSimulator(mem)
    n_dead = 0
    for it in items:
        ffv, d = _blend_descriptors(it.name, None, 1.0)
        assert 0.1 <= ffv <= 0.3 and 3.0 <= d <= 8.0
        # the engineered hole: no PURE polymer in the high-performance region
        assert not (ffv > 0.24 and 4.2 < d < 5.8)
        # feasibility at the most favourable module design (max dp, min thickness)
        r = sim.simulate(f"{ffv:.10f}|{d:.10f}", mem.area_lo, mem.thickness_lo, mem.dp_hi)
        if r.g_flux > 0:
            n_dead += 1
    assert 0.2 <= n_dead / len(items) <= 0.45, "shaped infeasible fraction drifted"


def test_blends_reach_the_hole_and_stay_in_the_box():
    items = load_polymer_library(LIBRARY)
    config = replace(load_config(), system="membrane")
    feat = torch.eye(len(items), dtype=torch.double)
    cand = _realize("mixture", 0, 1, 0.4, items, feat, config)
    assert cand is not None
    ffv, d = MembraneSimulator.parse_wf(cand.wf)
    assert 0.1 <= ffv <= 0.3 and 3.0 <= d <= 8.0
    # cand.tc/pc carry the targeted properties (log10 P_A, alpha)
    pa, alpha, _ = black_box_properties(ffv, d, config.membrane)
    assert cand.tc == pytest.approx(math.log10(pa))
    assert cand.pc == pytest.approx(alpha)


def test_system_defaults_to_orc():
    assert AppConfig().system == "orc"
    assert load_config().system == "orc"


def test_env_override_selects_membrane(monkeypatch):
    monkeypatch.setenv("ORC_BO_SYSTEM", "membrane")
    assert load_config().system == "membrane"


def test_shaped_constants_match_the_library_generator():
    """The committed library was engineered against these exact constants; if either moves,
    scripts/make_polymer_library.py must be re-run and the library re-verified."""
    mem = MembraneConfig()
    assert mem.w_rec == pytest.approx(1.0e3)
    assert mem.min_flux == pytest.approx(4.0e-5)
