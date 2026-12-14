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
    _grid_polish_module,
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
    bo_raw = replace(AppConfig().bo, grid_polish=False)
    obj, a_m, delta, dp = optimize_module(_Cand, sim, bo_raw)
    assert obj == pytest.approx(PAPER_OBJ, abs=0.35)   # ~3 % of |J*|
    assert a_m < 30.0 and dp < 2.5


def test_shaped_inner_scbo_drives_thickness_down():
    """Under the shaped weights the recovery term dominates, delta becomes identifiable
    (thinner membrane -> more flux -> more recovery), and the optimum must be near-optimal
    against the enumerated ground truth for this polymer (grid value ~1526 at the best pure
    library point; here we use the paper-optimal descriptors, enumerated ~1546)."""
    sim = MembraneSimulator(MembraneConfig())
    bo_raw = replace(AppConfig().bo, grid_polish=False)
    obj, a_m, delta, dp = optimize_module(_Cand, sim, bo_raw)
    assert delta < 0.4
    assert obj > 1300.0


def test_grid_polish_module_is_purely_numerical_and_accurate():
    """Tier-3 numerical 3-D grid polish must find a near-optimal feasible operating point
    through simulator.simulate alone, and return None on an infeasible low-FFV polymer."""
    sim = MembraneSimulator(MembraneConfig())
    polished = _grid_polish_module(PAPER_OPT_WF, sim, AppConfig().bo)
    assert polished is not None
    obj, a_m, delta, dp = polished
    check = sim.simulate(PAPER_OPT_WF, a_m, delta, dp)
    assert check.g_flux <= 0 and check.g_mech <= 0
    assert check.eta == pytest.approx(obj)
    assert delta < 0.2
    assert obj > 1500.0

    # Low free-volume polymer violates min_flux everywhere in the box -> must return None.
    dead_wf = f"{0.10:.10f}|{3.0:.10f}"
    assert _grid_polish_module(dead_wf, sim, AppConfig().bo) is None


def test_optimize_module_respects_grid_polish_flag_and_keeps_max(monkeypatch):
    """grid_polish=False skips _grid_polish_module; grid_polish=True takes max(SCBO, polish)."""
    from orc_bo.systems import membrane as mem_mod
    from orc_bo.scbo import ScboState

    sim = MembraneSimulator(MembraneConfig())
    fake_x = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.double)
    fake_y = torch.tensor([[500.0]], dtype=torch.double)
    fake_c = torch.tensor([[-1.0, -1.0]], dtype=torch.double)
    fake_state = ScboState(
        dim=3, batch_size=1, best_value=500.0,
        best_constraint_values=torch.tensor([-1.0, -1.0], dtype=torch.double),
    )
    monkeypatch.setattr(mem_mod, "run_scbo", lambda *a, **k: (fake_x, fake_y, fake_c, fake_state))

    # grid_polish=False must never invoke _grid_polish_module.
    def fail_if_called(*a, **k):
        raise AssertionError("_grid_polish_module must not be called when grid_polish=False")

    monkeypatch.setattr(mem_mod, "_grid_polish_module", fail_if_called)
    bo_off = replace(AppConfig().bo, grid_polish=False)
    obj_off, *_ = optimize_module(_Cand, sim, bo_off)
    assert obj_off == pytest.approx(500.0)

    # grid_polish=True replaces SCBO when polish is better...
    monkeypatch.setattr(mem_mod, "_grid_polish_module", lambda *a, **k: (1500.0, 100.0, 0.1, 5.0))
    bo_on = replace(AppConfig().bo, grid_polish=True)
    assert optimize_module(_Cand, sim, bo_on) == (1500.0, 100.0, 0.1, 5.0)

    # ...and keeps SCBO when polish is worse.
    monkeypatch.setattr(mem_mod, "_grid_polish_module", lambda *a, **k: (200.0, 100.0, 0.1, 5.0))
    obj_keep, *_ = optimize_module(_Cand, sim, bo_on)
    assert obj_keep == pytest.approx(500.0)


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
