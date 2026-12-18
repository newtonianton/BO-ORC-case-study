"""Tests for the joint architecture: process variables are outer search dimensions.

These pin the properties that separate joint/ from nested/. The nested tree solves the
operating point per chemical with an inner SCBO; here it is part of one BO loop over
(chemicals, process variables), which changes what a search space looks like, what a
"screen" counts, and when a chemical may be revisited.
"""
from __future__ import annotations

import csv
import math

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from orc_bo.config import AppConfig, apply_tier, load_config
from orc_bo.pipelines import common as common_mod
from orc_bo.pipelines import onestage as onestage_mod
from orc_bo.pipelines import twostage as twostage_mod
from orc_bo.pipelines.common import Candidate
from orc_bo.pipelines.twostage import _refine_operating_point
from orc_bo.systems import build_system
from orc_bo.systems import orc as orc_system_mod
from orc_bo.targeting import fit_target_gp
from orc_bo import thermo

DATA_CSV = Path(__file__).resolve().parents[1] / "orc_bo" / "data" / "Joback_Refrigerants.csv"


def _heos_config(**bo_kwargs) -> AppConfig:
    base = AppConfig()
    bo_kwargs.setdefault("architecture", "joint")
    return replace(base,
                   bo=replace(base.bo, **bo_kwargs),
                   thermo=replace(base.thermo, backend="HEOS"))


def _varying_evaluate(cand, u, sim, bo):
    """A stub with per-chemical variation. A CONSTANT stub would trip the zero-variance guard
    and route proposals through Sobol instead of the acquisition, which is not what the tests
    using this are about."""
    return 0.05 + 1e-4 * (hash(cand.wf) % 97), (5.0, 1.0)


def _hexane(cfg: AppConfig):
    system = build_system(cfg)
    fluids = system.load_library(DATA_CSV)
    feat = system.feature_matrix(fluids, cfg)
    idx = {f.name: i for i, f in enumerate(fluids)}
    cand = system.realize("pure", idx["n-Hexane"], None, 1.0, fluids, feat, cfg)
    return system, system.make_simulator(cfg), cand


def test_orc_op_bounds_are_ordered_and_inside_the_physical_envelope():
    """The derived box must sit inside the fluid's own triple-to-critical envelope, with
    lo < hi on both variables. A box escaping the envelope would ask the simulator for
    states the fluid cannot occupy."""
    cfg = _heos_config()
    system, simulator, cand = _hexane(cfg)
    box = system.op_bounds(cand, simulator, cfg.bo)

    assert box.shape == (2, system.op_dim)
    ptr_bar, pcrit_bar = 1.01 * cand.ptriple / 1e5, 0.99 * cand.pc / 1e5
    for dim in range(system.op_dim):
        lo, hi = float(box[0][dim]), float(box[1][dim])
        assert lo < hi
        assert ptr_bar <= lo and hi <= pcrit_bar


def test_fractions_map_linearly_onto_the_box_corners():
    """u is a position in the chemical's own window, interpolated LINEARLY in pressure (the
    measured choice: linear beat log on feasibility, smoothness and a real qLogEI loop)."""
    cfg = _heos_config()
    system, simulator, cand = _hexane(cfg)
    box = system.op_bounds(cand, simulator, cfg.bo)

    lo = torch.zeros(system.op_dim, dtype=torch.double)
    hi = torch.ones(system.op_dim, dtype=torch.double)
    _, op_lo = system.evaluate(cand, lo, simulator, cfg.bo)
    _, op_hi = system.evaluate(cand, hi, simulator, cfg.bo)
    mid = system.evaluate(cand, 0.5 * torch.ones(system.op_dim, dtype=torch.double),
                          simulator, cfg.bo)[1]

    for dim in range(system.op_dim):
        assert op_lo[dim] == float(box[0][dim])
        assert op_hi[dim] == float(box[1][dim])
        assert abs(mid[dim] - 0.5 * (float(box[0][dim]) + float(box[1][dim]))) < 1e-9


def test_pressure_ordering_violation_is_rejected_without_a_simulation(monkeypatch):
    """p_cond >= p_evap is knowable from the proposal alone, so it must cost no simulator
    call. The evaluation is still charged by the pipeline -- that is the pot invariant in
    test_cost_model -- but the expensive part is skipped."""
    cfg = _heos_config()
    system, simulator, cand = _hexane(cfg)

    calls = {"n": 0}
    real_simulate = simulator.simulate

    def counting_simulate(*a, **k):
        calls["n"] += 1
        return real_simulate(*a, **k)

    monkeypatch.setattr(simulator, "simulate", counting_simulate)

    # Bottom of the evaporator range against the top of the condenser range: for any fluid
    # whose two ranges overlap this inverts the cycle.
    u = torch.tensor([0.0, 1.0], dtype=torch.double)
    eta, (p_evap, p_cond) = system.evaluate(cand, u, simulator, cfg.bo)

    assert p_cond >= p_evap
    assert not system.is_valid(eta)
    assert eta == simulator.orc.infeasible_penalty
    assert calls["n"] == 0


def test_op_bounds_are_cached_per_chemical():
    """Revisiting a chemical is now routine, and deriving its box costs four saturation
    lookups, so the box must be computed once per chemical rather than per evaluation."""
    cfg = _heos_config()
    system, simulator, cand = _hexane(cfg)
    orc_system_mod.reset_box_cache()

    first = system.op_bounds(cand, simulator, cfg.bo)
    second = system.op_bounds(cand, simulator, cfg.bo)
    assert first is second


def test_onestage_searches_chemistry_and_process_variables_jointly(tmp_path, monkeypatch):
    """The acquisition box spans feat_dim + op_dim. In nested/ it is feat_dim alone: the
    process variables never enter the outer search."""
    seen = {}
    real_optimize_acqf = onestage_mod.optimize_acqf

    def capture(*args, **kwargs):
        seen["width"] = kwargs["bounds"].shape[-1]
        return real_optimize_acqf(*args, **kwargs)

    monkeypatch.setattr(onestage_mod, "optimize_acqf", capture)
    monkeypatch.setattr(orc_system_mod, "_evaluate", _varying_evaluate)

    cfg = _heos_config(cost_budget=6.0, process_cost=10.0, lab_cost=0.0)
    onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=3,
                              outdir=tmp_path, config=cfg)

    system = build_system(cfg)
    fluids = system.load_library(DATA_CSV)
    feat_dim = system.feature_matrix(fluids, cfg).shape[1]
    assert seen["width"] == feat_dim + system.op_dim


def test_a_chemical_may_be_revisited_at_a_different_operating_point(tmp_path, monkeypatch):
    """The single easiest thing to regress. nested/ excludes already-evaluated chemicals from
    the snap, which under joint search would strand every chemical at the one operating point
    it happened to be tried at -- and would exhaust the library in |library| evaluations."""
    exclusions = []
    real_snap = onestage_mod.snap_selection

    def capture_snap(mode, x_suggest, feat, evaluated, *a, **k):
        exclusions.append(set(evaluated))
        return real_snap(mode, x_suggest, feat, evaluated, *a, **k)

    monkeypatch.setattr(onestage_mod, "snap_selection", capture_snap)
    monkeypatch.setattr(orc_system_mod, "_evaluate", _varying_evaluate)

    cfg = _heos_config(cost_budget=8.0, process_cost=10.0, lab_cost=0.0)
    onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=3,
                              outdir=tmp_path, config=cfg)

    # The initial design legitimately excludes its own earlier draws so it does not spend the
    # init budget on one fluid; the OPT proposals must not exclude anything.
    assert exclusions, "snap_selection was never reached"
    assert exclusions[-1] == set(), "the OPT loop must not exclude already-evaluated chemicals"


def test_refining_the_operating_point_beats_carrying_the_proposal_forward():
    """Two-stage picks (property target, operating point) jointly, then targeting returns a
    chemical that is generally NOT at the target. Re-solving for the operating point against
    the chemical actually obtained is free, and must beat keeping the proposal's."""
    torch.manual_seed(0)
    cfg = _heos_config()
    system, simulator, cand = _hexane(cfg)

    # A surrogate over (properties, operating point) with a known optimum at u = (0.6, 0.3).
    # Values must be valid ORC efficiencies (> 0) so EI is actually evaluated.
    y_norm = torch.tensor([0.4, 0.55], dtype=torch.double)
    u_train = torch.rand(48, 2, dtype=torch.double)
    optimum = torch.tensor([0.6, 0.3], dtype=torch.double)
    y_train = (0.12 - 0.1 * ((u_train - optimum) ** 2).sum(dim=1)).reshape(-1, 1)
    x_train = torch.cat([y_norm.expand(48, -1), u_train], dim=1)
    gpr2 = fit_target_gp(x_train, y_train)

    bad_fallback = torch.tensor([0.05, 0.95], dtype=torch.double)
    refined = _refine_operating_point(None, None, gpr2, float(y_train.max()) - 0.005,
                                      y_norm, 2, system, bad_fallback)

    assert refined.shape == (2,)
    assert torch.all((refined >= 0) & (refined <= 1))
    assert torch.norm(refined - optimum) < 0.15
    assert torch.norm(refined - optimum) < torch.norm(bad_fallback - optimum)


def test_refinement_falls_back_when_there_is_nothing_to_refine_against():
    """Before either surrogate exists there is no signal to choose an operating point, so the
    proposal's own value must be kept rather than an arbitrary grid point."""
    cfg = _heos_config()
    system, _, _ = _hexane(cfg)
    fallback = torch.tensor([0.11, 0.22], dtype=torch.double)
    out = _refine_operating_point(None, None, None, 0.1, torch.tensor([0.5, 0.5],
                                  dtype=torch.double), 2, system, fallback)
    assert torch.equal(out, fallback)


def test_a_degenerate_box_fails_closed_without_a_simulation(monkeypatch):
    """When both ends of a variable fall back to [p_triple, p_crit] the box is the ~0.2%-feasible
    one, spanning up to 10 orders of magnitude. Simulating in it wastes the call and inflates
    that chemical's ordering-violation rate to ~50%, so it must fail closed instead. The
    chemical is still drawn and still charged, so joint's pool stays identical to nested's."""
    cfg = _heos_config()
    system, simulator, cand = _hexane(cfg)
    orc_system_mod.reset_box_cache()

    ptr_bar, pcrit_bar = 1.01 * cand.ptriple / 1e5, 0.99 * cand.pc / 1e5
    monkeypatch.setattr(orc_system_mod, "_derive_pressure_bounds",
                        lambda *a, **k: (ptr_bar, pcrit_bar, ptr_bar, pcrit_bar))

    calls = {"n": 0}
    real_simulate = simulator.simulate

    def counting_simulate(*a, **k):
        calls["n"] += 1
        return real_simulate(*a, **k)

    monkeypatch.setattr(simulator, "simulate", counting_simulate)

    assert system.op_bounds(cand, simulator, cfg.bo) is None
    eta, _ = system.evaluate(cand, torch.tensor([0.5, 0.2], dtype=torch.double),
                             simulator, cfg.bo)
    assert eta == simulator.orc.infeasible_penalty
    assert calls["n"] == 0
    assert "1 degenerate" in orc_system_mod.box_report()


def test_a_zero_variance_gp_draws_sobol_instead_of_a_flat_acquisition(tmp_path, monkeypatch):
    """If every evaluation returns the same value the GP has no variance, the acquisition is
    flat, and its argmax saturates coordinates at the box corners -- which makes snap_to_mixture
    return exactly x1 = 0.5 every time and the run degenerates into one repeated proposal.
    Measured: 5/5 equimolar snaps with an all-penalty init against 1/5 with one feasible point.
    At n_init=20 this affects ~0.8% of mixture seeds, so the guard is insurance, not a hot path.
    """
    penalty = AppConfig().orc.infeasible_penalty
    monkeypatch.setattr(orc_system_mod, "_evaluate", lambda *a, **k: (penalty, (5.0, 1.0)))

    called = {"acqf": 0}
    real_optimize_acqf = onestage_mod.optimize_acqf

    def capture(*args, **kwargs):
        called["acqf"] += 1
        return real_optimize_acqf(*args, **kwargs)

    monkeypatch.setattr(onestage_mod, "optimize_acqf", capture)

    # Pure mode: mixtures are REFPROP-only, and the guard does not depend on the mode.
    cfg = _heos_config(cost_budget=10.0, process_cost=10.0, lab_cost=0.0)
    result = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=3,
                                       outdir=tmp_path, config=cfg)

    assert called["acqf"] == 0, "a flat acquisition must not be optimised"
    # The run still spends its budget, and on varied chemicals rather than one repeated snap.
    assert len(result.sequence) == 10
    assert len(set(result.sequence)) > 1, "proposals collapsed to a single repeated candidate"


def test_gpr2_is_fitted_on_failed_evaluations_too():
    """In nested, GPR2 modelled eta over PROPERTY space and an infeasible chemical had no
    meaningful eta, so only valid points were fitted. In joint, feasibility is a function of
    the operating point you chose, so a failed point is a real measurement of the surface being
    modelled. Excluding them leaves expected improvement high at points already measured, and
    the loop re-proposes them forever: a completed 400-evaluation two-stage run spent 265 of
    its evaluations re-reading identical (chemical, p_evap, p_cond) triples, against one-stage's
    zero -- one-stage's GP sees every observation, penalties included."""
    torch.manual_seed(0)
    cfg = _heos_config()
    system, _, _ = _hexane(cfg)
    penalty = cfg.orc.infeasible_penalty

    y_norm = torch.tensor([0.4, 0.55], dtype=torch.double)
    u = torch.rand(24, 2, dtype=torch.double)
    x = torch.cat([y_norm.expand(24, -1), u], dim=1)
    # A surface where most points fail: exactly the regime that produced the duplicates.
    y = torch.full((24, 1), penalty, dtype=torch.double)
    y[:4] = torch.tensor([[0.07], [0.08], [0.09], [0.10]], dtype=torch.double)

    gpr2 = fit_target_gp(x, y)
    with torch.no_grad():
        mu = gpr2.posterior(x).mean.reshape(-1)

    # The surrogate must know the failed points are bad; a valid-only fit cannot, because it
    # never saw them.
    assert float(mu[4:].mean()) < float(mu[:4].mean()), \
        "GPR2 must rank measured failures below measured successes"
    assert float(mu[4:].mean()) < 0.0, "measured failures must predict below zero"


def test_the_init_extends_until_something_is_feasible(tmp_path, monkeypatch):
    """A BO loop with no feasible observation has nothing to optimise: the GP has no variance,
    the acquisition is flat, and its argmax is whatever the grid happens to put first. Measured
    on the first joint campaign: 12% of two-stage mixture seeds started that way, and two of
    them then spent all 400 evaluations at a SINGLE operating point. So the initial design must
    extend rather than hand the loop a dead dataset."""
    penalty = AppConfig().orc.infeasible_penalty
    n_init = 4
    calls = {"n": 0}

    def late_feasible(cand, u, sim, bo):
        # Nothing feasible until after the nominal design is exhausted.
        calls["n"] += 1
        return (0.09 if calls["n"] > n_init else penalty), (5.0, 1.0)

    monkeypatch.setattr(orc_system_mod, "_evaluate", late_feasible)

    cfg = _heos_config(cost_budget=20.0, process_cost=10.0, lab_cost=0.0)
    result = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=n_init,
                                       outdir=tmp_path, config=cfg)
    with open(result.outdir / "scbo_results.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    init = [r for r in rows if r["phase"] == "INIT"]
    assert len(init) > n_init, "the design must extend past n_init when nothing is feasible"
    assert any(float(r["eta"]) > 0 for r in init), "it must extend UNTIL something is feasible"
    # And it must stop as soon as it has one, not run the whole reserve.
    assert sum(1 for r in init if float(r["eta"]) > 0) == 1


def test_the_reserve_is_not_screened_unless_it_is_used(tmp_path, monkeypatch):
    """The reserve is drawn lazily. Realizing it up front would screen -- and so charge for --
    chemicals that are never simulated, which at lab_cost > 0 is paying for knowledge not
    bought."""
    realized = []
    real_realize = common_mod.realize_candidate

    def counting_realize(mode, j1, j2, x1, fluids, onehot, config):
        realized.append((j1, j2, x1))
        return real_realize(mode, j1, j2, x1, fluids, onehot, config)

    monkeypatch.setattr(common_mod, "realize_candidate", counting_realize)
    monkeypatch.setattr(orc_system_mod, "_evaluate", _varying_evaluate)   # feasible at once

    n_init = 4
    cfg = _heos_config(cost_budget=float(n_init), process_cost=10.0, lab_cost=0.0)
    onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=n_init,
                              outdir=tmp_path, config=cfg)
    assert len(realized) == n_init, \
        f"reserve was realized despite a feasible init ({len(realized)} realize calls)"


def test_reach_radius_tracks_the_screen_pool_size():
    """A fixed radius does not survive a change in pool size. radius_norm=0.05 was tuned at ~47
    screened chemicals; at 150 it covers more than the whole property box, so every target is
    pre-reached and targeting never runs -- measured at 100% of pure targets in the first joint
    campaign. Deriving it from a coverage fraction keeps the two settings in step."""
    from orc_bo.pipelines.twostage import effective_radius
    ts = AppConfig().twostage
    assert ts.radius_mode == "adaptive"

    r47, r150 = effective_radius(ts, 47), effective_radius(ts, 150)
    assert r150 < r47, "a bigger pool must give a smaller radius"
    for n in (47, 150, 250):
        covered = n * math.pi * effective_radius(ts, n) ** 2
        assert abs(covered - ts.radius_coverage) < 1e-9, "coverage must be held constant"
    # The old fixed value over-covers the box at the campaign's pool size.
    assert 150 * math.pi * 0.05 ** 2 > 1.0

    fixed = replace(ts, radius_mode="fixed", radius_norm=0.05)
    assert effective_radius(fixed, 150) == 0.05, "an explicit radius must still be honoured"


def test_initial_operating_points_are_shared_and_deterministic():
    """Both arms draw their initial operating points from one seeded block, so an equal-start
    ablation compares like with like; a fresh draw per arm would reintroduce exactly the
    disjoint-initial-design confound that invalidated bench/hpc_campaign."""
    a = common_mod.initial_operating_points(2, 5)
    b = common_mod.initial_operating_points(2, 5)
    assert a.shape == (5, 2)
    assert torch.equal(a, b)
    assert torch.all((a >= 0) & (a <= 1))
    # A shorter request is the leading slice of a longer one, so arms taking different counts
    # still agree on the points they share.
    assert torch.equal(common_mod.initial_operating_points(2, 3), a[:3])


def test_architecture_defaults_to_nested_and_env_selects_joint(monkeypatch):
    """Default architecture is nested for backward compatibility; env var switches to joint."""
    monkeypatch.delenv("ORC_BO_ARCHITECTURE", raising=False)
    assert load_config().bo.architecture == "nested"
    monkeypatch.setenv("ORC_BO_ARCHITECTURE", "joint")
    assert load_config().bo.architecture == "joint"


def test_joint_onestage_screens_count_distinct_chemicals(tmp_path, monkeypatch):
    """Under joint search a chemical may be revisited at a new operating point; screens count
    distinct chemicals rather than rows, and cost still stays within the resource pot."""
    def fake_realize(mode, j1, j2, x1, fluids, onehot, config):
        thermo.mark_screen(fluids[j1].name, None, 1.0)
        return Candidate(j1, None, 1.0, fluids[j1].name, None,
                         name=fluids[j1].name, wf=fluids[j1].name, tc=430.0, pc=3.6e6,
                         ptriple=6.0e3, x_feat=onehot[j1].clone())

    monkeypatch.setattr(common_mod, "realize_candidate", fake_realize)
    monkeypatch.setattr(orc_system_mod, "_evaluate", _varying_evaluate)

    n_evals, process_cost = 6, 50.0
    cfg = _heos_config(cost_budget=float(n_evals), process_cost=process_cost, lab_cost=0.0)
    result = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=3,
                                       outdir=tmp_path, config=cfg)
    with open(result.outdir / "scbo_results.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == n_evals
    distinct = len({r["mixture"] for r in rows})
    assert sum(int(r["screens"]) for r in rows) == distinct
    assert distinct <= n_evals
    assert float(rows[-1]["cost"]) == n_evals * process_cost


def test_joint_nested_init_makes_both_arms_simulate_the_identical_initial_set(
    tmp_path, monkeypatch
):
    """Under joint + init_selection='nested', both arms share initial chemicals AND initial
    operating points, producing identical INIT rows."""
    def fake_realize(mode, j1, j2, x1, fluids, onehot, config):
        thermo.mark_screen(fluids[j1].name, None, 1.0)
        return Candidate(j1, None, 1.0, fluids[j1].name, None,
                         name=fluids[j1].name, wf=fluids[j1].name, tc=380.0 + 7.0 * j1,
                         pc=3.0e6 + 1e4 * j1, ptriple=6.0e3, x_feat=onehot[j1].clone())

    monkeypatch.setattr(common_mod, "realize_candidate", fake_realize)
    monkeypatch.setattr(orc_system_mod, "_evaluate", _varying_evaluate)

    n_init = 4
    base = _heos_config(cost_budget=float(n_init), process_cost=50.0, lab_cost=0.0)
    cfg = replace(base, twostage=replace(base.twostage, n_screen_init=12,
                                         required_valid_init=n_init, init_selection="nested"))
    r1 = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=n_init,
                                   outdir=tmp_path / "one", config=cfg)
    r2 = twostage_mod.run_twostage(csv_path=DATA_CSV, mode="pure", n_init=n_init,
                                   outdir=tmp_path / "two", config=cfg)
    with open(r1.outdir / "scbo_results.csv", newline="", encoding="utf-8") as f1, \
         open(r2.outdir / "scbo_results.csv", newline="", encoding="utf-8") as f2:
        one_init = [(r["mixture"], r["eta"]) for r in csv.DictReader(f1) if r["phase"] == "INIT"]
        two_init = [(r["mixture"], r["eta"]) for r in csv.DictReader(f2) if r["phase"] == "INIT"]
    assert one_init == two_init and len(one_init) == n_init


def test_refine_operating_point_returns_fallback_when_best_eta_is_invalid():
    """Even when gpr2 exists, if gpc2 is absent and best_eta is invalid (EI skipped),
    refinement has no signal and must return fallback rather than grid[0]."""
    torch.manual_seed(0)
    cfg = _heos_config()
    system, _, _ = _hexane(cfg)
    x = torch.rand(6, 4, dtype=torch.double)
    y = torch.tensor([[0.01], [0.02], [0.03], [0.04], [0.05], [0.06]], dtype=torch.double)
    gpr2 = fit_target_gp(x, y)
    fallback = torch.tensor([0.37, 0.83], dtype=torch.double)
    out = _refine_operating_point(None, None, gpr2, cfg.orc.infeasible_penalty,
                                  torch.tensor([0.5, 0.5], dtype=torch.double),
                                  2, system, fallback)
    assert torch.equal(out, fallback)


def test_onestage_order_is_monotonic_across_init_and_opt(tmp_path, monkeypatch):
    """One-stage scbo_results.csv order must run continuously 1..N across INIT and OPT
    (matching two-stage), never restarting at 1 in OPT."""
    monkeypatch.setattr(orc_system_mod, "_evaluate", _varying_evaluate)
    monkeypatch.setattr(orc_system_mod, "optimize_operating_conditions_robust",
                        lambda *a, **k: (0.09, 5.0, 1.0))
    for arch in ("nested", "joint"):
        cfg = _heos_config(architecture=arch, cost_budget=6.0, process_cost=10.0, lab_cost=0.0)
        res = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=3,
                                        outdir=tmp_path / arch, config=cfg)
        with open(res.outdir / "scbo_results.csv", newline="", encoding="utf-8") as fh:
            orders = [int(r["order"]) for r in csv.DictReader(fh)]
        assert orders == list(range(1, len(orders) + 1))


def test_op_bounds_cache_respects_orc_config_changes():
    """Changing ORC source/sink temperatures must invalidate the pressure-box cache."""
    cfg1 = _heos_config()
    cfg2 = replace(cfg1, orc=replace(cfg1.orc, t_in_source_c=120.0))
    sys1, sim1, cand = _hexane(cfg1)
    box1 = sys1.op_bounds(cand, sim1, cfg1.bo)
    sim2 = orc_system_mod.ORCSimulator(orc=cfg2.orc, backend="HEOS")
    box2 = sys1.op_bounds(cand, sim2, cfg2.bo)
    assert not torch.allclose(box1, box2)


def test_joint_twostage_keeps_stage1_radius_and_n_scbo_counts_all_evals(
    tmp_path, monkeypatch
):
    """In joint two-stage, reach radius stays fixed at Stage 1's adaptive value (so GPC1 labels
    keep a consistent meaning and targeting does not runaway-shrink), and TwoStageResult.n_scbo
    reports total (INIT + OPT) evaluations."""
    seen_radii = []
    real_run_targeting = twostage_mod.run_targeting

    def spy_targeting(p_star, metadata, p_real, normalizer, onehot, evaluated, fluids, config,
                      radius=0.05, **kwargs):
        seen_radii.append((p_real.shape[0], radius))
        # Append a synthetic newly screened fluid so pool size grows across iterations.
        new_idx = len(metadata) % len(fluids)
        new_meta = list(metadata) + [(new_idx, None, 1.0)]
        new_p = torch.cat([p_real, torch.tensor([[420.0 + len(metadata), 3.5e6]],
                                                dtype=torch.double)], dim=0)
        return new_meta, new_p, evaluated, [{"success": True, "row": len(new_meta) - 1, "dist": 0.0}]

    monkeypatch.setattr(twostage_mod, "run_targeting", spy_targeting)
    monkeypatch.setattr(orc_system_mod, "_evaluate", _varying_evaluate)

    base = _heos_config(cost_budget=6.0, process_cost=10.0, lab_cost=0.0,
                        num_restarts=2, raw_samples=16, mc_samples=16)
    cfg = replace(base, twostage=replace(base.twostage, n_screen_init=8, required_valid_init=3,
                                         n_property_targets=6, gpc_steps=20,
                                         radius_mode="adaptive", radius_coverage=0.2))
    res = twostage_mod.run_twostage(csv_path=DATA_CSV, mode="pure", n_init=3,
                                    outdir=tmp_path, config=cfg)
    assert res.n_scbo == 6
    assert len(seen_radii) >= 2
    assert seen_radii[-1][0] > seen_radii[0][0]
    assert seen_radii[-1][1] == seen_radii[0][1]
    assert seen_radii[0][1] == twostage_mod.effective_radius(cfg.twostage, 8)
    assert real_run_targeting is not None


def test_apply_tier_and_env_selector(monkeypatch):
    """The 3-tier selector maps cleanly onto (architecture, grid_polish) pairs."""
    base = AppConfig()
    j = apply_tier(base, "joint")
    assert j.bo.architecture == "joint" and j.bo.grid_polish is False

    n = apply_tier(base, "nested")
    assert n.bo.architecture == "nested" and n.bo.grid_polish is False

    np_cfg = apply_tier(base, "nested_polish")
    assert np_cfg.bo.architecture == "nested" and np_cfg.bo.grid_polish is True

    with pytest.raises(ValueError, match="Unknown tier"):
        apply_tier(base, "invalid_tier")

    monkeypatch.delenv("ORC_BO_ARCHITECTURE", raising=False)
    monkeypatch.delenv("ORC_BO_GRID_POLISH", raising=False)
    for tier, exp_arch, exp_polish in (
        ("joint", "joint", False),
        ("nested", "nested", False),
        ("nested_polish", "nested", True),
    ):
        monkeypatch.setenv("ORC_BO_TIER", tier)
        loaded = load_config()
        assert loaded.bo.architecture == exp_arch
        assert loaded.bo.grid_polish is exp_polish

    # Explicit ORC_BO_GRID_POLISH overrides ORC_BO_TIER when both are present.
    monkeypatch.setenv("ORC_BO_TIER", "nested")
    monkeypatch.setenv("ORC_BO_GRID_POLISH", "1")
    assert load_config().bo.grid_polish is True


def test_format_run_header_labels_all_three_tiers():
    """summary.txt headers must distinguish joint, nested, and nested_polish unambiguously."""
    base = AppConfig()
    for tier in ("joint", "nested", "nested_polish"):
        cfg = apply_tier(base, tier)
        header = common_mod.format_run_header(
            cfg, stage="onestage", mode="pure", seed=0, n_init=3, scbo_budget=10,
        )
        assert f"# architecture: {tier} --" in header


def test_cli_and_benchmark_runner_wire_tier_flag(monkeypatch):
    """CLI --tier sets (architecture, grid_polish) and benchmark Job passes --tier through."""
    import argparse
    from orc_bo import cli as cli_mod
    from benchmarks.run_benchmark import Job

    monkeypatch.delenv("ORC_BO_TIER", raising=False)
    monkeypatch.delenv("ORC_BO_ARCHITECTURE", raising=False)
    monkeypatch.delenv("ORC_BO_GRID_POLISH", raising=False)

    ns = argparse.Namespace(config=None, tier="nested", backend=None, architecture=None)
    cfg = cli_mod._build_config(ns)
    assert cfg.bo.architecture == "nested" and cfg.bo.grid_polish is False

    ns_p = argparse.Namespace(config=None, tier="nested_polish", backend=None, architecture=None)
    cfg_p = cli_mod._build_config(ns_p)
    assert cfg_p.bo.architecture == "nested" and cfg_p.bo.grid_polish is True

    job = Job("twostage", "mixture", 0, 20, 10, None, "REFPROP", None, "nested_polish", Path("out"))
    cmd = job.command()
    assert "--tier" in cmd and cmd[cmd.index("--tier") + 1] == "nested_polish"
    assert "--architecture" not in cmd
