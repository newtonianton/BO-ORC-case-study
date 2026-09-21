"""Tests for the lab-as-unit cost accounting (process_cost / lab_cost parametrization)."""
from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import torch

import pytest

from orc_bo import thermo
from orc_bo.config import AppConfig, BOConfig
from orc_bo.pipelines import common as common_mod
from orc_bo.pipelines import onestage as onestage_mod
from orc_bo.systems import orc as orc_system_mod
from orc_bo.pipelines.common import (
    Candidate, RunWriter, init_composition, initial_design, load_fluids,
)

DATA_CSV = Path(__file__).resolve().parents[1] / "orc_bo" / "data" / "Joback_Refrigerants.csv"


def _candidate() -> Candidate:
    return Candidate(
        j1=0, j2=None, x1=1.0, fluid1="R245fa", fluid2=None, name="R245fa",
        wf="R245fa", tc=427.0, pc=3.65e6, ptriple=6.0e3, x_feat=torch.zeros(3),
    )


def test_default_cost_parametrization():
    bo = BOConfig()
    assert bo.lab_cost == 1.0            # lab screen is the unit cost
    assert bo.process_cost == 10.0       # one SCBO evaluation is 10x a screen
    assert bo.cost_budget == 20.0        # budget is a count of process-scale evaluations


def test_runwriter_charges_process_cost_per_scbo(tmp_path):
    """Each recorded SCBO evaluation advances the cost column by process_cost (lab-units);
    a standalone screen charge advances it by lab_cost. The offset seeds the running total."""
    cand = _candidate()
    with RunWriter(tmp_path, cost_offset=3.0, process_cost=10.0) as writer:
        assert writer.cost == 3.0                  # offset = 3 screens already spent
        writer.record("INIT", 1, "pure", cand, 0.10, 5.0, 1.0)
        assert writer.cost == 13.0                 # + one SCBO (10 lab-units)
        writer.add_cost(1.0)                        # one failed screen
        assert writer.cost == 14.0
        writer.record("OPT", 2, "pure", cand, 0.11, 5.0, 1.0)
        assert writer.cost == 24.0

    # The persisted cost column reflects the same lab-unit accounting.
    with open(tmp_path / "scbo_results.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [float(r["cost"]) for r in rows] == [13.0, 24.0]


def test_screens_column_attributes_screens_to_the_evaluation_they_produced(tmp_path):
    """The per-row ``screens`` column is a delta since the previous row, so a re-costing can
    place each screening charge at the point in the run where it was actually incurred.

    Screens performed before the writer exists (two-stage's Stage 1) are deliberately excluded:
    they are carried by ``cost_offset`` / ``n_lab_screens`` and would otherwise be counted twice.
    """
    cand = _candidate()
    thermo.reset_screen_count()
    thermo._SCREEN_COUNT[0] = 40          # Stage-1 screens, already in cost_offset
    with RunWriter(tmp_path, cost_offset=40.0, process_cost=50.0) as writer:
        thermo._SCREEN_COUNT[0] += 3      # targeting screens for the first proposal
        writer.record("INIT", 1, "pure", cand, 0.10, 5.0, 1.0)
        writer.record("OPT", 2, "pure", cand, 0.11, 5.0, 1.0)   # no screens for this one
        thermo._SCREEN_COUNT[0] += 2
        writer.record("OPT", 3, "pure", cand, 0.12, 5.0, 1.0)

    with open(tmp_path / "scbo_results.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["screens"]) for r in rows] == [3, 0, 2]        # not [43, 0, 2]
    # A re-costing at 5 units/screen: offset + cumulative screens + one SCBO per row.
    lab, proc = 5.0, 50.0
    cum, expected = 0, []
    for r in rows:
        cum += int(r["screens"])
        expected.append(40 * lab + cum * lab + proc * int(r["order"]))
    assert expected == [265.0, 315.0, 375.0]


def test_onestage_pays_one_screen_per_chemical_it_simulates(tmp_path):
    """One-stage buys property information too -- just the minimum.

    Determining a chemical's properties is a prerequisite for simulating it, so one-stage pays
    exactly one screen per chemical it evaluates. Two-stage buys far more (a broad initial
    sweep, then ``target_budget`` per proposal); that difference in information purchased at
    the same resource pot is the experiment. Before 2026-08-07 one-stage was billed nothing,
    which silently handed it free property knowledge.
    """
    cand = _candidate()
    thermo.reset_screen_count()
    lab, proc = 5.0, 50.0
    with RunWriter(tmp_path, process_cost=proc, lab_cost=lab) as writer:
        thermo._SCREEN_COUNT[0] += 1                  # the proposal's own property lookup
        writer.record("INIT", 1, "pure", cand, 0.10, 5.0, 1.0)
        assert writer.cost == proc + lab
        thermo._SCREEN_COUNT[0] += 1
        writer.record("OPT", 2, "pure", cand, 0.11, 5.0, 1.0)
        assert writer.cost == 2 * (proc + lab)

    with open(tmp_path / "scbo_results.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["screens"]) for r in rows] == [1, 1]


def test_a_failed_lookup_is_still_charged():
    """Asking for properties that do not come back still consumed lab effort, so it is billed.

    The chemical is recorded either way, so a retry of the same failed pair is free like any
    other repeat -- the distinct-chemical rule is unchanged, only the success requirement is.
    """
    from orc_bo.config import ThermoConfig
    heos = ThermoConfig(backend="HEOS")        # mixtures are REFPROP-only: this always fails
    thermo.reset_screen_count()
    for _ in range(3):
        with pytest.raises(thermo.ThermoError):
            thermo.critical_properties("Isopentane", "n-Hexane", 0.5, heos)
    assert thermo.screen_count() == 1          # charged once, retries free
    assert thermo.failed_screen_count() == 1   # and visibly a failure, for per-arm reporting

    # A different COMPOSITION of the same unavailable pair is also free: whether REFPROP has a
    # mixture model is a property of the pair, not of x1, and the run already found out.
    for x in (0.3, 0.7, 0.9):
        with pytest.raises(thermo.ThermoError):
            thermo.critical_properties("Isopentane", "n-Hexane", x, heos)
    assert thermo.screen_count() == 1

    thermo.critical_properties("R245fa", None, 1.0)   # a successful screen
    assert thermo.screen_count() == 2
    assert thermo.failed_screen_count() == 1


def test_a_solver_failure_does_not_blacklist_the_whole_pair(monkeypatch):
    """Only a pair the backend cannot LOAD is dead at every composition.

    If the state loads but the critical-point solve fails numerically, that is about this one
    mole fraction. Condemning the pair on it would blacklist a perfectly usable mixture after a
    single unlucky composition -- and silently, since the pair would then be refused for free.
    """
    class _BadSolve:
        def T_critical(self):
            raise ValueError("critical point solver did not converge")

        def p_critical(self):  # pragma: no cover - never reached
            raise ValueError("critical point solver did not converge")

    monkeypatch.setattr(thermo, "refprop_available", lambda: True)
    monkeypatch.setattr(thermo, "make_abstract_state", lambda wf, backend="REFPROP": _BadSolve())
    cfg_rp = AppConfig().thermo
    thermo.reset_screen_count()

    with pytest.raises(thermo.ThermoError):
        thermo.critical_properties("Isopentane", "n-Hexane", 0.5, cfg_rp)
    assert thermo.screen_count() == 1                     # charged, as any failed attempt is
    # A DIFFERENT composition must still be attempted (and charged), not refused as known-bad.
    with pytest.raises(thermo.ThermoError):
        thermo.critical_properties("Isopentane", "n-Hexane", 0.9, cfg_rp)
    assert thermo.screen_count() == 2, "a solver failure must not blacklist the pair"


def test_a_screen_is_one_distinct_chemical_not_one_lookup():
    """A screen is *finding out a chemical's properties*, so re-reading a chemical already
    screened is free. The pipelines do this routinely — realizing a Stage-1-screened fluid for
    its SCBO run re-derives its critical point — and counting those repeats inflated L."""
    thermo.reset_screen_count()
    for _ in range(3):
        thermo.critical_properties("R245fa", None, 1.0)     # same chemical, three lookups
    assert thermo.screen_count() == 1
    thermo.critical_properties("Isopentane", None, 1.0)     # a different chemical
    assert thermo.screen_count() == 2
    thermo.reset_screen_count()
    assert thermo.screen_count() == 0
    thermo.critical_properties("R245fa", None, 1.0)         # counted again after a reset
    assert thermo.screen_count() == 1


def test_reversed_mixture_orderings_are_one_screen():
    """(A, B, x) and (B, A, 1-x) are the same physical mixture. Call sites pass components in
    snapped (j1, j2) order, so both orderings occur across proposals; the screen key must
    canonicalize or one chemical would be billed twice."""
    thermo.reset_screen_count()
    thermo._mark_screened("Isopentane", "n-Hexane", 0.49)
    thermo._mark_screened("n-Hexane", "Isopentane", 0.51)   # same mixture, reversed
    assert thermo.screen_count() == 1
    thermo._mark_screened("n-Hexane", "Isopentane", 0.49)   # genuinely different composition
    assert thermo.screen_count() == 2


def test_initial_design_spans_the_composition_axis():
    """The initial design must sample composition, not collapse onto equimolar blends.

    With ``init_uniform_composition`` (the default) LHS still picks the two components but the
    mole fraction is redrawn uniformly. The legacy path takes it from the LHS edge projection,
    which is pinned near 0.5 because it is driven by the gap between the top two order
    statistics of a 61-dimensional draw.
    """
    import numpy as np
    cfg = AppConfig()
    assert cfg.mixture.init_uniform_composition is True  # default: sample the axis
    rng = np.random.default_rng(0)
    xs = np.array([init_composition(1, 0.49, rng, cfg) for _ in range(2000)])
    assert xs.min() >= cfg.mixture.min_mole_frac and xs.max() <= cfg.mixture.max_mole_frac
    assert xs.std() > 0.20, "composition should span the axis, not cluster"
    assert np.mean(np.abs(xs - 0.5) <= 0.05) < 0.20  # legacy behaviour was 100%

    legacy = replace(cfg, mixture=replace(cfg.mixture, init_uniform_composition=False))
    assert init_composition(1, 0.49, rng, legacy) == 0.49          # passthrough
    assert init_composition(None, 1.0, rng, cfg) == 1.0            # pure untouched


def _pure_config(n_screen_init=None, **bo_kw):
    base = AppConfig()
    ts = base.twostage
    if n_screen_init is not None:
        ts = replace(ts, n_screen_init=n_screen_init)
    return AppConfig(bo=replace(base.bo, **bo_kw),
                     thermo=replace(base.thermo, backend="HEOS"), twostage=ts)


def test_one_stage_chemicals_nest_inside_two_stage_s_pool():
    """The premise of the whole one-stage/two-stage comparison.

    Two-stage screens the entire LHS pool; one-stage takes the leading slice that realizes. So
    one-stage's chemicals are a strict SUBSET of two-stage's, and the arms differ in how much
    information they buy rather than in which corner of chemical space they happened to land
    in. They no longer simulate the same fluids -- two-stage deliberately simulates fewer.
    """
    fluids = load_fluids(DATA_CSV)
    onehot = torch.eye(len(fluids), dtype=torch.double)
    cfg = _pure_config(n_screen_init=30)

    one = [c.name for c in initial_design("pure", fluids, onehot, cfg, 0, 8, set())]
    two = [c.name for c in initial_design("pure", fluids, onehot, cfg, 0, None, set())]

    assert len(one) == 8
    assert len(two) == 30                      # the whole pool, not a truncated draw
    assert set(one) <= set(two), "one-stage's chemicals must nest inside two-stage's pool"
    assert two[: len(one)] == one              # same pool, same order -- one draw, not two
    assert one != [c.name for c in initial_design("pure", fluids, onehot, cfg, 1, 8, set())]


def test_a_short_lhs_is_not_the_prefix_of_a_longer_one():
    """Why one shared pool is necessary rather than merely tidy.

    Latin hypercube sampling stratifies over the number of points requested, so drawing 20
    points is NOT the same as drawing 150 and keeping the first 20. Two independent draws put
    the arms on disjoint samples -- the bug that made `bench/hpc_campaign` incomparable.
    """
    from scipy.stats import qmc
    short = qmc.LatinHypercube(d=61, seed=0).random(20)
    long_prefix = qmc.LatinHypercube(d=61, seed=0).random(150)[:20]
    assert not (short == long_prefix).all()


def test_runwriter_bills_each_new_chemical_once(tmp_path):
    """Every chemical newly screened after the writer is built is billed exactly once, at
    ``lab_cost``, whichever way it entered — targeting or straight through an evaluation."""
    cand = _candidate()
    thermo.reset_screen_count()
    thermo._SCREEN_COUNT[0] = 40                      # Stage-1, already in cost_offset
    lab, proc = 5.0, 50.0
    with RunWriter(tmp_path, cost_offset=40 * lab, process_cost=proc, lab_cost=lab) as writer:
        assert writer.cost == 200.0
        thermo._SCREEN_COUNT[0] += 3                  # 3 new chemicals for this proposal
        assert writer.pending_screen_cost() == 15.0
        writer.record("INIT", 1, "pure", cand, 0.10, 5.0, 1.0)
        assert writer.cost == 200.0 + 15.0 + proc     # screens + one simulation
        writer.record("OPT", 2, "pure", cand, 0.11, 5.0, 1.0)
        assert writer.cost == 265.0 + proc            # no new screens: only the simulation
        thermo._SCREEN_COUNT[0] += 2                  # screened, then the run stops
        assert writer.flush_screens() == 2
        assert writer.cost == 315.0 + 10.0
        assert writer.flush_screens() == 0            # idempotent: never billed twice


def test_log_screens_false_still_suppresses_billing(tmp_path):
    """``log_screens=False`` gates column AND billing together.

    No pipeline sets it any more (one-stage now pays for its screens), but the two must never
    drift apart: a writer that logs nothing must charge nothing, or a re-costing from the
    column would silently disagree with the cost column.
    """
    cand = _candidate()
    thermo.reset_screen_count()
    with RunWriter(tmp_path, process_cost=50.0, lab_cost=5.0, log_screens=False) as writer:
        thermo._SCREEN_COUNT[0] += 4
        assert writer.pending_screen_cost() == 0.0
        writer.record("INIT", 1, "pure", cand, 0.10, 5.0, 1.0)
        assert writer.cost == 50.0                    # not 70.0
        assert writer.flush_screens() == 0


def test_onestage_spends_exactly_its_resource_pot_when_screening_is_free(tmp_path, monkeypatch):
    """With ``lab_cost=0`` one-stage performs exactly ``cost_budget`` simulations.

    This is the reference the two-stage arm is compared against: same pot, and at a zero screen
    price both arms should reach the same simulation count. Once screens cost something, each
    arm buys fewer, and two-stage buys fewest because it screens most.
    """
    n_evals, process_cost = 6, 50.0

    def fake_realize(mode, j1, j2, x1, fluids, onehot, config):
        # Behave like the real realizer: determining properties IS the screen.
        thermo.mark_screen(fluids[j1].name, None, 1.0)
        return Candidate(j1=j1, j2=None, x1=1.0, fluid1=fluids[j1].name, fluid2=None,
                         name=fluids[j1].name, wf=fluids[j1].name, tc=430.0, pc=3.6e6,
                         ptriple=6.0e3, x_feat=onehot[j1].clone())

    # The pipelines consume the realizer and the evaluator through the System seam
    # (systems/orc.py binds them at orc_system() call time), so common/orc are the patch
    # points; onestage.py no longer holds either name. In the joint architecture the seam is
    # System.evaluate -- one simulation at a given operating point -- returning
    # (objective, op_point), not an inner optimiser returning a per-chemical optimum.
    monkeypatch.setattr(common_mod, "realize_candidate", fake_realize)
    monkeypatch.setattr(orc_system_mod, "_evaluate",
                        lambda *a, **k: (0.10, (5.0, 1.0)))

    pot = n_evals * process_cost
    cfg = _pure_config(cost_budget=float(n_evals), process_cost=process_cost, lab_cost=0.0)
    result = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=3,
                                       outdir=tmp_path / "free", config=cfg)
    with open(result.outdir / "scbo_results.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == n_evals
    # One screen per DISTINCT chemical simulated. Under the joint architecture a chemical may
    # be revisited at a different operating point, and a revisit buys no new property
    # knowledge, so screens track distinct chemicals rather than rows. They are also not
    # one-per-row: the initial design realizes its whole batch before the first row is
    # written, so that batch's screens land on row 1. The total is the invariant.
    distinct = len({r["mixture"] for r in rows})
    assert sum(int(r["screens"]) for r in rows) == distinct
    assert distinct <= n_evals
    assert float(rows[-1]["cost"]) == pot              # exactly the pot, never over

    # Same pot, but each screen now costs 5: 55 per evaluation, so fewer fit.
    cfg = _pure_config(cost_budget=float(n_evals), process_cost=process_cost, lab_cost=5.0)
    result = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=3,
                                       outdir=tmp_path / "priced", config=cfg)
    with open(result.outdir / "scbo_results.csv", newline="", encoding="utf-8") as fh:
        priced = list(csv.DictReader(fh))
    assert len(priced) < n_evals, "a priced screen must cost one-stage simulations"
    n_screens = sum(int(r["screens"]) for r in priced)
    assert float(priced[-1]["cost"]) == len(priced) * process_cost + n_screens * 5.0
    assert float(priced[-1]["cost"]) <= pot


def test_onestage_budget_matches_process_evaluations():
    """cost_budget is a process-evaluation count: one-stage's total lab-unit spend is
    cost_budget * process_cost (20 * 10 = 200 by default)."""
    bo = BOConfig()
    total_lab_budget = bo.cost_budget * bo.process_cost
    assert total_lab_budget == 200.0


def test_onestage_init_refills_and_failed_inits_are_free(tmp_path, monkeypatch):
    """The one-stage init refills from an oversized LHS pool to a full n_init realized points
    even when several snapped candidates fail to realize, and those failures are free (only
    successful process-scale SCBO evaluations advance the cost). REFPROP is not needed: the
    realizer and inner SCBO are stubbed so only the init/refill/cost logic is exercised."""
    n_init, n_fail, process_cost = 5, 3, 10.0
    calls = {"n": 0}

    def fake_realize(mode, j1, j2, x1, fluids, onehot, config):
        calls["n"] += 1
        if calls["n"] <= n_fail:  # first n_fail snaps are "REFPROP-unevaluable"
            return None
        return Candidate(j1=j1, j2=None, x1=1.0, fluid1=fluids[j1].name, fluid2=None,
                         name=fluids[j1].name, wf=fluids[j1].name, tc=430.0, pc=3.6e6,
                         ptriple=6.0e3, x_feat=onehot[j1].clone())

    # The initial design is built in common.initial_design (shared with two-stage), so the
    # realizer must be stubbed there rather than on the one-stage module.
    monkeypatch.setattr(common_mod, "realize_candidate", fake_realize)
    # The evaluator is consumed through the System seam (systems/orc.py), so that module is
    # the patch point.
    monkeypatch.setattr(orc_system_mod, "_evaluate",
                        lambda *a, **k: (0.10, (5.0, 1.0)))

    # cost_budget == n_init -> scbo_budget 0, so the OPT loop stops immediately and we isolate
    # the init phase. HEOS backend keeps ORCSimulator construction REFPROP-independent.
    cfg = AppConfig(bo=replace(AppConfig().bo, cost_budget=float(n_init), process_cost=process_cost),
                    thermo=replace(AppConfig().thermo, backend="HEOS"))
    result = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=n_init,
                                       outdir=tmp_path, config=cfg)

    with open(result.outdir / "scbo_results.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    init_rows = [r for r in rows if r["phase"] == "INIT"]
    assert len(init_rows) == n_init                       # refilled past the 3 failures
    assert calls["n"] == n_fail + n_init                  # 3 failed + 5 realized draws
    # Failed inits charged nothing: total = n_init successful SCBO evals * process_cost.
    assert float(init_rows[-1]["cost"]) == n_init * process_cost


def test_default_init_selection_is_maximin_and_env_flips_it(monkeypatch):
    """The historical maximin default is pinned (every existing campaign used it); the
    equal-start ablation opts in via ORC_BO_INIT_SELECTION=nested."""
    from orc_bo.config import load_config
    assert AppConfig().twostage.init_selection == "maximin"
    assert load_config().twostage.init_selection == "maximin"
    monkeypatch.setenv("ORC_BO_INIT_SELECTION", "nested")
    assert load_config().twostage.init_selection == "nested"


def test_nested_init_makes_both_arms_simulate_the_identical_initial_set(tmp_path, monkeypatch):
    """The equal-start ablation's load-bearing invariant: with init_selection="nested" and
    equal n_init, the two pipelines' INIT rows are the SAME chemicals in the SAME order with
    the SAME outcomes -- so any post-init divergence is the information machinery, not the
    start. cost_budget == n_init isolates the init phase (the OPT loops stop immediately)."""
    from orc_bo.pipelines import twostage as twostage_mod

    def fake_realize(mode, j1, j2, x1, fluids, onehot, config):
        thermo.mark_screen(fluids[j1].name, None, 1.0)
        return Candidate(j1=j1, j2=None, x1=1.0, fluid1=fluids[j1].name, fluid2=None,
                         name=fluids[j1].name, wf=fluids[j1].name, tc=380.0 + 7.0 * j1,
                         pc=3.0e6 + 1e4 * j1, ptriple=6.0e3, x_feat=onehot[j1].clone())

    # Per-fluid outcome so row equality is a real check, not a constant coincidence. The stub
    # ignores the operating point, so identical INIT rows also require both arms to draw the
    # same initial operating points -- which they do, from one shared seeded Sobol block.
    monkeypatch.setattr(common_mod, "realize_candidate", fake_realize)
    monkeypatch.setattr(orc_system_mod, "_evaluate",
                        lambda cand, u, sim, bo: (0.05 + 1e-4 * (hash(cand.wf) % 97), (5.0, 1.0)))

    n_init = 4
    base = _pure_config(n_screen_init=12, cost_budget=float(n_init),
                        process_cost=50.0, lab_cost=0.0)
    cfg = replace(base, twostage=replace(base.twostage, init_selection="nested",
                                         required_valid_init=n_init))

    one = onestage_mod.run_onestage(csv_path=DATA_CSV, mode="pure", n_init=n_init,
                                    outdir=tmp_path / "one", config=cfg)
    two = twostage_mod.run_twostage(csv_path=DATA_CSV, mode="pure", n_init=n_init,
                                    outdir=tmp_path / "two", config=cfg)

    def init_rows(outdir):
        with open(outdir / "scbo_results.csv", newline="", encoding="utf-8") as fh:
            return [(r["mixture"], r["eta"]) for r in csv.DictReader(fh)
                    if r["phase"] == "INIT"]

    rows_one, rows_two = init_rows(one.outdir), init_rows(two.outdir)
    assert len(rows_one) == n_init
    assert rows_one == rows_two, "equal-start ablation: INIT phases must be identical"
