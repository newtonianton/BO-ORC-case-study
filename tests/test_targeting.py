"""Tests for the two-stage targeting building blocks (no REFPROP required)."""
from __future__ import annotations

import torch

from orc_bo.config import AppConfig, load_config
from orc_bo.targeting import (
    PropNormalizer,
    gpc_predict_proba,
    greedy_maximin,
    success_mask,
    train_gpc,
)

DTYPE = torch.double


def test_step8_defaults_to_the_papers_inverse_design():
    """The default Step-8 proposal must be the paper's method, not the forward-screening
    ablation. ``bench/overnight`` -- the campaign behind every current figure -- silently
    became an ablation campaign because this defaulted to "screen". Checked through
    ``load_config`` as well, since only that path applies the ``ORC_BO_*`` overrides.
    """
    assert AppConfig().twostage.step8_proposal == "inverse"
    assert load_config().twostage.step8_proposal == "inverse"


def test_prop_normalizer_roundtrip():
    norm = PropNormalizer(("Tc", "Pc"))
    p = torch.tensor([[300.0, 2e6], [400.0, 5e6], [350.0, 3e6]], dtype=DTYPE)
    norm.fit_from_real_points(p)
    z = norm.to_norm(p, clip=False)
    back = norm.to_real(z)
    assert torch.allclose(back, p, atol=1e-6)
    # Normalized values stay within [0, 1] after clipping.
    assert float(norm.to_norm(p).min()) >= 0.0
    assert float(norm.to_norm(p).max()) <= 1.0


def test_prop_normalizer_maybe_expand_detects_change():
    norm = PropNormalizer(("Tc", "Pc"))
    p = torch.tensor([[300.0, 2e6], [400.0, 5e6]], dtype=DTYPE)
    norm.fit_from_real_points(p)
    _, changed = norm.maybe_expand(p)
    assert changed is False
    p2 = torch.cat([p, torch.tensor([[600.0, 9e6]], dtype=DTYPE)], dim=0)
    _, changed2 = norm.maybe_expand(p2)
    assert changed2 is True


def test_success_mask_radius():
    p_norm = torch.tensor([[0.5, 0.5], [0.1, 0.1]], dtype=DTYPE)
    targets = torch.tensor([[0.5, 0.52], [0.9, 0.9]], dtype=DTYPE)
    flags, rows, dists = success_mask(p_norm, targets, radius=0.05)
    assert flags[0] is True and rows[0] == 0
    assert flags[1] is False and rows[1] == -1
    assert dists[0] < dists[1]


def test_greedy_maximin_spreads_points():
    candidates = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]], dtype=DTYPE)
    chosen = greedy_maximin(None, candidates, k=3)
    assert chosen.shape == (3, 2)
    # The three chosen points should be mutually distant (corners, not the centre).
    dmin = torch.cdist(chosen, chosen).fill_diagonal_(float("inf")).min()
    assert float(dmin) >= 1.0


def test_gpc_learns_separable_labels():
    torch.manual_seed(0)
    # Feasible region: x[:, 0] > 0.5.
    x = torch.rand(80, 2, dtype=DTYPE)
    y = (x[:, 0] > 0.5).to(DTYPE).unsqueeze(-1)
    model, likelihood = train_gpc(x, y, steps=120, lr=0.1)
    probe = torch.tensor([[0.9, 0.5], [0.1, 0.5]], dtype=DTYPE)
    proba = gpc_predict_proba(model, likelihood, probe)
    assert float(proba[0]) > float(proba[1])


def test_validity_gpc_negative_prior_demotes_unknown_regions():
    """A negative latent prior mean must lower the predicted probability in regions with
    no labels (far-field ~0.5 -> ~0.2) while evidenced-valid regions stay clearly above
    the far-field level. This is the pessimistic validity prior used by the Step-8 cEI."""
    import torch

    from orc_bo.targeting import gpc_predict_proba, train_gpc

    torch.manual_seed(0)
    x = torch.tensor(
        [[0.10, 0.10], [0.15, 0.20], [0.20, 0.15], [0.80, 0.80], [0.85, 0.75]],
        dtype=torch.double,
    )
    y = torch.tensor([[1.0], [1.0], [1.0], [0.0], [0.0]], dtype=torch.double)
    far = torch.tensor([[0.05, 0.95], [0.95, 0.05]], dtype=torch.double)  # unlabeled corners

    m0, l0 = train_gpc(x, y, steps=100)
    mneg, lneg = train_gpc(x, y, steps=100, prior_mean=-1.0)

    p0_far = gpc_predict_proba(m0, l0, far)
    pneg_far = gpc_predict_proba(mneg, lneg, far)
    assert (pneg_far < p0_far).all()  # pessimism demotes unknown regions
    assert float(pneg_far.max()) < 0.45

    pneg_valid = gpc_predict_proba(mneg, lneg, x[:3])
    assert float(pneg_valid.mean()) > float(pneg_far.mean()) + 0.1


def test_run_targeting_counts_failed_measures_against_budget():
    """Failed property screens must decrement tries_left so run_targeting respects
    budget_per_target and cannot infinite-loop when measure returns None."""
    from dataclasses import replace

    from orc_bo.pipelines.common import Fluid
    from orc_bo.targeting import run_targeting

    fluids = [Fluid(name=f"F{i}", refprop=f"F{i}") for i in range(5)]
    onehot = torch.eye(len(fluids), dtype=DTYPE)
    metadata = [(0, 1, 0.5), (1, 2, 0.5), (2, 3, 0.5)]
    p_real = torch.tensor([[350.0, 3.0e6], [400.0, 4.0e6], [450.0, 5.0e6]], dtype=DTYPE)
    norm = PropNormalizer(("Tc", "Pc"))
    norm.fit_from_real_points(p_real)
    target = torch.tensor([[520.0, 6.0e6]], dtype=DTYPE)
    cfg = replace(AppConfig(), bo=replace(AppConfig().bo, num_restarts=2, raw_samples=16,
                                          mc_samples=16))

    calls = {"n": 0}

    def always_fail(sel):
        calls["n"] += 1
        return None

    evaluated = {(0, 1, 0.5), (1, 2, 0.5), (2, 3, 0.5)}
    _, _, evaluated_out, results = run_targeting(
        target, list(metadata), p_real.clone(), norm, onehot, evaluated, fluids, cfg,
        radius=0.05, budget_per_target=2, mode="mixture", measure=always_fail,
    )
    assert calls["n"] == 2
    assert results[0]["success"] is False
    assert all(j2 is None or j1 < j2 for (j1, j2, _) in evaluated_out)


def test_initial_design_pure_caps_at_library_size_with_no_duplicates():
    """When n_screen_init exceeds the pure-fluid library size (e.g. 150 > 61 ORC fluids),
    initial_design must stop once all unique pure fluids are drawn instead of appending duplicates."""
    from dataclasses import replace

    from orc_bo.pipelines.common import Candidate, Fluid, initial_design

    fluids = [Fluid(name=f"F{i}", refprop=f"F{i}") for i in range(5)]
    eye = torch.eye(len(fluids), dtype=DTYPE)
    cfg = replace(AppConfig(), twostage=replace(AppConfig().twostage, n_screen_init=20))

    def fake_realize(mode, j1, j2, x1, items, feat, config):
        return Candidate(j1, None, 1.0, items[j1].name, None, items[j1].name, items[j1].name,
                         350.0 + 10.0 * j1, 3.0e6, 1.0e4, feat[j1].clone())

    seen = set()
    design = initial_design("pure", fluids, eye, cfg, seed=0, n_take=None,
                            evaluated_mixtures=seen, realize=fake_realize)
    assert len(design) == len(fluids)
    assert len({c.name for c in design}) == len(fluids)


def test_run_targeting_skips_gp_when_pure_library_exhausted(monkeypatch):
    """Once every pure species is already screened, run_targeting must exit immediately
    without fitting GPR1 or appending duplicate rows."""
    from dataclasses import replace

    from orc_bo import targeting as targeting_mod
    from orc_bo.pipelines.common import Fluid

    fluids = [Fluid(name=f"F{i}", refprop=f"F{i}") for i in range(4)]
    onehot = torch.eye(len(fluids), dtype=DTYPE)
    metadata = [(i, None, 1.0) for i in range(4)]
    p_real = torch.tensor([[350.0, 3.0e6], [380.0, 3.5e6], [410.0, 4.0e6], [440.0, 4.5e6]],
                          dtype=DTYPE)
    norm = PropNormalizer(("Tc", "Pc"))
    norm.fit_from_real_points(p_real)
    target = torch.tensor([[550.0, 7.0e6]], dtype=DTYPE)
    evaluated = {(i, None, 1.0) for i in range(4)}

    def fail_gp(*a, **k):
        raise AssertionError("fit_property_gp must not be called when pure library is exhausted")

    monkeypatch.setattr(targeting_mod, "fit_property_gp", fail_gp)
    cfg = replace(AppConfig(), bo=replace(AppConfig().bo, num_restarts=2, raw_samples=16,
                                          mc_samples=16))
    meta_out, p_out, _, results = targeting_mod.run_targeting(
        target, list(metadata), p_real.clone(), norm, onehot, evaluated, fluids, cfg,
        radius=0.01, budget_per_target=3, mode="pure",
        measure=lambda sel: (_ for _ in ()).throw(AssertionError("measure should not be called")),
    )
    assert len(meta_out) == 4 and p_out.shape[0] == 4
    assert results[0]["success"] is False


def test_run_targeting_never_appends_duplicate_selection(monkeypatch):
    """If snap_selection can only return an already-evaluated mixture, run_targeting must
    stop cleanly without re-measuring or appending duplicates."""
    from dataclasses import replace

    from orc_bo import targeting as targeting_mod
    from orc_bo.pipelines.common import Fluid

    fluids = [Fluid(name=f"F{i}", refprop=f"F{i}") for i in range(4)]
    onehot = torch.eye(len(fluids), dtype=DTYPE)
    metadata = [(0, 1, 0.5), (1, 2, 0.5), (2, 3, 0.5)]
    p_real = torch.tensor([[350.0, 3.0e6], [400.0, 4.0e6], [450.0, 5.0e6]], dtype=DTYPE)
    norm = PropNormalizer(("Tc", "Pc"))
    norm.fit_from_real_points(p_real)
    target = torch.tensor([[550.0, 7.0e6]], dtype=DTYPE)
    evaluated = set(metadata)

    monkeypatch.setattr(targeting_mod, "snap_selection", lambda *a, **k: (0, 1, 0.5))
    cfg = replace(AppConfig(), bo=replace(AppConfig().bo, num_restarts=2, raw_samples=16,
                                          mc_samples=16))
    meta_out, p_out, _, results = targeting_mod.run_targeting(
        target, list(metadata), p_real.clone(), norm, onehot, evaluated, fluids, cfg,
        radius=0.01, budget_per_target=3, mode="mixture",
        measure=lambda sel: (_ for _ in ()).throw(AssertionError("duplicate must not be measured")),
    )
    assert len(meta_out) == 3 and p_out.shape[0] == 3
    assert results[0]["success"] is False


def test_run_targeting_reuses_round1_hyperparams_on_subsequent_rounds(monkeypatch):
    """Within one targeting call, fit_gpytorch_mll should fit GPR1 on Round 1 and reuse those
    hyperparameters on Rounds 2 and 3 when normalizer bounds do not expand."""
    from dataclasses import replace

    from orc_bo import targeting as targeting_mod
    from orc_bo.pipelines.common import Fluid

    fluids = [Fluid(name=f"F{i}", refprop=f"F{i}") for i in range(6)]
    onehot = torch.eye(len(fluids), dtype=DTYPE)
    metadata = [(0, 1, 0.5), (1, 2, 0.5), (2, 3, 0.5), (3, 4, 0.5)]
    p_real = torch.tensor([[300.0, 2.0e6], [350.0, 3.0e6], [450.0, 5.0e6], [500.0, 6.0e6]],
                          dtype=DTYPE)
    norm = PropNormalizer(("Tc", "Pc"))
    norm.fit_from_real_points(p_real)
    target = torch.tensor([[700.0, 8.5e6]], dtype=DTYPE)
    evaluated = set(metadata)

    mll_calls = {"n": 0}
    real_fit = targeting_mod.fit_gpytorch_mll

    def counting_fit(*a, **k):
        mll_calls["n"] += 1
        return real_fit(*a, **k)

    monkeypatch.setattr(targeting_mod, "fit_gpytorch_mll", counting_fit)

    measured = []

    def in_bounds_measure(sel):
        measured.append(sel)
        k = len(measured)
        return torch.tensor([360.0 + 10.0 * k, 3.2e6 + 0.1e6 * k], dtype=DTYPE)

    cfg = replace(AppConfig(), bo=replace(AppConfig().bo, num_restarts=2, raw_samples=16,
                                          mc_samples=16))
    meta_out, p_out, _, results = targeting_mod.run_targeting(
        target, list(metadata), p_real.clone(), norm, onehot, evaluated, fluids, cfg,
        radius=0.01, budget_per_target=3, mode="mixture", measure=in_bounds_measure,
    )
    assert len(measured) == 3
    assert len(meta_out) == 7 and p_out.shape[0] == 7
    assert mll_calls["n"] == 1
    assert results[0]["success"] is False
