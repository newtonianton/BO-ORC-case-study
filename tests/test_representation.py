"""Tests for the chemical-representation ablation (one-hot vs physico-chemical descriptors).

The load-bearing guarantee is that the DEFAULT ("onehot") path is byte-identical to the
historical behaviour: ``feature_matrix`` must return exactly the identity, so every existing
result -- and the golden values -- are untouched. The rest pins the descriptor mechanism that
the ablation exists to test: chemically similar fluids sit close together, unlike one-hot where
every pair is equidistant.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import torch

from orc_bo.config import AppConfig, BOConfig, load_config
from orc_bo.descriptors import descriptor_matrix, feature_matrix
from orc_bo.geometry import snap_selection
from orc_bo.pipelines.common import load_fluids

DATA = Path(__file__).resolve().parents[1] / "orc_bo" / "data" / "Joback_Refrigerants.csv"


def _fluids():
    return load_fluids(DATA)


def _descriptor_cfg():
    base = AppConfig()
    return replace(base, bo=replace(base.bo, chem_representation="descriptor"))


def test_representation_defaults_to_onehot():
    """Default through BOTH constructors -- only load_config applies env overrides, so both
    are pinned (mirrors the step8_proposal / init_uniform_composition default tests)."""
    assert BOConfig().chem_representation == "onehot"
    assert AppConfig().bo.chem_representation == "onehot"
    assert load_config().bo.chem_representation == "onehot"


def test_env_override_selects_descriptor(monkeypatch):
    monkeypatch.setenv("ORC_BO_CHEM_REPR", "descriptor")
    assert load_config().bo.chem_representation == "descriptor"


def test_onehot_feature_matrix_is_exactly_the_identity():
    """The baseline guard: the one-hot representation must be the identity to the bit, so a
    Candidate's feature vector and every derived bound are unchanged from the historical code.
    """
    fluids = _fluids()
    M = feature_matrix(fluids, AppConfig())
    assert M.shape == (len(fluids), len(fluids))
    assert torch.equal(M, torch.eye(len(fluids), dtype=torch.double))


def test_descriptor_matrix_is_low_dim_and_unit_scaled():
    fluids = _fluids()
    D, _ = descriptor_matrix(fluids)
    assert D.shape[0] == len(fluids)
    assert 1 < D.shape[1] <= 12, "descriptor set must stay low-dim for a GP over ~58 fluids"
    assert float(D.min()) >= 0.0 and float(D.max()) <= 1.0
    # min-max scaling: every column touches both 0 and 1 somewhere in the library.
    assert torch.allclose(D.min(dim=0).values, torch.zeros(D.shape[1], dtype=torch.double), atol=1e-9)
    assert torch.allclose(D.max(dim=0).values, torch.ones(D.shape[1], dtype=torch.double), atol=1e-9)


def test_mixture_blends_stay_inside_the_unit_cube():
    """Convex blends of normalised descriptors stay in [0,1], which is what keeps the
    acquisition box [0,1]^d valid for mixtures exactly as for pures."""
    D, _ = descriptor_matrix(_fluids())
    for x1 in (0.05, 0.3, 0.5, 0.7, 0.95):
        blend = x1 * D[0] + (1 - x1) * D[7]
        assert float(blend.min()) >= 0.0 and float(blend.max()) <= 1.0


def test_similar_fluids_are_near_and_dissimilar_far():
    """The mechanism the ablation tests: descriptors give the GP structure to generalise over.

    In one-hot space every distinct pair is exactly sqrt(2) apart, so the surrogate cannot tell
    a chemically-close pair from a chemically-distant one. Descriptors must not have that flaw.
    """
    fluids = _fluids()
    idx = {f.name: j for j, f in enumerate(fluids)}
    D, _ = descriptor_matrix(fluids)

    def dd(a, b):
        return float(torch.norm(D[idx[a]] - D[idx[b]]))

    # Homologous alkanes are close; an alkane vs water is far.
    assert dd("n-Pentane", "n-Hexane") < dd("n-Pentane", "Water")
    # Adjacent siloxanes are closer to each other than to a small polar molecule.
    assert dd("D4", "D5") < dd("D4", "Water")

    # One-hot: EVERY distinct pair is sqrt(2). This is exactly the limitation being removed.
    M = feature_matrix(fluids, AppConfig())
    root2 = math.sqrt(2.0)
    for a, b in [("n-Pentane", "n-Hexane"), ("n-Pentane", "Water"), ("D4", "D5")]:
        assert abs(float(torch.norm(M[idx[a]] - M[idx[b]])) - root2) < 1e-9


def test_descriptor_snapping_returns_valid_selections():
    fluids = _fluids()
    D = feature_matrix(fluids, _descriptor_cfg())
    torch.manual_seed(0)
    for _ in range(20):
        x = torch.rand(D.shape[1], dtype=torch.double)
        j, none, x1 = snap_selection("pure", x, D, set(), 0.01, 0.05,
                                     representation="descriptor")
        assert 0 <= j < len(fluids) and none is None and x1 == 1.0

        j1, j2, x1 = snap_selection("mixture", x, D, set(), 0.01, 0.05,
                                    representation="descriptor")
        assert j2 is not None and j1 != j2
        assert 0.05 <= x1 <= 0.95


def test_every_fluid_has_a_descriptor():
    """A missing SMILES/descriptor row would silently distort one fluid; fail loudly instead."""
    fluids = _fluids()
    D, _ = descriptor_matrix(fluids)          # raises KeyError if any fluid is absent
    assert D.shape[0] == len(fluids)
    assert torch.isfinite(D).all()
