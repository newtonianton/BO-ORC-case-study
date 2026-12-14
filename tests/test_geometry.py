"""Tests for the geometric projection (pure vertex snap and mixture edge snap)."""
from __future__ import annotations

import torch

from orc_bo import geometry
from orc_bo.geometry import (
    MAX_MOLE_FRAC,
    MIN_MOLE_FRAC,
    snap_composition_to_threshold,
    snap_to_mixture,
    snap_to_vertex,
)

DTYPE = torch.double


def _onehot(n: int) -> torch.Tensor:
    return torch.eye(n, dtype=DTYPE)


def test_snap_to_vertex_picks_largest_coordinate():
    oh = _onehot(4)
    assert snap_to_vertex(torch.tensor([0.1, 0.7, 0.1, 0.1], dtype=DTYPE), oh) == 1
    assert snap_to_vertex(torch.tensor([0.9, 0.0, 0.0, 0.1], dtype=DTYPE), oh) == 0


def test_snap_to_vertex_ties_resolve_to_smallest_index():
    oh = _onehot(3)
    assert snap_to_vertex(torch.tensor([0.5, 0.5, 0.0], dtype=DTYPE), oh) == 0


def test_snap_composition_rounds_and_clips():
    assert snap_composition_to_threshold(0.527, 0.01) == 0.53
    assert snap_composition_to_threshold(0.524, 0.01) == 0.52
    # Clipping to the configured bounds.
    assert snap_composition_to_threshold(0.001, 0.01) == MIN_MOLE_FRAC
    assert snap_composition_to_threshold(0.999, 0.01) == MAX_MOLE_FRAC


def test_snap_to_mixture_never_returns_pure():
    oh = _onehot(5)
    for point in ([0.95, 0.03, 0.02, 0, 0], [0.5, 0.5, 0, 0, 0], [0.7, 0.3, 0, 0, 0]):
        j1, j2, x1 = snap_to_mixture(torch.tensor(point, dtype=DTYPE), oh, set())
        assert j2 is not None
        assert j1 != j2
        assert MIN_MOLE_FRAC <= x1 <= MAX_MOLE_FRAC


def test_snap_to_mixture_midpoint_is_balanced():
    oh = _onehot(3)
    j1, j2, x1 = snap_to_mixture(torch.tensor([0.5, 0.5, 0.0], dtype=DTYPE), oh, set())
    assert {j1, j2} == {0, 1}
    assert 0.4 < x1 < 0.6


def test_snap_to_mixture_realizes_what_was_requested():
    """The realized blend must match the suggestion, not mirror it.

    ``x1`` is the mole fraction of ``j1``, the vertex NEAREST the suggestion, so a suggestion
    dominated by one fluid must realize as a blend dominated by that same fluid. Regression:
    the projection (which runs 0 at j1 -> 1 at j2, i.e. distance travelled AWAY from j1) was
    used directly as x1, so a request for 80% of fluid 0 was evaluated as 20% of fluid 0.
    """
    oh = _onehot(3)
    for want, other in ((0.80, 0.20), (0.95, 0.05), (0.60, 0.40)):
        pt = torch.tensor([want, other, 0.0], dtype=DTYPE)
        j1, j2, x1 = snap_to_mixture(pt, oh, set())
        assert j1 == 0 and j2 == 1
        assert abs(x1 - want) < 0.02, f"requested {want:.2f} of fluid 0, realized {x1:.2f}"
        assert x1 >= 0.5, "the nearest vertex must be the majority component"


def test_snap_to_mixture_at_a_vertex_is_dominated_by_that_fluid():
    """A suggestion sitting on a vertex realizes as (almost) that pure fluid, clipped to
    ``MAX_MOLE_FRAC`` -- previously it came back as 5% of that fluid and 95% of another."""
    oh = _onehot(3)
    pt = oh[2].clone() * 0.99 + 0.001
    j1, _, x1 = snap_to_mixture(pt, oh, set())
    assert j1 == 2
    assert x1 == MAX_MOLE_FRAC


def test_snap_to_mixture_requires_two_components():
    oh = _onehot(1)
    try:
        snap_to_mixture(torch.tensor([1.0], dtype=DTYPE), oh, set())
    except ValueError:
        return
    raise AssertionError("Expected ValueError for a single-component space")


def test_is_composition_novel_same_edge_threshold():
    evaluated = {(0, 1, 0.70)}
    # Within threshold on the same edge -> not novel.
    assert not geometry.is_composition_novel(0, 1, 0.705, evaluated, 0.01)
    # Far on the same edge -> novel.
    assert geometry.is_composition_novel(0, 1, 0.50, evaluated, 0.01)
    # Reversed component order maps x1 -> 1 - x1.
    assert not geometry.is_composition_novel(1, 0, 0.30, evaluated, 0.01)


def test_is_composition_novel_handles_float_rounding():
    """Adjacent 1%-grid compositions must not be falsely rejected by IEEE-754 rounding
    (e.g. abs(0.29 - 0.28) == 0.009999999999999953 < 0.01)."""
    assert geometry.is_composition_novel(0, 1, 0.29, {(0, 1, 0.28)}, 0.01)
    assert geometry.is_composition_novel(0, 1, 0.15, {(0, 1, 0.14)}, 0.01)


def test_canonical_keys_are_order_independent():
    assert geometry.mixture_key_canonical(0, 1, 0.7) == (0, 1, 0.7)
    assert geometry.mixture_key_canonical(1, 0, 0.3) == (0, 1, 0.7)
    assert geometry.edge_key_canonical(2, 1) == (1, 2)
    assert geometry.edge_key_canonical(2, 2) is None


def test_refprop_mixture_string_format():
    assert geometry.make_refprop_mixture_string("R32", "R125", 0.7) == (
        "REFPROP::R32[0.70000000]&R125[0.30000000]"
    )


def test_lhs_initialisation_split_pure_vs_mixture():
    """Both pipelines' init: pure LHS points snap to distinct vertices; mixture LHS
    points project onto binary edges (never a vertex). Regression for the mode split."""
    from scipy.stats import qmc

    from orc_bo.geometry import snap_selection

    t_dim = 8
    oh = _onehot(t_dim)
    lhs = torch.tensor(qmc.LatinHypercube(d=t_dim, seed=0).random(4), dtype=DTYPE)

    evaluated: set = set()
    pure_keys = []
    for k in range(4):
        key = snap_selection("pure", lhs[k], oh, evaluated)
        evaluated.add(key)
        pure_keys.append(key)
    assert all(j2 is None and x1 == 1.0 for (_, j2, x1) in pure_keys)
    assert len({j1 for (j1, _, _) in pure_keys}) == 4  # novelty: all distinct fluids

    evaluated = set()
    for k in range(4):
        j1, j2, x1 = snap_selection("mixture", lhs[k], oh, evaluated)
        evaluated.add((j1, j2, x1))
        assert j2 is not None and j1 != j2
        assert MIN_MOLE_FRAC <= x1 <= MAX_MOLE_FRAC
