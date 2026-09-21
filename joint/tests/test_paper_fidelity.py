"""Our cycle model must reproduce Chys et al. (2012) Table 4.

This is the validation the project has claimed for a long time (CLAUDE.md: "mean |delta eta|
about 0.11 pp") without anything in the repo actually checking it -- the run that produced the
number was a throwaway. Pinning it here stops a silent regression in the thermodynamics from
going unnoticed, which is the failure mode that matters most: every campaign conclusion rests
on the cycle model being right.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import validate_chys as vc  # noqa: E402


@pytest.fixture(scope="module")
def fidelity():
    results, _ = vc.check_a(verbose=False)
    if not results:
        pytest.skip("no reference fluid could be evaluated (backend unavailable)")
    return results


def test_reference_table_is_intact():
    """The transcribed Table 4 data itself, so a bad edit is caught before it skews a check."""
    rows = vc.load_reference()
    assert len(rows) == 19                      # 11 pure + 8 binary; ternaries excluded
    assert sum(1 for r in rows if r["comp2"]) == 8
    etas = [float(r["eta_pct"]) for r in rows]
    assert min(etas) == 8.58 and max(etas) == 11.58
    best = max(rows, key=lambda r: float(r["eta_pct"]))
    assert best["medium"] == "Isopentane-Hexane"   # the paper's best binary, 11.58 %
    for r in rows:
        assert 0.0 < float(r["x1"]) <= 1.0
        assert float(r["p_evap_bar"]) > float(r["p_cond_bar"]) > 0


def test_efficiency_matches_the_paper_where_comparable(fidelity):
    """Judged on the operating points that are feasible under OUR pinch constraint.

    Most of Table 4's points sit marginally outside it because Chys et al. optimised under
    their own heat-exchanger model; at those points our simulator returns an efficiency the
    optimiser would reject, so comparing there is not like-for-like. See
    ``validate_chys._comparable``.
    """
    comparable = vc._comparable(fidelity)
    assert comparable, "no reference point is feasible under our pinch constraint"
    mean_abs = sum(abs(r[3]) for r in comparable) / len(comparable)
    assert mean_abs <= vc.MAX_MEAN_ABS_ERROR_PP, (
        f"mean |delta| {mean_abs:.3f} pp over {len(comparable)} comparable points")
    worst = max(comparable, key=lambda r: abs(r[3]))
    assert abs(worst[3]) <= vc.MAX_SINGLE_ERROR_PP, f"{worst[0]} off by {worst[3]:+.3f} pp"


def test_no_reference_fluid_is_wildly_wrong(fidelity):
    """A loose guard across ALL reference points, comparable or not.

    The comparable-subset test above is the precise one, but it is small (n=4), so a gross
    thermodynamic error affecting only the excluded points would slip past it. Nothing should
    be off by a full percentage point at its own reported operating conditions.
    """
    for medium, paper, ours, delta, _pinch in fidelity:
        assert abs(delta) < 1.0, f"{medium}: ours {ours:.2f} % vs paper {paper:.2f} %"
