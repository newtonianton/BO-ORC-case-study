"""Screening-cost sweep, re-costed from a free-screening campaign.

The source tree defaults to ``bench/hpc_campaign`` and can be overridden with the
``ORC_BO_BENCH`` environment variable or a positional argument. It previously pointed at
``bench/overnight``, whose one-stage arm predates the mixture-orientation and initial-design
fixes and is no longer comparable with its two-stage arm -- do not use that tree here again.

The tree must have been run with **free screening** (``lab_cost=0``) so that the trajectory is
price-independent. Cost never influences the search, so a run at any other price list is just
the *same* trajectory re-priced:

    one-stage:  cost after k evals = k * PROCESS_COST                 (no standalone screening)
    two-stage:  cost after k evals = L * lab_cost + k * PROCESS_COST  (L = n_lab_screens)

**A process-scale evaluation (one SCBO) always costs 50 units.** The swept variable is the price
of a lab-scale property screen: 0, 1, 2, or 5 units per column (equivalently a process-to-lab
multiple of infinity, 50x, 25x, 10x). Rows are the fluid mode. Colour encodes the *stage*, so the
two bands in a panel never collide.

Two complementary views come out of the same re-costing, and they answer different questions:

``main()`` -> ``ratio_sweep_fullrange.png`` -- **fixed effort.** Every arm runs its full 50 SCBOs,
so one-stage always spends exactly 50*50 = 2500 units and two-stage spends ``L*lab_cost`` more.
The screening bill is the *overspend past 2500*, read directly off the x-axis.

``main(budget=B)`` -> ``ratio_sweep_fixedbudget.png`` -- **fixed resource.** Every arm stops at B
units (default 2500, the all-SCBO spend), so a dearer screen buys two-stage fewer evaluations.

**Axis extent.** Each arm is drawn only as far as its data actually reaches -- 50 evals, plus the
screening offset for two-stage. Past that the arm is *out of data*, not converged, so the curve
**stops**; it is never held flat to fill the axis, which would read as a plateau the run never
demonstrated. That matters most for one-stage, which always ends at 2500 while two-stage runs on.
(Under ``budget`` the opposite convention is correct and is used: an arm that stopped because it
ran out of money legitimately holds its final best.)

Within a panel the aggregate stops at the *shortest* seed, so every point of the median and
its IQR band is computed over all 20 live seeds -- no survivorship dips (see CLAUDE.md 6).

Source tree: ``ORC_BO_BENCH`` (or argv[1]), defaulting to ``bench/hpc_campaign``.
"""
from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path
from typing import List, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style import MODES, REPO_ROOT, STAGE_COLOR, apply_style, savefig

TREE = Path(os.environ.get("ORC_BO_BENCH") or (REPO_ROOT / "bench" / "hpc_campaign"))
if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    TREE = Path(sys.argv[1])
FIGDIR = Path(__file__).resolve().parent / "figures" / "ratio_sweep_fixedbudget"

PROCESS_COST = 50.0        # one SCBO evaluation, fixed across every column
LAB_COSTS = [0.0, 1.0, 2.0, 5.0]   # price of one property screen: the swept variable
Y_LIM = (0.10, 0.12)
_N_EVALS_FALLBACK = 50     # only used if the tree cannot be read


def _campaign_shape(tree: Path = TREE) -> tuple[int, int]:
    """(one-stage's evaluation count, seed count) read from the tree.

    Both are hardcodable mistakes waiting to happen: a 50-eval/20-seed tree and a 100-eval/
    50-seed tree need different numbers, and the FIXED-RESOURCE budget is derived from the
    former -- one-stage always runs its full ``cost_budget`` evaluations, so its horizon,
    ``n_evals * PROCESS_COST``, IS the all-SCBO spend everyone is truncated to. Reading it here
    keeps the truncation aimed at the right budget for whatever campaign is passed in.
    """
    n_evals, n_seeds = 0, 0
    for mode in MODES:
        files = sorted((tree / f"onestage_{mode}").glob("seed_*/scbo_results.csv"))
        if files:
            n_seeds = max(n_seeds, len(files))
            n_evals = max(n_evals, max(len(pd.read_csv(f)) for f in files))
    return (n_evals or _N_EVALS_FALLBACK), n_seeds


def all_scbo_cost(tree: Path = TREE) -> float:
    """The all-SCBO spend = one-stage's full evaluation horizon in units. This is the default
    fixed-resource budget and the reference line the two-stage screening bill is measured from."""
    return _campaign_shape(tree)[0] * PROCESS_COST


class Arm(NamedTuple):
    """One re-costed pipeline arm: per-seed cost axes + best-so-far efficiency curves."""

    costs: List[np.ndarray]   # per seed, cumulative lab-units after each evaluation
    bsf: List[np.ndarray]     # per seed, best-valid-eta-so-far after each evaluation

    @property
    def end(self) -> float:
        """Cost at which the *shortest* seed runs out of evaluations."""
        return min(float(c[-1]) for c in self.costs)


def _label(lab_cost: float) -> str:
    """Column title: the price of a PROPERTY screen (a lab-scale lookup of one chemical's
    properties -- not the `step8_proposal="screen"` forward-screening proposal strategy),
    with the implied process-to-lab multiple."""
    if lab_cost == 0:
        return "property screening free"
    return f"property screen = {lab_cost:g} u  ({PROCESS_COST / lab_cost:g}x)"


def _screens(seed_dir: Path) -> float:
    """Screens paid before the first recorded evaluation, from a seed's summary.txt.

    For two-stage this is the initial pool sweep; for one-stage it is the initial design's own
    lookups. Screens performed during the loop are carried per-row by the ``screens`` column
    (see :func:`_cost_path`), so the two must not be added twice.
    """
    m = re.search(r"n_lab_screens:\s*([0-9.]+)", (seed_dir / "summary.txt").read_text())
    return float(m.group(1)) if m else 0.0


def _cost_path(df: pd.DataFrame, seed_dir: Path, lab_cost: float) -> np.ndarray:
    """Cumulative cost after each evaluation, in units.

    Front-loaded Stage-1 screening is a flat offset; loop screening (two-stage's targeting
    inside Step 8) accrues *between* evaluations, so it is taken from the per-row ``screens``
    column and accumulated. Runs written before that column existed fall back to the offset
    alone, which is exact for `bench/overnight` (its `screen`-mode loop screens were never
    recorded) and understates any `inverse` run.
    """
    k = np.arange(1, len(df) + 1, dtype=float)
    loop = (np.cumsum(df["screens"].to_numpy(dtype=float))
            if "screens" in df.columns else np.zeros(len(df)))
    return (_screens(seed_dir) + loop) * lab_cost + k * PROCESS_COST


def _arm(config: str, lab_cost: float) -> Arm:
    """Re-cost every seed of ``config`` at this screen price (process cost is fixed)."""
    costs, bsf = [], []
    for f in sorted((TREE / config).glob("seed_*/scbo_results.csv")):
        df = pd.read_csv(f)
        if not len(df):
            continue
        # BOTH arms pay for their screens (changed 2026-08-07): determining a chemical's
        # properties is a prerequisite for simulating it, so one-stage buys one screen per
        # chemical it evaluates and two-stage buys many more. Zeroing one-stage's price here
        # would hand it free property knowledge and understate its cost.
        costs.append(_cost_path(df, f.parent, lab_cost))
        bsf.append(np.maximum.accumulate(np.clip(df["eta"].to_numpy(dtype=float), 0.0, None)))
    return Arm(costs, bsf)


def _band(arm: Arm, grid: np.ndarray, stat: str, budget: float | None):
    """Across-seed centre + 25-75th-pct band on ``grid``; NaN where a seed has no data.

    Each seed is a step function of cost. Past a seed's last evaluation the answer is unknown,
    so the seed is NaN'd and the aggregate ends -- *unless* ``budget`` is set, in which case the
    seed stopped because it could not afford more and its final best legitimately holds.
    """
    curves = []
    for cost, best in zip(arm.costs, arm.bsf):
        idx = np.searchsorted(cost, grid, side="right") - 1
        vals = np.where(idx >= 0, best[np.clip(idx, 0, len(best) - 1)], 0.0)
        if budget is None:
            vals = np.where(grid <= cost[-1], vals, np.nan)
        curves.append(vals)
    curves = np.vstack(curves)
    with warnings.catch_warnings():  # all-NaN past the arm's last evaluation: that is the point
        warnings.simplefilter("ignore", RuntimeWarning)
        centre = np.nanmean(curves, axis=0) if stat == "mean" else np.nanmedian(curves, axis=0)
        lo, hi = np.nanpercentile(curves, [25, 75], axis=0)
    return centre, lo, hi


def _draw(ax, arm: Arm, grid: np.ndarray, stage: str, stat: str, budget: float | None) -> None:
    centre, lo, hi = _band(arm, grid, stat, budget)
    # Stop the aggregate at the *shortest* seed. Seeds end at different costs (they screen
    # different numbers of fluids), and past the first one to finish the median would be taken
    # over a shrinking, self-selected pool -- survivorship, visible as a spurious jump at the
    # right edge. Every plotted point is therefore a true all-seeds median.
    if budget is None:
        live = grid <= arm.end
        centre, lo, hi = (np.where(live, v, np.nan) for v in (centre, lo, hi))
    color = STAGE_COLOR[stage]
    dashed = stage == "one-stage"
    ax.fill_between(grid, lo, hi, color=color, alpha=0.16, linewidth=0, zorder=1)
    ax.plot(grid, centre, color=color, linewidth=1.5 if dashed else 1.9,
            linestyle=(0, (4, 3)) if dashed else "-", zorder=4 if dashed else 5)
    # Terminal marker: where this arm stops evaluating (budget spent, or evaluations exhausted).
    stop = arm.end if budget is None else min(budget, arm.end)
    live = grid[np.isfinite(centre) & (grid <= stop)]
    if len(live):
        j = int(np.searchsorted(grid, live[-1]))
        ax.plot([grid[j]], [centre[j]], marker="o", markersize=5, color=color,
                markerfacecolor="white", markeredgewidth=1.4, zorder=6)


def _evals(arm: Arm, budget: float | None) -> int:
    """Evaluations the median seed completes (all of them when unclamped)."""
    if budget is None:
        return int(np.median([len(b) for b in arm.bsf]))
    return int(np.median([int(np.sum(c <= budget)) for c in arm.costs]))


def _bill(two: Arm) -> float:
    """Median two-stage screening bill in units: ``L * lab_cost``, the offset before eval 1."""
    return float(np.median([c[0] - PROCESS_COST for c in two.costs]))


def _note(one: Arm, two: Arm, lab_cost: float, budget: float | None, all_scbo: float) -> str:
    """Corner annotation. Under a budget the interesting number is how many evals each arm
    could afford; at full effort both always get their full count, so report the screening
    bill instead -- the only thing that differs between the columns."""
    if budget is not None:
        return f"{_evals(one, budget)} vs {_evals(two, budget)} evals"
    if lab_cost == 0:
        return f"{_evals(two, None)} evals each · property screens free"
    bill = _bill(two)
    return (f"{_evals(two, None)} evals each · property screens {bill:.0f} u "
            f"(+{bill / all_scbo:.0%})")


def main(figdir: Path = FIGDIR, stat: str = "median", budget: float | None = None) -> Path:
    apply_style()
    n_evals, n_seeds = _campaign_shape()
    all_scbo = n_evals * PROCESS_COST     # one-stage's full horizon; the reference line/budget
    ncol = len(LAB_COSTS)
    fig, axes = plt.subplots(len(MODES), ncol, figsize=(3.35 * ncol, 6.4),
                             sharey=True, sharex=True)

    arms = {(mode, lab): (_arm(f"onestage_{mode}", lab), _arm(f"twostage_{mode}", lab))
            for mode in MODES for lab in LAB_COSTS}
    # One x-axis for the whole grid: the columns differ only by the two-stage screening offset,
    # and a shared axis is what makes that overspend comparable between them. It reaches as far
    # as the data honestly does -- the dearest screen's two-stage arm -- and no further.
    x_max = budget if budget is not None else max(max(o.end, t.end) for o, t in arms.values())
    grid = np.linspace(0.0, x_max, 500)

    for r, mode in enumerate(MODES):
        for c, lab_cost in enumerate(LAB_COSTS):
            ax = axes[r][c]
            one, two = arms[(mode, lab_cost)]
            for arm, stage in ((one, "one-stage"), (two, "two-stage")):
                _draw(ax, arm, grid, stage, stat, budget)
            # One-stage always lands exactly on this line, so the green tail past it *is* the
            # screening bill, read straight off the axis.
            if budget is None:
                ax.axvline(all_scbo, color="#898781", lw=0.9, ls=(0, (2, 3)), zorder=0)
                if c == 0:
                    ax.text(all_scbo, Y_LIM[1], f"{all_scbo:g} u ",
                            fontsize=7, color="#52514e", ha="right", va="top")
            ax.set_xlim(0, x_max)
            ax.set_ylim(*Y_LIM)
            ax.text(0.97, 0.03, _note(one, two, lab_cost, budget, all_scbo),
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.5, color="#52514e")
            if r == 0:
                ax.set_title(_label(lab_cost), fontsize=10)
        axes[r][0].set_ylabel(f"{mode.capitalize()} fluids\nbest valid $\\eta$")

    proxies = [
        Line2D([0], [0], color=STAGE_COLOR["one-stage"], lw=1.5, linestyle=(0, (4, 3)),
               label="one-stage (no screening)"),
        Line2D([0], [0], color=STAGE_COLOR["two-stage"], lw=1.9, label="two-stage"),
    ]
    # Pure panels plateau at ~0.110, so the top of the first panel is the one reliably empty
    # region in both the clamped and the full-range view.
    axes[0][0].legend(handles=proxies, loc="upper right", fontsize=8, frameon=False)

    centre_word = "mean" if stat == "mean" else "median"
    stats = f"{centre_word} + 25-75th-pct IQR, {n_seeds} seeds"
    if budget is None:
        head = (f"FIXED-EFFORT property-screening-cost sweep: every arm runs {n_evals} SCBOs at "
                f"{PROCESS_COST:g} units each; only the property-screen price changes")
        sub = (f"one-stage therefore always spends {all_scbo:g} u -- two-stage's overspend "
               f"past that line IS its property-screening bill  ({stats})")
        foot = (f"cumulative cost (units, 1 SCBO = {PROCESS_COST:g} u) -- dots = last evaluation "
                "the data supports; curves stop there, they are not held flat")
        name = "ratio_sweep_fullrange"
    else:
        head = (f"FIXED-RESOURCE property-screening-cost sweep: every arm spends B={budget:g} "
                f"units, 1 SCBO = {PROCESS_COST:g} u")
        sub = ("a dearer property screen buys two-stage fewer evaluations  "
               f"({stats}; monotone by construction -- no survivorship dips)")
        foot = (f"cumulative cost (units) -- FIXED budget B = {budget:g}; "
                "dots = arm stops evaluating; finished seeds hold their final best")
        name = "ratio_sweep_fixedbudget"
    if stat == "mean":
        name += "_mean"

    fig.supxlabel(foot, fontsize=9)
    fig.suptitle(f"{head}\n{sub}", fontsize=11, weight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    out = savefig(fig, name, figdir)
    plt.close(fig)
    return out


if __name__ == "__main__":
    _budget = all_scbo_cost()                     # one-stage's full spend, from the tree
    print("wrote", main())                        # fixed effort: full SCBOs each, cost varies
    print("wrote", main(budget=_budget))          # fixed resource: same units each, evals vary
