"""Two trajectory figures on the 2026-08 shared-init / new-cost-model campaigns.

  1. ``campaign_v2_trajectory.png`` -- the definitive one-stage vs two-stage comparison
     (bench/campaign_v2, one-hot, shared initial design), best-so-far vs evaluation, per mode.
  2. ``representation_ablation.png`` -- one-hot (bench/campaign_v2) vs descriptor
     (bench/repr_ablation/descriptor), best-so-far vs evaluation, stage x mode grid.

Axis choice follows the house rule (CLAUDE.md s6): best-so-far vs EVALUATION, all evals, no cost
truncation. Aggregate = median across seeds with a 25-75 IQR band (robust to outliers).

One physically-impossible row is masked: bench/campaign_v2/twostage_mixture/seed_023 records
cis-2-Butene[0.71]&HeavyWater[0.29] at eta=24.2% (pressure ratio 1.2 -- a bad REFPROP property
evaluation for the D2O mixture). Any eta above ETA_CEIL is dropped before the running max, so it
neither raises nor lowers best-so-far.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ETA_CEIL = 0.135        # legit optimum ~13.3%; anything above is a spurious property evaluation
MODES = ["pure", "mixture"]
STAGES = ["one-stage", "two-stage"]
STAGE_KEY = {"one-stage": "onestage", "two-stage": "twostage"}

# Representation palette (Plot 2): baseline grey vs "new thing" burnt orange -- deliberately
# NOT the stage blue/aqua, so the two figures never get confused.
REPR_COLOR = {"one-hot": "#5b5b5b", "descriptor": "#c1440e"}


def best_so_far_matrix(tree: Path, arm: str, n: int = 100) -> np.ndarray:
    """seeds x n array of best-so-far eta (%). Invalid rows (eta>ETA_CEIL) are ignored by the
    running max; a seed shorter than n holds its final value forward (its run terminated)."""
    rows = []
    for f in sorted((tree / arm).glob("seed_*/scbo_results.csv")):
        # File row order IS chronology. Do NOT sort by 'order': one-stage restarts that
        # counter at 1 for the OPT phase (INIT 1..20, OPT 1..80), so sorting interleaves
        # the phases and shifts one-stage's early gains leftward. Two-stage's counter is
        # global 1..100, so it is unaffected either way.
        d = pd.read_csv(f)
        eta = np.array(d["eta"].to_numpy(dtype=float), copy=True)
        eta[~np.isfinite(eta)] = -np.inf
        eta[eta > ETA_CEIL] = -np.inf          # mask spurious values
        eta[eta <= 0] = -np.inf                # infeasible penalty points don't count
        run = np.maximum.accumulate(eta)
        run[run == -np.inf] = np.nan           # no valid eval yet
        if len(run) < n:                       # terminated early -> hold last value
            run = np.concatenate([run, np.full(n - len(run), run[-1])])
        rows.append(run[:n] * 100.0)
    return np.vstack(rows)


def median_band(mat: np.ndarray):
    """Median and IQR across seeds, drawn only once EVERY seed has a valid value.

    Early evals can be NaN for a seed whose first evaluations were all infeasible (masked).
    nanmedian over a growing pool is NOT a median of monotone curves: each late-entering
    seed arrives with a low first value and can pull the aggregate DOWN (cull20 two-stage:
    10.46 -> 9.37 at eval 3 as 18 seeds joined). Every per-seed curve is a running max and
    monotone; only the pool composition changed. Suppressing the incomplete-pool region
    keeps the drawn median a true median of the same 50 seeds everywhere."""
    full = ~np.isnan(mat).any(axis=0)
    med = np.where(full, np.nanmedian(mat, axis=0), np.nan)
    lo = np.where(full, np.nanpercentile(mat, 25, axis=0), np.nan)
    hi = np.where(full, np.nanpercentile(mat, 75, axis=0), np.nan)
    return med, lo, hi


def plot_campaign_v2():
    tree = REPO / "bench" / "campaign_v2"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for ax, mode in zip(axes, MODES):
        for stage in STAGES:
            arm = f"{STAGE_KEY[stage]}_{mode}"
            med, lo, hi = median_band(best_so_far_matrix(tree, arm))
            x = np.arange(1, len(med) + 1)
            c = style.STAGE_COLOR[stage]
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, linewidth=0)
            ax.plot(x, med, color=c, lw=2.0, label=stage)
        # Init/BO boundaries: solid black verticals, no on-plot labels (see figure caption).
        for n_init in (10, 20):
            ax.axvline(n_init, color=style.INK, lw=1.0)
        ax.set_title(f"{mode}  (n=50)")
        ax.set_xlabel("evaluation")
        ax.set_xlim(1, 100)
        ax.set_ylim((10.1, 11.1) if mode == "pure" else (9.5, 12.3))
    axes[0].set_ylabel("best-so-far efficiency  η (%)")
    axes[1].legend(loc="lower right")
    fig.suptitle("campaign_v2 · one-stage vs two-stage · shared init, new cost model",
                 y=1.02, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.05,
             "black lines = init ends / BO starts:  two-stage: eval 10 · one-stage: eval 20\n"
             "one-stage — init simulations: 20 (first of shared pool) · init screens: 20 · "
             "screens per proposal: 1\n"
             "two-stage — init simulations: 10 (maximin) · init screens: 150 · screens per proposal: ~3 "
             "(median loop screens: 109 mixture)\n"
             "lab_cost: 0 · simulation cost: 50 · pot: 5,000",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "campaign_v2_trajectory",
                        figdir=REPO / "viz" / "figures" / "campaign_v2")
    plt.close(fig)
    return out


def plot_representation_ablation():
    trees = {"one-hot": REPO / "bench" / "campaign_v2",
             "descriptor": REPO / "bench" / "repr_ablation" / "descriptor"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for i, stage in enumerate(STAGES):
        for j, mode in enumerate(MODES):
            ax = axes[i][j]
            arm = f"{STAGE_KEY[stage]}_{mode}"
            for repr_name, tree in trees.items():
                med, lo, hi = median_band(best_so_far_matrix(tree, arm))
                x = np.arange(1, len(med) + 1)
                c = REPR_COLOR[repr_name]
                ax.fill_between(x, lo, hi, color=c, alpha=0.13, linewidth=0)
                ax.plot(x, med, color=c, lw=2.0, label=repr_name)
            ax.set_title(f"{stage} · {mode}")
            ax.set_xlim(1, 100)
            ax.set_ylim((10.1, 11.1) if mode == "pure" else (9.5, 12.3))
            if i == 1:
                ax.set_xlabel("evaluation")
            if j == 0:
                ax.set_ylabel("best-so-far η (%)")
    axes[0][0].legend(loc="lower right")
    fig.suptitle("Representation ablation · one-hot vs physico-chemical descriptors",
                 y=1.0, fontsize=12, fontweight="bold")
    out = style.savefig(fig, "representation_ablation",
                        figdir=REPO / "viz" / "figures" / "repr_ablation")
    plt.close(fig)
    return out


def summarise():
    """Print corrected mixture stats (bad row masked) so the numbers behind the plots are auditable."""
    print("Corrected mixture best-eta (eta>%.3f masked), median [IQR], mean:" % ETA_CEIL)
    for name, tree in [("campaign_v2 one-hot", REPO / "bench" / "campaign_v2"),
                       ("descriptor", REPO / "bench" / "repr_ablation" / "descriptor")]:
        for stage in STAGES:
            arm = f"{STAGE_KEY[stage]}_mixture"
            finals = best_so_far_matrix(tree, arm)[:, -1]
            q1, q3 = np.percentile(finals, [25, 75])
            print(f"  {name:22s} {stage:10s}  med {np.median(finals):.3f}  "
                  f"IQR [{q1:.3f},{q3:.3f}]  mean {finals.mean():.3f}  max {finals.max():.3f}")


if __name__ == "__main__":
    style.apply_style()
    summarise()
    print("wrote", plot_campaign_v2())
    print("wrote", plot_representation_ablation())
