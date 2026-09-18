"""Cost-ratio sweep figures: best valid efficiency vs cumulative cost, faceted by cost ratio.

Cost is in lab-scale units (1 per screen). ``process_cost`` is how many lab-units one SCBO
evaluation costs -- the process-to-lab cost multiple (10x, 20x, ...). At a *larger* multiple
a screen is relatively cheaper, so two-stage fits more SCBO evaluations inside the same total
resource; at a smaller multiple its screening bill (a fixed L lab-units offset) buys fewer.

The figure is a grid of SMALL MULTIPLES: rows = fluid mode (pure / mixture), columns = cost
ratio (10x, 20x, 50x, free). Each panel shows just two series -- the two-stage arm at that
ratio (green) against the ratio-invariant one-stage baseline (blue dashed) -- so colour
encodes the *stage*, not the ratio, and the shaded bands never collide. Overlaying all four
ratios on one axis (an earlier design) put four bands of the same green hue on top of each
other and was unreadable; faceting is the fix. The x-grid is data-driven (reads the
cost-column max).

Each series carries a 25-75th-percentile IQR band (shaded) so the seed-to-seed spread is
visible, not just the centre line, and the y-axis is zoomed to 0.10-0.12 where the arms
actually separate. Two variants are rendered, differing only in the across-seed centre stat:
  ratio_sweep.png       - per-ratio MEDIAN across seeds (robust to outlier / slow seeds)
  ratio_sweep_mean.png  - per-ratio MEAN across seeds   (sensitive to slow/failed seeds; a
                          seed still at the penalty pulls the running mean down)

Cross-tree figure: reads several ``bench/`` trees, so ORC_BO_BENCH does not apply;
output goes to ``viz/figures/ratio_sweep/``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style import MODES, REPO_ROOT, STAGE_COLOR, apply_style, savefig

# Keyed by the process-to-lab cost multiple (process_cost): a process-scale SCBO evaluation
# costs this many lab-scale screens. Repopulate the tree names at the next re-run (each tree
# is a two-stage sweep at a fixed process_cost; the cost column is now in lab-scale units).
RATIO_TREES = {10: "final", 20: "final_pc20", 50: "final_pc50", 0: "final_pcfree"}  # 0 = free
BASELINE_TREE = "final"  # one-stage does no standalone screening -> ratio-invariant
# Column order for the facet grid: increasing screening cheapness (0 = free screening, last).
COL_ORDER = [10, 20, 50, 0]
FIGDIR = Path(__file__).resolve().parent / "figures" / "ratio_sweep"


def _ratio_label(process_cost: int) -> str:
    """Legend label for a process-to-lab cost multiple (0 = free screening)."""
    return "free screening" if process_cost == 0 else f"process = {process_cost}x lab"


def _max_cost() -> float:
    """Largest cumulative cost across all trees, so the x-grid auto-scales to lab-units."""
    hi = 0.0
    for tree in RATIO_TREES.values():
        for mode in MODES:
            for f in (REPO_ROOT / "bench" / tree / f"twostage_{mode}").glob(
                "seed_*/scbo_results.csv"
            ):
                df = pd.read_csv(f)
                if len(df) and "cost" in df.columns:
                    hi = max(hi, float(df["cost"].max()))
    return hi or 200.0


def _frames(tree: str, config: str) -> List[pd.DataFrame]:
    out = []
    for f in sorted((REPO_ROOT / "bench" / tree / config).glob("seed_*/scbo_results.csv")):
        df = pd.read_csv(f)
        if len(df) and "cost" in df.columns:
            out.append(df)
    return out


def _seed_curves(frames: List[pd.DataFrame], grid: np.ndarray) -> np.ndarray:
    """Each seed's best-valid-eta-so-far sampled as a step function on ``grid``."""
    curves = []
    for df in frames:
        cost = df["cost"].to_numpy(dtype=float)
        bsf = np.maximum.accumulate(np.clip(df["eta"].to_numpy(dtype=float), 0.0, None))
        idx = np.searchsorted(cost, grid, side="right") - 1
        curves.append(np.where(idx >= 0, bsf[np.clip(idx, 0, len(bsf) - 1)], 0.0))
    return np.vstack(curves)


def _summary_band(
    frames: List[pd.DataFrame], grid: np.ndarray, stat: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Across-seed centre ('median'/'mean') plus the 25-75th-pct IQR band on ``grid``.

    The centre line alone hides the seed-to-seed spread; the IQR band shows how tightly the
    20 seeds agree at each cost level (a wide band = an unreliable arm, not just a lower mean).
    """
    curves = _seed_curves(frames, grid)
    centre = np.mean(curves, axis=0) if stat == "mean" else np.median(curves, axis=0)
    lo, hi = np.percentile(curves, [25, 75], axis=0)
    return centre, lo, hi


def main(figdir: Path = FIGDIR, stat: str = "median") -> Path:
    apply_style()
    x_max = _max_cost()
    grid = np.linspace(0.0, x_max, 260)
    ncol = len(COL_ORDER)
    fig, axes = plt.subplots(len(MODES), ncol, figsize=(3.35 * ncol, 6.4),
                             sharey=True, sharex=True)

    for r, mode in enumerate(MODES):
        # The one-stage baseline is ratio-invariant -> the same curve in every column.
        base, base_lo, base_hi = _summary_band(
            _frames(BASELINE_TREE, f"onestage_{mode}"), grid, stat)
        for c, ratio in enumerate(COL_ORDER):
            ax = axes[r][c]
            ax.fill_between(grid, base_lo, base_hi, color=STAGE_COLOR["one-stage"],
                            alpha=0.15, linewidth=0, zorder=1)
            ax.plot(grid, base, color=STAGE_COLOR["one-stage"], linewidth=1.5,
                    linestyle=(0, (4, 3)), zorder=4)
            ts, ts_lo, ts_hi = _summary_band(
                _frames(RATIO_TREES[ratio], f"twostage_{mode}"), grid, stat)
            ax.fill_between(grid, ts_lo, ts_hi, color=STAGE_COLOR["two-stage"],
                            alpha=0.18, linewidth=0, zorder=2)
            ax.plot(grid, ts, color=STAGE_COLOR["two-stage"], linewidth=1.9, zorder=5)
            ax.set_xlim(0, x_max)
            ax.set_ylim(0.10, 0.12)  # zoom to the region where the arms actually differ
            if r == 0:
                ax.set_title(_ratio_label(ratio), fontsize=10)
        axes[r][0].set_ylabel(f"{mode.capitalize()} fluids\nbest valid $\\eta$")

    fig.supxlabel("cumulative cost  (lab-scale units)", fontsize=10)
    proxies = [
        Line2D([0], [0], color=STAGE_COLOR["one-stage"], lw=1.5, linestyle=(0, (4, 3)),
               label="one-stage (no screening)"),
        Line2D([0], [0], color=STAGE_COLOR["two-stage"], lw=1.9, label="two-stage"),
    ]
    axes[0][0].legend(handles=proxies, loc="upper left", fontsize=8, frameon=False)

    label = "mean" if stat == "mean" else "median"
    fig.suptitle("Best valid $\\eta$ vs cumulative cost, faceted by screening-cost ratio  "
                 f"(two-stage vs one-stage; {label} + 25-75th-pct IQR band, 20 seeds)",
                 fontsize=12, weight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    name = "ratio_sweep" if stat == "median" else "ratio_sweep_mean"
    out = savefig(fig, name, figdir)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print("wrote", main(stat="median"))
    print("wrote", main(stat="mean"))
