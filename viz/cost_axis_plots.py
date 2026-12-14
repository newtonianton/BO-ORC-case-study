"""Best-so-far vs CUMULATIVE COST at non-zero property-screen prices (re-priced).

Both campaigns ran with lab_cost=0, and screen spend never influences what either arm
proposes -- so charging screens after the fact is exact, not approximate: a run charged
p per screen would have made the identical sequence of decisions and simply been STOPPED
by the pot earlier. Each seed's re-priced cost path is therefore

    cost(k) = process_cost * k  +  p * (stage1_offset + cumsum(screens)[k])

with stage1_offset = n_lab_screens from summary.txt for two-stage (its 150 Stage-1
screens predate the RunWriter baseline, so they are NOT in the per-row column) and 0 for
one-stage (its column's row 1 already carries the init batch).

Reading the figure both ways (the two framings of CLAUDE.md section 2):
  * fixed RESOURCE: read every curve at the vertical pot line (5,000 units) -- what each
    arm achieves when screens genuinely compete with simulations for one budget.
  * fixed EFFORT: follow each curve to its end -- all evaluations run; the horizontal
    stretch of two-stage past one-stage's endpoint IS its screening bill.

Aggregation rules (learned the hard way, CLAUDE.md section 6): per-seed curves are step
functions on a common cost grid, defined from the seed's first VALID evaluation to its
final one; the median is drawn only where ALL seeds are defined (left edge: last seed to
enter; right edge: first seed to finish), so it is a true median of the same 50 seeds
everywhere and cannot dip or kick from pool-composition changes.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PROCESS_COST = 50.0
POT = 5000.0
PRICES = [1, 2, 5]
STAGES = ["one-stage", "two-stage"]
KEY = {"one-stage": "onestage", "two-stage": "twostage"}

SYSTEMS = {
    "ORC (campaign_v2, mixture)": dict(
        tree=REPO / "bench" / "campaign_v2", mode="mixture", scale=100.0,
        valid=lambda e: (e > 0) & (e < style.ORC_ETA_CEIL), ylabel="best-so-far efficiency  η (%)",
        ylim=(10.4, 12.1)),
    "membrane (membrane_v1, mixture)": dict(
        tree=REPO / "bench" / "membrane_v1", mode="mixture", scale=1.0,
        valid=lambda e: e > -299.0, ylabel="best-so-far objective",
        ylim=(1150, 1560)),
}


def stage1_offset(seed_dir: Path) -> float:
    """Screens spent before the writer's baseline (two-stage Stage-1); 0 for one-stage,
    where n_lab_screens equals the column total (verified on campaign_v2/membrane_v1)."""
    txt = (seed_dir / "summary.txt").read_text()
    lab = int(re.search(r"n_lab_screens:\s*(\d+)", txt).group(1))
    loop = re.search(r"n_loop_screens:\s*(\d+)", txt)
    return float(lab) if loop is not None else 0.0


def seed_curves(tree: Path, arm: str, price: float, valid, scale: float):
    """List of (cost_at_eval, best_so_far) step curves, one per seed."""
    out = []
    for f in sorted((tree / arm).glob("seed_*/scbo_results.csv")):
        d = pd.read_csv(f)
        eta = pd.to_numeric(d["eta"], errors="coerce").to_numpy(float)
        ok = np.isfinite(eta) & valid(eta)
        e = np.where(ok, eta, -np.inf)
        run = np.maximum.accumulate(e)
        cost = PROCESS_COST * np.arange(1, len(d) + 1) \
            + price * (stage1_offset(f.parent) + d["screens"].to_numpy(float).cumsum())
        started = run > -np.inf
        if not started.any():
            continue
        out.append((cost[started], run[started] * scale))
    return out


def median_on_grid(curves, grid):
    """Median/IQR of step curves on a cost grid, only where EVERY curve is defined."""
    vals = np.full((len(curves), len(grid)), np.nan)
    for i, (c, v) in enumerate(curves):
        idx = np.searchsorted(c, grid, side="right") - 1
        inside = (grid >= c[0]) & (grid <= c[-1])
        vals[i, inside] = v[np.clip(idx[inside], 0, len(v) - 1)]
    full = ~np.isnan(vals).any(axis=0)
    med = np.where(full, np.nanmedian(vals, axis=0), np.nan)
    lo = np.where(full, np.nanpercentile(vals, 25, axis=0), np.nan)
    hi = np.where(full, np.nanpercentile(vals, 75, axis=0), np.nan)
    return med, lo, hi, vals


def main():
    style.apply_style()
    fig, axes = plt.subplots(len(SYSTEMS), len(PRICES), figsize=(15, 8.6),
                             sharey="row", sharex=True)
    print("=== fixed-RESOURCE readout: median best-so-far when exactly the pot is spent ===")
    for r, (sysname, S) in enumerate(SYSTEMS.items()):
        for c, price in enumerate(PRICES):
            ax = axes[r, c]
            at_pot = {}
            for stage in STAGES:
                curves = seed_curves(S["tree"], f"{KEY[stage]}_{S['mode']}",
                                     price, S["valid"], S["scale"])
                top = max(cv[0][-1] for cv in curves)
                grid = np.linspace(PROCESS_COST, top, 700)
                med, lo, hi, vals = median_on_grid(curves, grid)
                col = style.STAGE_COLOR[stage]
                ax.fill_between(grid, lo, hi, color=col, alpha=0.15, linewidth=0)
                ax.plot(grid, med, color=col, lw=2.0, label=stage)
                # per-seed value when the pot runs out (last affordable eval), for stats
                at_pot[stage] = np.array(
                    [v[cst <= POT][-1] for cst, v in curves if (cst <= POT).any()])
            ax.axvline(POT, color=style.INK, lw=1.0)
            if r == 0:
                ax.set_title(f"screen price {price} (process 50)")
            if c == 0:
                ax.set_ylabel(S["ylabel"])
            ax.set_ylim(*S["ylim"])
            d = np.median(at_pot["two-stage"]) - np.median(at_pot["one-stage"])
            print(f"  {sysname:<32} price {price}:  one {np.median(at_pot['one-stage']):8.2f}"
                  f"   two {np.median(at_pot['two-stage']):8.2f}   diff {d:+7.2f}")
        axes[r, 0].annotate(sysname, (0.02, 0.97), xycoords="axes fraction",
                            fontsize=10, fontweight="bold", va="top")
    for ax in axes[-1]:
        ax.set_xlabel("cumulative cost (lab units)")
    axes[0, -1].legend(loc="lower right", fontsize=9)
    fig.suptitle("Best-so-far vs cumulative cost when property screens are NOT free",
                 y=1.005, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.035,
             "black line = the resource pot (5,000 units): read curves AT the line for the fixed-budget verdict; "
             "the tail past it is the fixed-effort overspend (two-stage's screening bill).\n"
             "Re-pricing is exact because screens were free in the runs and never influence proposals: "
             "a charged run makes identical decisions, stopped earlier by the pot.\n"
             "screens actually bought -- ORC: one-stage ~104, two-stage 150 + ~109 loop · "
             "membrane: one-stage 100, two-stage 150 + ~238 loop.  Median of 50 seeds, "
             "drawn only where all seeds are defined.",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "cost_axis", figdir=REPO / "viz" / "figures" / "analysis")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
