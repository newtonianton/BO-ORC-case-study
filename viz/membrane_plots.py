"""Membrane case-study figures (bench/membrane_v1, Hammond A.12 shaped variant).

Objective scale is the shaped membrane score (roughly -300..1550) -- the ORC eta masks do
NOT apply here. Validity = objective above the -300 infeasibility sentinel. The two dotted
lines are the ENUMERATED ground truths from scripts/make_polymer_library.py: best pure
polymer 1367.4 and best binary blend 1562.0 (+14.2 %, exact solver) -- the library is engineered so the
gap between them is only bridgeable by blending.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TREE = REPO / "bench" / "membrane_v1"
# EXACT optima from viz/membrane_truth.exact_optimum (2026-09-11). The earlier constants
# (1361.5 / 1545.3) came from scripts/make_polymer_library.py's GRID inner solve and
# under-reported both by ~0.4 % / ~1.1 %; the one-stage descriptor arm found the true
# optimum pair p030[0.48]&p086, exposing the gap.
PURE_BEST, BLEND_BEST = 1367.4, 1562.0
FEAS = -299.0
STAGES = ["one-stage", "two-stage"]
KEY = {"one-stage": "onestage", "two-stage": "twostage"}


def bsf(arm: str, n: int = 100) -> np.ndarray:
    rows = []
    for f in sorted(glob.glob(str(TREE / arm / "seed_*" / "scbo_results.csv"))):
        e = pd.to_numeric(pd.read_csv(f)["eta"], errors="coerce").to_numpy(copy=True)
        e[~np.isfinite(e)] = -np.inf
        e[e < FEAS] = -np.inf              # infeasibility sentinel rows don't count
        r = np.maximum.accumulate(e)
        if len(r) < n:
            r = np.concatenate([r, np.full(n - len(r), r[-1])])
        rows.append(r[:n])
    return np.vstack(rows)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, mode in zip(axes, ["pure", "mixture"]):
        for stage in STAGES:
            M = bsf(f"{KEY[stage]}_{mode}")
            med = np.nanmedian(M, axis=0)
            lo, hi = np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0)
            x = np.arange(1, M.shape[1] + 1)
            c = style.STAGE_COLOR[stage]
            ax.fill_between(x, lo, hi, color=c, alpha=0.14, linewidth=0)
            ax.plot(x, med, color=c, lw=2.0, label=stage)
            ax.plot(x, np.nanmax(M, axis=0), color=c, lw=0.9, ls="--", alpha=0.55)
        # Init/BO boundaries: solid black verticals (dotted lines are ground truths); no
        # on-plot labels -- the caption below the figure carries the init parameters.
        for n_init in (10, 20):
            ax.axvline(n_init, color=style.INK, lw=1.0)
        ax.axhline(PURE_BEST, color="#898781", lw=1.0, ls=":")
        ax.annotate(f"best pure polymer {PURE_BEST:.0f}", (3, PURE_BEST + 12),
                    fontsize=8, color="#898781")
        if mode == "mixture":
            ax.axhline(BLEND_BEST, color="#52514e", lw=1.0, ls=":")
            ax.annotate(f"best blend {BLEND_BEST:.0f}", (3, BLEND_BEST + 12),
                        fontsize=8, color="#52514e")
        ax.set_title(f"{mode}  (n=50)")
        ax.set_xlabel("evaluation")
        ax.set_xlim(1, 100)
        ax.set_ylim(600, 1620)
    axes[0].set_ylabel("best-so-far objective (shaped A.12 score)")
    axes[1].legend(loc="lower right", title="solid = median · dashed = best seed",
                   title_fontsize=8)
    fig.suptitle("Membrane case study: two-stage's property knowledge finally pays",
                 y=1.03, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.045,
             "black lines = init ends / BO starts:  two-stage: eval 10 · one-stage: eval 20\n"
             "one-stage — init simulations: 20 (random) · init screens: 20 · screens per proposal: 1\n"
             "two-stage — init simulations: 10 (maximin) · init screens: 150 · screens per proposal: ~3 "
             "(median loop screens: 238 mixture / 10 pure)\n"
             "lab_cost: 0 · simulation cost: 50 · pot: 5,000",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "membrane_trajectory",
                        figdir=REPO / "viz" / "figures" / "membrane_v1")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    style.apply_style()
    main()
