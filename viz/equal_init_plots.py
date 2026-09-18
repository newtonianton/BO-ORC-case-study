"""Equal-start ablation figures (bench/equal_init): both arms simulate the IDENTICAL
first-10 chemicals, so curves coincide to evaluation 10 by construction and everything
after is the value of two-stage's 150 free property screens + property-space machinery.

Verdict panel by panel: the divergence is ~zero on all three ORC libraries -- the
information demonstrably does NOT pay here, and now provably not because of the init.
Adds the best-seed envelope (dashed) so reachable ceilings and band tops read correctly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from ablation_plots import best_so_far_matrix, median_band  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LIBS = [("full (61 fluids)", "full", None),
        ("cull10 (51 fluids)", "cull10", 12.01),
        ("cull20 (41 fluids)", "cull20", 11.96)]
STAGES = ["one-stage", "two-stage"]
KEY = {"one-stage": "onestage", "two-stage": "twostage"}


def main():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (title, lib, ceil) in zip(axes, LIBS):
        tree = REPO / "bench" / "equal_init" / lib
        for stage in STAGES:
            M = best_so_far_matrix(tree, f"{KEY[stage]}_mixture")
            med, lo, hi = median_band(M)
            x = np.arange(1, len(med) + 1)
            c = style.STAGE_COLOR[stage]
            ax.fill_between(x, lo, hi, color=c, alpha=0.14, linewidth=0)
            ax.plot(x, med, color=c, lw=2.0, label=stage)
            ax.plot(x, np.nanmax(M, axis=0), color=c, lw=0.9, ls="--", alpha=0.55)
        # Shared init/BO boundary: solid black vertical, explained in the caption below.
        ax.axvline(10, color=style.INK, lw=1.0)
        if ceil:
            ax.axhline(ceil, color="#c3c2b7", lw=1.0, ls=":")
            ax.annotate(f"library ceiling {ceil:.2f}", (55, ceil + 0.03),
                        fontsize=8, color="#898781")
        ax.set_title(f"{title}  (n=50)")
        ax.set_xlabel("evaluation")
        ax.set_xlim(1, 100)
        ax.set_ylim(9.5, 12.4)
    axes[0].set_ylabel("best-so-far efficiency  η (%)")
    axes[2].legend(loc="lower right", title="solid = median · dashed = best seed",
                   title_fontsize=8)
    fig.suptitle("Equal-start ablation: identical first-10 simulations, divergence = value "
                 "of the property screens", y=1.03, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.05,
             "black line = shared init ends / BO starts (both arms): eval 10\n"
             "both arms — init simulations: 10 (IDENTICAL first-10 of shared pool; curves coincide "
             "to eval 10 by construction)\n"
             "init screens — one-stage: 10 · two-stage: 150;  screens per proposal — one-stage: 1 · "
             "two-stage: ~3\n"
             "lab_cost: 0 · simulation cost: 50 · pot: 5,000",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "equal_init_trajectory",
                        figdir=REPO / "viz" / "figures" / "equal_init")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    style.apply_style()
    main()
