"""Analysis of the hard-library campaign (bench/hard_library/cull{10,20}).

The question: does lowering good-fluid density (removing the top-10 / top-20 fluids that
formed the dense ~12 % band) open a two-stage lead that the full library's density masked?
`bench/campaign_v2` (full 61-fluid library, same shared-init cost model) is the baseline
where the arms are statistically TIED (paired diff -0.03 pp, p = 0.30).

Reuses the masking/best-so-far machinery from ablation_plots (same spurious-eta ceiling:
the butene+HeavyWater REFPROP artifact appears in cull20 seeds 018/041 too).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from ablation_plots import best_so_far_matrix, median_band  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TREES = {"cull10": REPO / "bench" / "hard_library" / "cull10",
         "cull20": REPO / "bench" / "hard_library" / "cull20"}
BASELINE = REPO / "bench" / "campaign_v2"          # full library, same protocol
CEILING = {"cull10": 12.01, "cull20": 11.96}        # enumerated from pooled prior campaigns
STAGES = ["one-stage", "two-stage"]
KEY = {"one-stage": "onestage", "two-stage": "twostage"}


def plot_trajectories():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    panels = [("full library (campaign_v2)", BASELINE, None),
              ("cull10 (51 fluids)", TREES["cull10"], CEILING["cull10"]),
              ("cull20 (41 fluids)", TREES["cull20"], CEILING["cull20"])]
    for ax, (title, tree, ceil) in zip(axes, panels):
        for stage in STAGES:
            med, lo, hi = median_band(best_so_far_matrix(tree, f"{KEY[stage]}_mixture"))
            x = np.arange(1, len(med) + 1)
            c = style.STAGE_COLOR[stage]
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, linewidth=0)
            ax.plot(x, med, color=c, lw=2.0, label=stage)
        # Init/BO boundaries: solid black verticals, no on-plot labels (see figure caption).
        for n_init in (10, 20):
            ax.axvline(n_init, color=style.INK, lw=1.0)
        if ceil:
            ax.axhline(ceil, color="#c3c2b7", lw=1.0, ls=":")
            ax.annotate(f"prior-data ceiling {ceil:.2f}", (2, ceil + 0.03),
                        fontsize=8, color="#898781")
        ax.set_title(f"{title}  (n=50)")
        ax.set_xlabel("evaluation")
        ax.set_xlim(1, 100)
        ax.set_ylim(9.5, 12.3)
    axes[0].set_ylabel("best-so-far efficiency  η (%)")
    axes[2].legend(loc="lower right")
    fig.suptitle("Lowering good-fluid density: mixture arms on culled libraries",
                 y=1.03, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.05,
             "black lines = init ends / BO starts:  two-stage: eval 10 · one-stage: eval 20\n"
             "one-stage — init simulations: 20 (random) · init screens: 20 · screens per proposal: 1\n"
             "two-stage — init simulations: 10 (maximin) · init screens: 150 · screens per proposal: ~3 "
             "(median loop screens: 124 cull10 / 100 cull20)\n"
             "lab_cost: 0 · simulation cost: 50 · pot: 5,000",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "hard_library_trajectory",
                        figdir=REPO / "viz" / "figures" / "hard_library")
    plt.close(fig)
    return out


def stats():
    print("=== paired two-stage - one-stage (mixture), by library ===")
    print(f"{'tree':<22}{'eval':>5} {'med diff':>9} {'two wins':>9} {'p':>8}")
    for name, tree in [("campaign_v2 (full)", BASELINE)] + list(TREES.items()):
        O = best_so_far_matrix(tree, "onestage_mixture")
        T = best_so_far_matrix(tree, "twostage_mixture")
        for k in [20, 40, 60, 80, 100]:
            d = T[:, k - 1] - O[:, k - 1]
            p = wilcoxon(T[:, k - 1], O[:, k - 1]).pvalue
            label = name if k == 20 else ""
            print(f"{label:<22}{k:>5} {np.median(d):>+9.3f} {int((d > 0).sum()):>8}/50 {p:>8.3f}")
    print("\n=== final medians and ceiling proximity ===")
    for name, tree in [("campaign_v2 (full)", BASELINE)] + list(TREES.items()):
        for stage in STAGES:
            f = best_so_far_matrix(tree, f"{KEY[stage]}_mixture")[:, -1]
            print(f"  {name:<20} {stage:<10} med {np.median(f):.3f}  IQR "
                  f"[{np.percentile(f, 25):.3f},{np.percentile(f, 75):.3f}]  max {f.max():.3f}")


if __name__ == "__main__":
    style.apply_style()
    stats()
    print("wrote", plot_trajectories())
