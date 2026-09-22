"""Best-so-far efficiency against spent resource, for the joint-architecture campaign.

One panel per mode (pure / mixture); colour is the stage, per the suite's convention. The
band is a bootstrap 95% CI of the median across seeds.

Two choices worth knowing about, both forced by how the campaign ended:

* **Fixed seed set.** 18 two-stage seeds were killed by the HPC walltime before reaching 400
  evaluations. Plotting every seed would shrink the pool as x grows, so the right-hand edge
  would be a median over whichever seeds happened to finish -- the survivorship trap CLAUDE.md
  section 6 documents, which has produced a spurious result in this project before. Each panel
  therefore uses only seeds whose BOTH arms completed all 400 evaluations, so the curve is over
  one unchanging set of seeds from left to right.

* **Three degenerate seeds dropped**, as code defects rather than draws: onestage_mixture
  seed_005 (24 evaluations, the unrealizable-pair bug) and twostage_mixture seed_020 / seed_021,
  which found no feasible evaluation in 400 tries because the zero-variance guard covers only
  one-stage.

Run from the repo root::

    ./venv/Scripts/python.exe viz/joint_campaign_plots.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "bench" / "joint_campaign"
FIGDIR = Path(__file__).resolve().parent / "figures" / "joint_campaign"

EXCLUDE = {
    ("onestage_mixture", "seed_005"),   # 24 evals: unrealizable-pair bug
    ("twostage_mixture", "seed_020"),   # no feasible evaluation in 400
    ("twostage_mixture", "seed_021"),
}
N_BOOT = 2000
RNG = np.random.default_rng(0)


def load_arm(arm: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """seed -> (cumulative cost, best-so-far eta), reading cost from the file, not assuming it."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for d in sorted(ROOT.joinpath(arm).glob("seed_*")):
        if (arm, d.name) in EXCLUDE:
            continue
        cost, eta = [], []
        with open(d / "scbo_results.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                cost.append(float(r["cost"]))
                eta.append(float(r["eta"]))
        out[d.name] = (np.array(cost), np.maximum.accumulate(np.array(eta)))
    return out


def median_ci(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median across seeds with a bootstrap 95% CI of that median, per x position."""
    med = np.median(curves, axis=0)
    idx = RNG.integers(0, curves.shape[0], size=(N_BOOT, curves.shape[0]))
    boot = np.median(curves[idx], axis=1)
    return med, np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)


def main() -> None:
    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    lows: list[float] = []

    for ax, mode in zip(axes, ("pure", "mixture")):
        one, two = load_arm(f"onestage_{mode}"), load_arm(f"twostage_{mode}")
        # One unchanging seed set across the whole x-range: both arms complete.
        seeds = sorted(s for s in set(one) & set(two)
                       if len(one[s][0]) >= 400 and len(two[s][0]) >= 400)
        grid = one[seeds[0]][0][:400]

        ends = []
        for arm_data, label in ((one, "one-stage"), (two, "two-stage")):
            curves = np.vstack([arm_data[s][1][:400] for s in seeds]) * 100.0
            med, lo, hi = median_ci(curves)
            colour = style.STAGE_COLOR[label]
            ax.fill_between(grid, lo, hi, color=colour, alpha=0.20, linewidth=0)
            ax.plot(grid, med, color=colour, linewidth=2.0, label=label, zorder=3)
            ends.append((med[-1], label, colour))
            lows.append(med[9])            # y-range from eval 10 on, not the penalty start

        # Direct end-labels: the aqua fails 3:1 contrast on white, so the palette validator
        # requires visible labels as relief. Nudge apart when the two curves finish close
        # together, which they do on mixture.
        ends.sort()
        gap = ends[1][0] - ends[0][0]
        offsets = (-9, 9) if gap < 0.35 else (0, 0)
        for (y, label, colour), dy in zip(ends, offsets):
            ax.annotate(f"{label}  {y:.2f}%", xy=(grid[-1], y),
                        xytext=(7, dy), textcoords="offset points", va="center",
                        fontsize=9, color=colour, fontweight="medium")

        ax.set_title(f"{mode}  (n={len(seeds)} seeds, both arms complete)", loc="left")
        ax.set_xlabel("total resource spent (lab-units)")
        # Room on the right for the end-labels, but no negative cost.
        ax.set_xlim(0, grid[-1] * 1.30)
        ax.grid(True, linewidth=0.6, alpha=0.7)

    # The first evaluation of every seed is the infeasible penalty (-5%), which would give
    # over half the plot area to empty space below the data. Clip to where the curves live;
    # the note says what is off-scale so nothing is hidden.
    axes[0].set_ylim(min(lows) - 0.4, 11.0)
    axes[0].set_ylabel("best-so-far cycle efficiency  $\\eta$  [%]")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].text(0.30, 0.04, "y-axis clipped: every seed starts at the $-5\\%$\n"
                             "infeasible penalty, off-scale below",
                 transform=axes[0].transAxes, fontsize=8, color=style.MUTED, va="bottom")
    fig.suptitle("Joint architecture: best-so-far efficiency vs resource spent\n"
                 "band = bootstrap 95% CI of the median across seeds",
                 x=0.005, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = style.savefig(fig, "best_eta_vs_cost", figdir=FIGDIR)
    print(f"wrote {out}")

    # The numbers behind the figure, so the plot never has to be read off by eye.
    for mode in ("pure", "mixture"):
        one, two = load_arm(f"onestage_{mode}"), load_arm(f"twostage_{mode}")
        seeds = sorted(s for s in set(one) & set(two)
                       if len(one[s][0]) >= 400 and len(two[s][0]) >= 400)
        print(f"\n{mode}: n={len(seeds)}")
        for k in (50, 100, 200, 400):
            a = np.median([one[s][1][k - 1] for s in seeds]) * 100
            b = np.median([two[s][1][k - 1] for s in seeds]) * 100
            print(f"   eval {k:3d} (cost {50*k:6d}):  one-stage {a:6.3f}%   "
                  f"two-stage {b:6.3f}%   diff {b - a:+.3f} pp")


if __name__ == "__main__":
    main()
