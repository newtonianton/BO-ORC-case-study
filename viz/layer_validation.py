"""Item 4 — layer-wise validation: audit GPR1 and GPR2 against exact membrane truth.

Completes the audit set begun by viz/gpc1_robeson.py (GPC1 vs the true Robeson boundary):

  GPR1 (realization): trained exactly as a run's Stage 1 trains it (the seed's 150-polymer
  screened pool), then asked to predict the permeability and selectivity of blends it has
  never seen. Truth = the analytic property map. Reported: accuracy (predicted vs true
  scatter per property) and honesty (fraction of truths inside the model's own 1- and
  2-standard-deviation bands; a calibrated model shows ~68% / ~95%).

  GPR2 (performance): trained on a completed campaign seed's actual valid evaluations
  (bench/membrane_v1 twostage_mixture), then asked to predict the objective of unseen
  feasible blends from their properties alone. Truth = the closed-form inner optimum.
  Note GPR2's error floor is NOT zero: the property twins analysis (item 1) shows the
  2-property summary itself carries ~1.4% median irreducible noise.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from _variant import DATA_DIR  # noqa: E402
from membrane_truth import blend_sample  # noqa: E402

from orc_bo.config import AppConfig  # noqa: E402
from orc_bo.pipelines.common import initial_design  # noqa: E402
from orc_bo.systems import build_system  # noqa: E402
from orc_bo.targeting import PropNormalizer, fit_property_gp, fit_target_gp  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SEED = 0
T = dict(dtype=torch.double)


def coverage(true, mean, sd):
    z = np.abs(true - mean) / sd
    return (z <= 1).mean(), (z <= 2).mean()


def audit_gpr1(ax_pa, ax_al):
    """Stage-1 GPR1 vs the analytic property map, on unseen blends."""
    cfg = replace(AppConfig(), system="membrane")
    cfg = replace(cfg, twostage=replace(cfg.twostage, n_screen_init=150))
    system = build_system(cfg)
    items = system.load_library(DATA_DIR / "polymer_library.csv")
    feat = system.feature_matrix(items, cfg)
    pool = initial_design("mixture", items, feat, cfg, SEED, None, set(), realize=system.realize)
    x_train = torch.stack([c.x_feat for c in pool])
    p_real = torch.tensor([[c.tc, c.pc] for c in pool], **T)
    nm = PropNormalizer(system.prop_names)
    nm.fit_from_real_points(p_real)
    gpr1 = fit_property_gp(x_train, nm.to_norm(p_real, clip=False))

    rng = np.random.default_rng(7)
    test, truth = [], []
    seen = {(c.j1, c.j2, round(c.x1, 3)) for c in pool}
    while len(test) < 400:
        i, j = rng.choice(len(items), 2, replace=False)
        x1 = float(rng.uniform(0.05, 0.95))
        if (int(i), int(j), round(x1, 3)) in seen:
            continue
        cand = system.realize("mixture", int(i), int(j), x1, items, feat, cfg)
        test.append(cand.x_feat)
        truth.append([cand.tc, cand.pc])
    with torch.no_grad():
        post = gpr1.posterior(torch.stack(test))
        mean_n = post.mean.numpy()
        sd_n = post.variance.sqrt().numpy()
    lo = np.array([float(nm.bounds["lower"][i]) for i in (0, 1)])
    hi = np.array([float(nm.bounds["upper"][i]) for i in (0, 1)])
    mean = lo + mean_n * (hi - lo)
    sd = sd_n * (hi - lo)
    truth = np.array(truth)

    stats = []
    for k, (ax, label) in enumerate([(ax_pa, "log10 permeability [Barrer]"),
                                     (ax_al, "selectivity")]):
        c1, c2 = coverage(truth[:, k], mean[:, k], sd[:, k])
        r = np.corrcoef(truth[:, k], mean[:, k])[0, 1]
        ax.errorbar(truth[:, k], mean[:, k], yerr=sd[:, k], fmt="o", ms=2.5,
                    color=style.STAGE_COLOR["two-stage"], ecolor="#bfe6d6",
                    elinewidth=0.7, alpha=0.75)
        lim = [truth[:, k].min(), truth[:, k].max()]
        ax.plot(lim, lim, color=style.INK, lw=1.0)
        ax.set_xlabel(f"true {label}")
        ax.set_ylabel(f"GPR1 predicted {label}")
        ax.set_title(f"GPR1: r={r:.3f} · in 1σ {100*c1:.0f}% · in 2σ {100*c2:.0f}%",
                     fontsize=10)
        stats.append((r, c1, c2))
    return stats


def audit_gpr2(ax):
    """GPR2 trained on a real campaign seed's valid outcomes vs exact optima of unseen blends."""
    run = pd.read_csv(REPO / f"bench/membrane_v1/twostage_mixture/seed_{SEED:03d}/scbo_results.csv")
    run = run[pd.to_numeric(run["eta"], errors="coerce") > -299]
    props = run[["log10_PA_barrer", "alpha"]].to_numpy(float)
    y = run["eta"].to_numpy(float)
    nm = PropNormalizer(("log10PA", "alpha"))
    nm.fit_from_real_points(torch.tensor(props, **T))
    gpr2 = fit_target_gp(nm.to_norm(torch.tensor(props, **T), clip=True),
                         torch.tensor(y, **T).reshape(-1, 1))

    _, tprops, tobjs = blend_sample(1200, seed=11, include_pures=False)
    feas = np.array([o is not None for o in tobjs])
    tprops, tobjs = tprops[feas], tobjs[feas].astype(float)
    with torch.no_grad():
        post = gpr2.posterior(nm.to_norm(torch.tensor(tprops, **T), clip=True))
        mean = post.mean.numpy().ravel()
        sd = post.variance.sqrt().numpy().ravel()
    c1, c2 = coverage(tobjs, mean, sd)
    r = np.corrcoef(tobjs, mean)[0, 1]
    ax.errorbar(tobjs, mean, yerr=sd, fmt="o", ms=2.5, color="#c1440e",
                ecolor="#f2c4ad", elinewidth=0.7, alpha=0.7)
    lim = [tobjs.min(), tobjs.max()]
    ax.plot(lim, lim, color=style.INK, lw=1.0)
    ax.set_xlabel("true optimum objective (closed form)")
    ax.set_ylabel("GPR2 predicted objective")
    ax.set_title(f"GPR2 (trained on seed {SEED}'s {len(y)} valid evals): "
                 f"r={r:.3f} · in 1σ {100*c1:.0f}% · in 2σ {100*c2:.0f}%", fontsize=10)
    return r, c1, c2


def main():
    style.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    s1 = audit_gpr1(axes[0], axes[1])
    s2 = audit_gpr2(axes[2])
    fig.suptitle("Layer-wise audit against exact truth: GPR1 (realization) and GPR2 (performance)",
                 y=1.03, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.05,
             "GPR1: trained on the seed's own 150 screened polymers, predicting 400 UNSEEN "
             "blends; truth = the analytic property map.\n"
             "GPR2: trained on one campaign seed's valid evaluations, predicting unseen "
             "feasible blends from properties alone; truth = closed-form optima.\n"
             "r = correlation with truth; 'in 1σ/2σ' = fraction of truths inside the model's "
             "own uncertainty bands (calibrated ≈ 68% / 95%). GPR2's floor includes the "
             "~1.4% irreducible property-twin noise (item 1).",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "layer_validation", figdir=REPO / "viz" / "figures" / "analysis")
    print(f"GPR1 log10PA: r={s1[0][0]:.3f} 1σ={100*s1[0][1]:.0f}% 2σ={100*s1[0][2]:.0f}%")
    print(f"GPR1 alpha:   r={s1[1][0]:.3f} 1σ={100*s1[1][1]:.0f}% 2σ={100*s1[1][2]:.0f}%")
    print(f"GPR2:         r={s2[0]:.3f} 1σ={100*s2[1]:.0f}% 2σ={100*s2[2]:.0f}%")
    print("wrote", out)


if __name__ == "__main__":
    main()
