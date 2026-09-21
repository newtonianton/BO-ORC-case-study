"""Does GPC1 actually learn the Robeson boundary? Truth vs learned classifier.

Left panel: the TRUE reachable region of membrane property space -- every point within
radius_norm of some realizable candidate (160 library polymers + all binary blends,
enumerable because the property map is analytic). Its upper-right frontier IS the library's
Robeson bound: high permeability and high selectivity together are unrealizable.

Right panel: the probability field of a faithfully reconstructed Stage-1 GPC1 -- trained
exactly as a campaign run trains it (the seed's own 150-polymer screened pool as positives,
its 20 LHS property targets labelled reached/missed at radius 0.02, same train_gpc
hyperparameters) -- with its P_reach = 0.5 contour against the true region's outline.

This is the classifier AT THE START of the exploitation loop (the hardest, most
positive-skewed moment: ~150 positives vs ~19 negatives); each inverse-design proposal adds
another label during the run, sharpening it further.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from dataclasses import replace
from scipy.spatial import cKDTree
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from _variant import DATA_DIR  # noqa: E402

from orc_bo.config import AppConfig  # noqa: E402
from orc_bo.pipelines.common import initial_design  # noqa: E402
from orc_bo.systems import build_system  # noqa: E402
from orc_bo.targeting import (  # noqa: E402
    PropNormalizer, gpc_predict_proba, success_mask, train_gpc,
)

REPO = Path(__file__).resolve().parent.parent
SEED = 0
RADIUS = 0.02          # the membrane campaign's radius_norm
N_GRID = 220

# ---- config exactly as the campaign ran (membrane.pbs) --------------------------------
cfg = replace(AppConfig(), system="membrane")
cfg = replace(cfg, twostage=replace(cfg.twostage, n_screen_init=150, radius_norm=RADIUS))
system = build_system(cfg)
items = system.load_library(DATA_DIR / "polymer_library.csv")
feat = system.feature_matrix(items, cfg)

# ---- the seed's own Stage-1: screened pool -> normalizer ------------------------------
pool = initial_design("mixture", items, feat, cfg, SEED, None, set(), realize=system.realize)
p_real = torch.tensor([[c.tc, c.pc] for c in pool], dtype=torch.double)
normalizer = PropNormalizer(system.prop_names)
normalizer.fit_from_real_points(p_real)
p_norm = normalizer.to_norm(p_real, clip=False)

# ---- the seed's own 20 LHS targets, labelled reached/missed ---------------------------
(t_lo, t_hi), (p_lo, p_hi) = system.target_band(normalizer, cfg)
u = torch.tensor(qmc.LatinHypercube(d=2, seed=SEED).random(20), dtype=torch.double)
targets_real = torch.stack([t_lo + u[:, 0] * (t_hi - t_lo),
                            p_lo + u[:, 1] * (p_hi - p_lo)], dim=1)
targets_norm = normalizer.to_norm(targets_real, clip=False)
flags, _, _ = success_mask(p_norm, targets_norm, RADIUS)
labels = torch.tensor([[1.0 if f else 0.0] for f in flags], dtype=torch.double)

# ---- GPC1, trained exactly as _reachability_training_set + train_gpc do ---------------
x_gpc = torch.cat([targets_norm, p_norm])
y_gpc = torch.cat([labels, torch.ones(p_norm.shape[0], 1, dtype=torch.double)])
ts = cfg.twostage
gpc_model, gpc_lik = train_gpc(x_gpc, y_gpc, steps=ts.gpc_steps, lr=ts.gpc_lr)

# ---- ground truth: every realizable candidate (pures + all blends) --------------------
F = np.array([system.realize("pure", j, None, 1.0, items, feat, cfg).tc for j in range(len(items))])
A = np.array([system.realize("pure", j, None, 1.0, items, feat, cfg).pc for j in range(len(items))])
# blends: descriptor-space convex combos -> property map (via the system's realize)
desc = np.array([[float(x) for x in c.wf.split("|")] for c in
                 (system.realize("pure", j, None, 1.0, items, feat, cfg) for j in range(len(items)))])
xs = np.linspace(0.05, 0.95, 19)
ff = [desc[:, 0]]; dd = [desc[:, 1]]
for i, j in itertools.combinations(range(len(items)), 2):
    ff.append(xs * desc[i, 0] + (1 - xs) * desc[j, 0])
    dd.append(xs * desc[i, 1] + (1 - xs) * desc[j, 1])
ff = np.concatenate(ff); dd = np.concatenate(dd)
mem = cfg.membrane
PA = mem.perm_scale * np.exp((ff - mem.perm_ffv_ref) / mem.perm_ffv_tau) * (1 + mem.perm_d_coef * dd)
AL = mem.sel_scale * np.exp(-(ff - mem.perm_ffv_ref) / mem.sel_ffv_tau) \
    * np.exp(-((dd - mem.sel_d_center) ** 2) / mem.sel_d_width)
realizable = torch.tensor(np.stack([np.log10(PA), AL], 1), dtype=torch.double)
realizable_norm = normalizer.to_norm(realizable, clip=False).numpy()

# ---- evaluate truth mask and GPC1 field on one grid ------------------------------------
g1 = np.linspace(0, 1, N_GRID)
gx, gy = np.meshgrid(g1, g1, indexing="ij")
grid_norm = np.stack([gx.ravel(), gy.ravel()], 1)
truth = (cKDTree(realizable_norm).query(grid_norm, k=1)[0] <= RADIUS).reshape(N_GRID, N_GRID)
with torch.no_grad():
    proba = gpc_predict_proba(gpc_model, gpc_lik,
                              torch.tensor(grid_norm, dtype=torch.double)).numpy()
proba = proba.reshape(N_GRID, N_GRID)

pred = proba > 0.5
agree = (pred == truth).mean()
tpr = pred[truth].mean()          # of truly reachable cells, fraction called reachable
tnr = (~pred[~truth]).mean()      # of truly unreachable cells, fraction called unreachable

# ---- real-unit axes for plotting -------------------------------------------------------
lo = np.array([float(normalizer.bounds["lower"][i]) for i in (0, 1)])
hi = np.array([float(normalizer.bounds["upper"][i]) for i in (0, 1)])
ext = [lo[0], hi[0], lo[1], hi[1]]   # x = log10 P_A, y = alpha

style.apply_style()
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True, sharey=True)

ax = axes[0]
ax.imshow(truth.T, origin="lower", extent=ext, aspect="auto",
          cmap=plt.matplotlib.colors.ListedColormap(["#ffffff", "#cde2fb"]))
sub = realizable_norm[np.random.default_rng(0).choice(len(realizable_norm), 4000, replace=False)]
ax.scatter(lo[0] + sub[:, 0] * (hi[0] - lo[0]), lo[1] + sub[:, 1] * (hi[1] - lo[1]),
           s=1.5, c="#6da7ec", alpha=0.25, linewidths=0)
ax.contour(g1 * (hi[0] - lo[0]) + lo[0], g1 * (hi[1] - lo[1]) + lo[1], truth.T,
           levels=[0.5], colors=[style.INK], linewidths=1.4)
ax.set_title("ground truth: reachable region (library Robeson bound)")
ax.set_xlabel("log10 permeability [Barrer]")
ax.set_ylabel("selectivity")

ax = axes[1]
im = ax.imshow(proba.T, origin="lower", extent=ext, aspect="auto",
               cmap=style.SEQ_CMAP, vmin=0, vmax=1)
ax.contour(g1 * (hi[0] - lo[0]) + lo[0], g1 * (hi[1] - lo[1]) + lo[1], truth.T,
           levels=[0.5], colors=[style.INK], linewidths=1.4)
ax.contour(g1 * (hi[0] - lo[0]) + lo[0], g1 * (hi[1] - lo[1]) + lo[1], proba.T,
           levels=[0.5], colors=["#c1440e"], linewidths=1.6, linestyles="--")
pos = p_real.numpy(); miss = targets_real.numpy()[~np.array(flags)]
ax.scatter(pos[:, 0], pos[:, 1], s=10, c="#1baf7a", edgecolors="white",
           linewidths=0.3, label="screened (positive)")
ax.scatter(miss[:, 0], miss[:, 1], s=26, marker="x", c="#c1440e",
           label="missed target (negative)")
ax.set_title(f"GPC1 P_reach at Stage 1 (seed {SEED})")
ax.set_xlabel("log10 permeability [Barrer]")
ax.legend(loc="upper right", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.85, label="learned P_reach")

fig.suptitle("The learned reachability classifier vs the true Robeson boundary",
             y=1.02, fontsize=12, fontweight="bold")
fig.text(0.5, -0.04,
         f"black solid = true reachable-region boundary (radius {RADIUS} around any polymer/blend) · "
         "orange dashed = GPC1's P_reach = 0.5 contour\n"
         f"grid agreement: {100*agree:.0f}% · truly-reachable called reachable: {100*tpr:.0f}% · "
         f"truly-unreachable called unreachable: {100*tnr:.0f}%\n"
         "training data: 150 screened polymers (positives, green) + 20 LHS targets "
         f"({int(sum(flags))} reached / {int(20-sum(flags))} missed, orange x) — "
         "the loop adds one label per proposal after this snapshot",
         ha="center", va="top", fontsize=8.5, color=style.INK)
out = style.savefig(fig, "gpc1_vs_robeson", figdir=REPO / "viz" / "figures" / "membrane_v1")
print(f"agreement {agree:.3f}  TPR {tpr:.3f}  TNR {tnr:.3f}")
print("wrote", out)
