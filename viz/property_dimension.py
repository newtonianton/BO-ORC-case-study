"""Does screening the THIRD membrane property (strength) pay?

Background (2026-09-14): a single-split probe suggested our 2-property screen
(log10 P_A, alpha) is badly lossy -- adding sigma took a plain GP's held-out RMSE from
148 to 23, and the hidden descriptors (FFV, d) reached 1.7. sigma is in the objective (it
gates the burst constraint Delta_p * A_m / sigma <= 100) but we deliberately left it
unscreened so GPC2 had a non-trivial validity boundary to learn. This script measures the
cost of that choice properly: same harness as viz/learning_curves.py (same draws, same
held-out chemicals, N grid, medians + IQR), 2-property vs 3-property screening, for both

  'candidate screened' : GPR2 on the candidate's MEASURED properties (the pipeline's real
                         decision situation, one screen per candidate)
  'recipe only'        : GPR1 (chemical -> properties) stacked with GPR2, end-to-end --
                         predicting an unseen chemical from its identity alone

⚠ Cost caveat: a 'screen' in our cost model is one chemical's property determination, and
the black box returns all three properties from one call, so 3-property screening is NOT
obviously 3x the price -- but it is not obviously free either (a permeation cell gives
P and alpha; strength needs a separate mechanical test). Treat the 3-property curves as
"what better screening could buy", to be priced separately.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
import learning_curves as lc  # noqa: E402
from membrane_truth import exact_optimum, load_descriptors  # noqa: E402

from orc_bo.config import MembraneConfig  # noqa: E402
from orc_bo.systems.membrane import black_box_properties  # noqa: E402
from orc_bo.targeting import PropNormalizer, fit_property_gp, fit_target_gp  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
N_GRID = lc.N_GRID
REPEATS = 8
VARIANTS = {"2 properties (current): log P, alpha": 2,
            "3 properties: + strength": 3}
COLOR = {"2 properties (current): log P, alpha": style.STAGE_COLOR["two-stage"],
         "3 properties: + strength": "#7a4fb5"}


def membrane_dataset3(n: int = 1600, seed: int = 3):
    """As learning_curves.membrane_dataset, but P carries all THREE properties."""
    mem = MembraneConfig()
    lib = np.array(list(load_descriptors().values()))
    rng = np.random.default_rng(seed)
    X, P, Y = [], [], []
    while len(Y) < n:
        i, j = rng.choice(len(lib), 2, replace=False)
        w = rng.uniform(0.05, 0.95)
        ffv, d = w * lib[i] + (1 - w) * lib[j]
        obj = exact_optimum(ffv, d, mem)
        if obj is None:
            continue
        pa, al, sig = black_box_properties(ffv, d, mem)
        v = np.zeros(len(lib)); v[i], v[j] = w, 1 - w
        X.append(v); P.append((math.log10(pa), al, sig)); Y.append(obj)
    return map(np.array, (X, P, Y))


def _norm(Pp, k):
    nm = PropNormalizer(tuple("abc"[:k]))
    nm.fit_from_real_points(torch.tensor(Pp[:, :k], **lc.T))
    return nm


def eval_screened(Xtr, Ptr, ytr, Xte, Pte, yte, pool, k):
    """GPR2 on the candidate's measured k properties."""
    nm = _norm(pool[1], k)
    ys, mu, sd = lc._std(ytr)
    gpr2 = fit_target_gp(nm.to_norm(torch.tensor(Ptr[:, :k], **lc.T), clip=False),
                         torch.tensor(ys, **lc.T).reshape(-1, 1))
    with torch.no_grad():
        p2 = gpr2.posterior(nm.to_norm(torch.tensor(Pte[:, :k], **lc.T), clip=False),
                            observation_noise=True)
        m = p2.mean.numpy().ravel() * sd + mu
        v = p2.variance.numpy().ravel() * sd ** 2
    ll = -0.5 * np.log(2 * np.pi * v) - (yte - m) ** 2 / (2 * v)
    return float(np.sqrt(np.mean((yte - m) ** 2))), float(ll.mean())


def fit_gpr1(pool, k):
    """GPR1 depends only on the SCREEN POOL, not on N -- fit once per (draw, k) and reuse
    across the whole N grid (refitting it per N was a 5x waste and made the sweep look
    like it had hung)."""
    Xp, Pp = pool
    nm = _norm(Pp, k)
    return fit_property_gp(torch.tensor(Xp, **lc.T),
                           nm.to_norm(torch.tensor(Pp[:, :k], **lc.T), clip=False)), nm


def eval_recipe(Xtr, Ptr, ytr, Xte, Pte, yte, pool, k, gpr1_nm=None):
    """GPR1 (chemical -> k properties) stacked with GPR2, end-to-end sampling."""
    gpr1, nm = gpr1_nm if gpr1_nm is not None else fit_gpr1(pool, k)
    ys, mu, sd = lc._std(ytr)
    gpr2 = fit_target_gp(nm.to_norm(torch.tensor(Ptr[:, :k], **lc.T), clip=False),
                         torch.tensor(ys, **lc.T).reshape(-1, 1))
    with torch.no_grad():
        p1 = gpr1.posterior(torch.tensor(Xte, **lc.T))
        m1, s1 = p1.mean, p1.variance.sqrt()
        g = torch.Generator().manual_seed(0)
        samp = m1.unsqueeze(0) + torch.randn(lc.S_SAMPLES, *m1.shape, generator=g, **lc.T) \
            * s1.unsqueeze(0)
        p2 = gpr2.posterior(samp, observation_noise=True)
        m2 = p2.mean.squeeze(-1).numpy() * sd + mu
        v2 = p2.variance.squeeze(-1).numpy() * sd ** 2
    m = m2.mean(0)
    lls = -0.5 * np.log(2 * np.pi * v2) - (yte[None, :] - m2) ** 2 / (2 * v2)
    ll = np.log(np.exp(lls - lls.max(0)).mean(0) + 1e-300) + lls.max(0)
    return float(np.sqrt(np.mean((yte - m) ** 2))), float(ll.mean())


def main():
    style.apply_style()
    X, P, Y = (np.asarray(a) for a in membrane_dataset3())
    res = {mode: {v: {"rmse": np.zeros((len(N_GRID), REPEATS)),
                      "mll": np.zeros((len(N_GRID), REPEATS))} for v in VARIANTS}
           for mode in ("candidate screened", "recipe only")}
    base = {"rmse": np.zeros((len(N_GRID), REPEATS)), "mll": np.zeros((len(N_GRID), REPEATS))}
    for rep in range(REPEATS):
        rng = np.random.default_rng(100 + rep)
        perm = rng.permutation(len(Y))
        test = perm[:lc.N_TEST]
        pool_i = perm[lc.N_TEST:lc.N_TEST + lc.N_POOL]
        pool = (X[pool_i], P[pool_i])
        gpr1_by_k = {k: fit_gpr1(pool, k) for k in set(VARIANTS.values())}
        for i, n in enumerate(N_GRID):
            tr = pool_i[:n]
            args = (X[tr], P[tr], Y[tr], X[test], P[test], Y[test], pool)
            base["rmse"][i, rep], base["mll"][i, rep] = lc.eval_mean(
                X[tr], P[tr], Y[tr], X[test], P[test], Y[test])
            for vname, k in VARIANTS.items():
                r, m = eval_screened(*args, k)
                res["candidate screened"][vname]["rmse"][i, rep] = r
                res["candidate screened"][vname]["mll"][i, rep] = m
                r, m = eval_recipe(*args, k, gpr1_nm=gpr1_by_k[k])
                res["recipe only"][vname]["rmse"][i, rep] = r
                res["recipe only"][vname]["mll"][i, rep] = m
            print(f"    rep {rep + 1} N={n} done", flush=True)
        print(f"  rep {rep + 1}/{REPEATS} done", flush=True)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))
    for col, mode in enumerate(("candidate screened", "recipe only")):
        for row, metric, label in ((0, "rmse", "test RMSE (objective units)"),
                                   (1, "mll", "mean log predictive density")):
            ax = axes[row, col]
            for vname in VARIANTS:
                v = res[mode][vname][metric]
                ax.plot(N_GRID, np.median(v, axis=1), "-o", ms=4, lw=1.9,
                        color=COLOR[vname], label=vname)
                ax.fill_between(N_GRID, np.percentile(v, 25, axis=1),
                                np.percentile(v, 75, axis=1),
                                color=COLOR[vname], alpha=0.15, lw=0)
            ax.plot(N_GRID, np.median(base[metric], axis=1), ":", lw=1.6,
                    color="#9a9890", label="predict the mean")
            ax.set_xscale("log"); ax.set_xticks(N_GRID)
            ax.set_xticklabels([str(n) for n in N_GRID])
            ax.set_xticks([], minor=True)
            ax.set_xlabel("training evaluations N"); ax.set_ylabel(label)
            if row == 0:
                ax.set_yscale("log")
                ax.set_title(mode, fontweight="bold")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Does screening the third membrane property (strength) pay?",
                 y=1.0, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.03,
             "Membrane; same draws, held-out chemicals and N grid as the learning curves; "
             f"medians + IQR over {REPEATS} draws.\n"
             "'candidate screened' = predict after measuring the candidate's properties "
             "(the pipeline's decision situation); 'recipe only' = predict from identity alone.\n"
             "Strength enters the objective through the burst constraint but is NOT screened "
             "in the current pipeline -- a deliberate choice so GPC2 has a boundary to learn.",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "property_dimension", figdir=REPO / "viz" / "figures" / "analysis")
    plt.close(fig)

    print(f"\n{'':<38}" + "".join(f"{n:>9}" for n in N_GRID))
    for mode in res:
        print(f"-- {mode}")
        print(f"  {'predict the mean':<36}" +
              "".join(f"{x:9.1f}" for x in np.median(base['rmse'], axis=1)))
        for vname in VARIANTS:
            r = np.median(res[mode][vname]["rmse"], axis=1)
            m = np.median(res[mode][vname]["mll"], axis=1)
            print(f"  {vname:<36}" + "".join(f"{x:9.1f}" for x in r)
                  + "   MLL " + " ".join(f"{x:6.2f}" for x in m))
    print("wrote", out)


if __name__ == "__main__":
    main()
