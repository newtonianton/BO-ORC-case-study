"""What shape is the intermediate layer, and does its shape matter?

The lambda sweep (2026-09-14) says supervision fixes the deep GP, but it reports only
scalar scores. This figure shows the LEARNED 2-D hidden layer itself, against the true
property space, as lambda turns supervision on:

  panel 1   the TRUE property space of the screened pool (log10 P_A, alpha), coloured by
            exact objective -- the Robeson band, the thing two-stage navigates in
  panels 2+ the learned hidden layer at increasing lambda, same points, same colouring

Two alignment curves make the eyeball judgement quantitative (same centered kernel
alignment used by viz/kernel_alignment.py, here between two kernels rather than a kernel
and a target):

  CKA(latent, property)    does the learned space REPRODUCE the property space?
  CKA(latent, performance) does it ORGANISE PERFORMANCE -- the thing we actually want?

The interesting hypothesis this tests: is there a lambda where the latent departs from the
properties yet predicts performance BETTER (i.e. the deep GP discovering a representation
the screens cannot buy)? If the two curves peak together at large lambda, there is not --
at these data scales the measured properties are the best available representation and
discovery is infeasible, which is the paper's claim.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import gpytorch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
import learning_curves as lc  # noqa: E402
from orc_bo.targeting import PropNormalizer  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LAMS_PANEL = [0.0, 1.0, 10.0]
LAMS_CURVE = [0.0, 0.1, 1.0, 10.0, 100.0]
N_TRAIN = 40
REPS_CURVE = 3


def cka(K: np.ndarray, L: np.ndarray) -> float:
    """Centered kernel alignment between two kernel matrices."""
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    Kc, Lc = H @ K @ H, H @ L @ H
    return float((Kc * Lc).sum() / (np.linalg.norm(Kc) * np.linalg.norm(Lc) + 1e-12))


def rbf(Z: np.ndarray) -> np.ndarray:
    """RBF kernel with the median-distance lengthscale (same neutral rule as
    kernel_alignment.py, so the number is comparable across differently-scaled spaces)."""
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    ls = np.median(D[np.triu_indices_from(D, k=1)]) + 1e-12
    return np.exp(-(D ** 2) / (2 * ls ** 2))


def fit_latent(X, P, Y, pool, tr, lam, seed=0):
    """Fit a _SemiDGP and return its hidden-layer output on the screened pool."""
    torch.manual_seed(seed)
    nm = PropNormalizer(("a", "b"))
    nm.fit_from_real_points(torch.tensor(P[pool], **lc.T))
    p_screen = nm.to_norm(torch.tensor(P[pool], **lc.T), clip=False)
    x_screen = torch.tensor(X[pool], **lc.T)
    ys, _, _ = lc._std(Y[tr])
    x_eval, y_eval = torch.tensor(X[tr], **lc.T), torch.tensor(ys, **lc.T)
    model = lc._SemiDGP(x_eval, True, h_dim=2, n_sup=2).to(torch.double)
    lc._fit_semi_dgp(model, x_eval, y_eval, x_screen, p_screen, lam, True, 400)
    with torch.no_grad(), gpytorch.settings.num_likelihood_samples(10):
        Z = model.hidden(x_screen).mean[0][:, :2].numpy()
    return Z, p_screen.numpy()


def main():
    style.apply_style()
    X, Xd, P, Y = (np.asarray(a) for a in lc.membrane_dataset())
    rng = np.random.default_rng(100)
    perm = rng.permutation(len(Y))
    pool = perm[lc.N_TEST:lc.N_TEST + lc.N_POOL]
    tr = pool[:N_TRAIN]
    obj = Y[pool]

    fig = plt.figure(figsize=(16.5, 4.6))
    gs = fig.add_gridspec(1, len(LAMS_PANEL) + 2,
                          width_ratios=[1] * (len(LAMS_PANEL) + 1) + [1.15],
                          wspace=0.42)

    # ---- panel 1: the true property space ------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    nm = PropNormalizer(("a", "b"))
    nm.fit_from_real_points(torch.tensor(P[pool], **lc.T))
    Pn = nm.to_norm(torch.tensor(P[pool], **lc.T), clip=False).numpy()
    sc = ax.scatter(Pn[:, 0], Pn[:, 1], c=obj, s=18, cmap=style.SEQ_CMAP, linewidths=0)
    ax.set_title("TRUE property space", fontsize=10, fontweight="bold")
    ax.set_xlabel("normalised log10 P"); ax.set_ylabel("normalised selectivity")

    # ---- panels 2..: the learned hidden layer at increasing lambda -------------------
    for k, lam in enumerate(LAMS_PANEL):
        ax = fig.add_subplot(gs[0, k + 1])
        Z, Pn_t = fit_latent(X, P, Y, pool, tr, lam)
        ax.scatter(Z[:, 0], Z[:, 1], c=obj, s=18, cmap=style.SEQ_CMAP, linewidths=0)
        a = cka(rbf(Z), rbf(Pn_t))
        b = cka(rbf(Z), np.outer(obj - obj.mean(), obj - obj.mean()))
        ax.set_title(f"hidden layer, $\\lambda$={lam:g}", fontsize=10, fontweight="bold")
        ax.set_xlabel("hidden dim 1"); ax.set_ylabel("hidden dim 2")
        ax.annotate(f"CKA vs property {a:.2f}\nCKA vs performance {b:.2f}",
                    (0.03, 0.97), xycoords="axes fraction", ha="left", va="top",
                    fontsize=8, color=style.INK,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c3c2b7", lw=0.6,
                              alpha=0.85))

    # ---- final panel: both alignments vs lambda --------------------------------------
    ax = fig.add_subplot(gs[0, -1])
    prop_a, perf_a = [], []
    for lam in LAMS_CURVE:
        pa, fa = [], []
        for s in range(REPS_CURVE):
            Z, Pn_t = fit_latent(X, P, Y, pool, tr, lam, seed=s)
            pa.append(cka(rbf(Z), rbf(Pn_t)))
            fa.append(cka(rbf(Z), np.outer(obj - obj.mean(), obj - obj.mean())))
        prop_a.append(np.median(pa)); perf_a.append(np.median(fa))
        print(f"lambda={lam:<6g} CKA(latent, property) {np.median(pa):.3f}   "
              f"CKA(latent, performance) {np.median(fa):.3f}", flush=True)
    xs = np.arange(len(LAMS_CURVE))
    ax.plot(xs, prop_a, "-o", lw=2, color=style.STAGE_COLOR["two-stage"],
            label="vs property space")
    ax.plot(xs, perf_a, "-s", lw=2, color="#c1440e", label="vs performance")
    # reference: how well the TRUE property space itself organises performance
    ref = cka(rbf(Pn), np.outer(obj - obj.mean(), obj - obj.mean()))
    ax.axhline(ref, color=style.INK, lw=1.0, ls=":")
    ax.annotate(f"property space itself: {ref:.2f}", (0.02, ref + 0.02),
                xycoords=("axes fraction", "data"), fontsize=8, color=style.INK)
    ax.set_xticks(xs); ax.set_xticklabels([f"{l:g}" for l in LAMS_CURVE])
    ax.set_xlabel("supervision strength $\\lambda$")
    ax.set_ylabel("centered kernel alignment")
    ax.set_title("alignment vs $\\lambda$", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8, loc="center right")

    cb = fig.colorbar(sc, ax=fig.axes[:len(LAMS_PANEL) + 1], shrink=0.8,
                      label="exact objective", pad=0.015, aspect=30)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle("The shape of the intermediate layer, as supervision by measured properties turns on",
                 y=1.09, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.09,
             f"Membrane, {lc.N_POOL} screened polymers, hidden layer fitted with N={N_TRAIN} "
             "expensive evaluations. Colour = exact objective (same scale in every panel).\n"
             "At $\\lambda$=0 the deep GP invents a latent unrelated to the properties and to "
             "performance; supervision recovers the Robeson band's structure.\n"
             "The dotted line is the alignment of the TRUE property space with performance -- a "
             "latent above it would be a representation better than the screens can buy.",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "latent_shape", figdir=REPO / "viz" / "figures" / "analysis")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
