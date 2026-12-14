"""Item 3 — kernel alignment: whose notion of "similar chemicals" matches reality?

A GP kernel is a ruler: it decides how much one candidate's result informs another. The two
rulers under comparison are the ones the two pipelines actually use:

  one-hot ruler   distance between candidates' one-hot/composition vectors (one-stage's GP
                  input space; every distinct pure pair sits at sqrt(2))
  property ruler  distance between candidates' normalized 2-property vectors (the space
                  every two-stage model lives in)

Two measurements, per system:
  (a) binned curves: ruler distance vs |true objective difference| — "when the ruler says
      similar, ARE the scores similar?"
  (b) centered kernel alignment (CKA) between an RBF kernel on each ruler (median-distance
      lengthscale) and the true objective structure y·yᵀ — one number per ruler.

Membrane truth is exact (closed-form optima); ORC truth is the best-known eta per distinct
evaluated combo (pooled campaign_v2).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from _variant import DATA_DIR  # noqa: E402
from membrane_truth import blend_sample, load_descriptors  # noqa: E402
from orc_bo.pipelines.common import load_fluids  # noqa: E402
from orc_bo.targeting import PropNormalizer  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(0)
N_SUB = 1500          # candidates per system (kernel matrices are N_SUB x N_SUB)


def onehot_dist(j1a, j2a, x1a, j1b, j2b, x1b):
    """Euclidean distance between two blend vectors x1*e_j1+(1-x1)*e_j2 without building them."""
    v = {}
    for j, w in ((j1a, x1a), (j2a, 1 - x1a)):
        if j is not None and w > 0: v[j] = v.get(j, 0.0) + w
    for j, w in ((j1b, x1b), (j2b, 1 - x1b)):
        if j is not None and w > 0: v[j] = v.get(j, 0.0) - w
    return float(np.sqrt(sum(w * w for w in v.values())))


def cka(K: np.ndarray, y: np.ndarray) -> float:
    """Centered kernel alignment between kernel K and the target structure y yT."""
    n = len(y)
    H = np.eye(n) - np.ones((n, n)) / n
    Kc = H @ K @ H
    yc = y - y.mean()
    L = np.outer(yc, yc)
    return float((Kc * L).sum() / (np.linalg.norm(Kc) * np.linalg.norm(L)))


def rbf(D: np.ndarray) -> np.ndarray:
    ls = np.median(D[np.triu_indices_from(D, k=1)])
    return np.exp(-(D ** 2) / (2 * ls ** 2))


def analyse(name, D_onehot, D_prop, y):
    iu = np.triu_indices_from(D_onehot, k=1)
    dy = np.abs(y[:, None] - y[None, :])[iu]
    out = {}
    for ruler, D in [("one-hot", D_onehot), ("property", D_prop)]:
        out[ruler] = {"cka": cka(rbf(D), y), "d": D[iu], "dy": dy}
    print(f"{name}: CKA one-hot {out['one-hot']['cka']:.3f}  "
          f"property {out['property']['cka']:.3f}  "
          f"(ratio {out['property']['cka']/max(out['one-hot']['cka'],1e-9):.1f}x)")
    return out


def pairwise_prop(props):
    nm = PropNormalizer(("a", "b"))
    nm.fit_from_real_points(torch.tensor(props, dtype=torch.double))
    P = nm.to_norm(torch.tensor(props, dtype=torch.double), clip=False).numpy()
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))


def build_membrane():
    # regenerate blends carrying their recipes so the one-hot distance is exact
    lib = np.array(list(load_descriptors().values()))
    from orc_bo.config import MembraneConfig
    from membrane_truth import exact_optimum
    from orc_bo.systems.membrane import black_box_properties
    mem = MembraneConfig()
    recs, props, ys = [], [], []
    for j in range(len(lib)):
        o = exact_optimum(*lib[j], mem)
        if o is not None:
            P, al, _ = black_box_properties(*lib[j], mem)
            recs.append((j, None, 1.0)); props.append((np.log10(P), al)); ys.append(o)
    while len(ys) < N_SUB:
        i, j = RNG.choice(len(lib), 2, replace=False)
        x = RNG.uniform(0.05, 0.95)
        f, d = x * lib[i] + (1 - x) * lib[j]
        o = exact_optimum(f, d, mem)
        if o is not None:
            P, al, _ = black_box_properties(f, d, mem)
            recs.append((int(i), int(j), float(x))); props.append((np.log10(P), al)); ys.append(o)
    return recs, np.array(props), np.array(ys)


def build_orc():
    fr = []
    for f in glob.glob(str(REPO / "bench/campaign_v2/*_mixture/seed_*/scbo_results.csv")):
        fr.append(pd.read_csv(f, usecols=lambda c: c in
                              {"mixture", "comp1", "comp2", "x1", "Tc_K", "Pc_Pa", "eta"}))
    d = pd.concat(fr)
    d["eta"] = pd.to_numeric(d["eta"], errors="coerce")
    d = d[(d.eta > 0) & (d.eta < style.ORC_ETA_CEIL)].groupby("mixture").agg(
        comp1=("comp1", "first"), comp2=("comp2", "first"), x1=("x1", "first"),
        Tc=("Tc_K", "first"), Pc=("Pc_Pa", "first"), eta=("eta", "max")).reset_index()
    d = d.sample(min(N_SUB, len(d)), random_state=0)
    fluids = {f.name: j for j, f in
              enumerate(load_fluids(DATA_DIR / "Joback_Refrigerants.csv"))}
    recs = [(fluids[r.comp1], fluids[r.comp2] if isinstance(r.comp2, str) and r.comp2 else None,
             float(r.x1)) for r in d.itertuples()]
    return recs, d[["Tc", "Pc"]].to_numpy(float), d["eta"].to_numpy(float) * 100


def dist_matrix_onehot(recs):
    n = len(recs)
    D = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            D[a, b] = D[b, a] = onehot_dist(*recs[a], *recs[b])
    return D


def main():
    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=False)
    for ax, (name, builder) in zip(axes, [("ORC", build_orc), ("membrane", build_membrane)]):
        recs, props, y = builder()
        res = analyse(name, dist_matrix_onehot(recs), pairwise_prop(props), y)
        spread = np.percentile(y, 97.5) - np.percentile(y, 2.5)
        for ruler, color in [("one-hot", "#5b5b5b"), ("property", "#c1440e")]:
            d, dy = res[ruler]["d"], res[ruler]["dy"] / spread * 100
            q = np.quantile(d[d > 0], np.linspace(0, 1, 13))
            mids, meds = [], []
            for lo, hi in zip(q[:-1], q[1:]):
                m = (d >= lo) & (d < hi)
                if m.sum() > 30:
                    mids.append(100 * (lo + hi) / 2 / d.max()); meds.append(np.median(dy[m]))
            ax.plot(mids, meds, "-o", ms=3.5, lw=1.8, color=color,
                    label=f"{ruler} ruler (alignment {res[ruler]['cka']:.2f})")
        ax.set_title(f"{name}")
        ax.set_xlabel("ruler distance between two candidates (% of its own max)")
        ax.set_ylabel("median |true objective difference| (% of range)")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Which similarity ruler predicts real performance differences?",
                 y=1.03, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.05,
             "A useful ruler's curve rises from ~0: candidates it calls similar really do "
             "score similarly. A flat curve means the ruler carries no information.\n"
             "'alignment' = centered kernel alignment between an RBF kernel on that ruler "
             "and the true objective structure (higher = the GP prior matches reality).",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "kernel_alignment", figdir=REPO / "viz" / "figures" / "analysis")
    print("wrote", out)


if __name__ == "__main__":
    main()
