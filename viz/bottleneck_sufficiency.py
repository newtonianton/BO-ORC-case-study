"""Item 1 — bottleneck sufficiency: is the 2-property summary of a chemical good enough?

Method ("property twins"): for every fully-evaluated candidate, find a DIFFERENT chemical
whose two properties are nearly identical (within radius in normalized property space) and
compare their operating-point-optimized objectives. If the 2-number summary were lossless,
twins would always score the same; the twin-gap distribution measures exactly what the
compression throws away — the irreducible noise floor of the property→performance layer
(GPR2), and a ceiling on any property-guided method.

ORC: pooled distinct combos from bench/campaign_v2 (best-known eta per combo).
Membrane: exact optima from the closed-form solver (viz/membrane_truth.py).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from membrane_truth import blend_sample  # noqa: E402
from orc_bo.targeting import PropNormalizer  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RADIUS = 0.02


def twin_gaps(props: np.ndarray, obj: np.ndarray, radius: float = RADIUS):
    """|objective gap| to the nearest OTHER candidate within radius (normalized space)."""
    nm = PropNormalizer(("a", "b"))
    nm.fit_from_real_points(torch.tensor(props, dtype=torch.double))
    P = nm.to_norm(torch.tensor(props, dtype=torch.double), clip=False).numpy()
    dist, idx = cKDTree(P).query(P, k=2)
    ok = dist[:, 1] <= radius
    gaps = np.abs(obj[ok] - obj[idx[ok, 1]])
    spread = np.percentile(obj, 97.5) - np.percentile(obj, 2.5)
    return gaps / spread, ok.mean()


def orc_data():
    fr = []
    for f in glob.glob(str(REPO / "bench/campaign_v2/*_mixture/seed_*/scbo_results.csv")):
        fr.append(pd.read_csv(f, usecols=lambda c: c in {"mixture", "Tc_K", "Pc_Pa", "eta"}))
    d = pd.concat(fr)
    d["eta"] = pd.to_numeric(d["eta"], errors="coerce")
    d = d[(d.eta > 0) & (d.eta < style.ORC_ETA_CEIL)].groupby("mixture").agg(
        Tc=("Tc_K", "first"), Pc=("Pc_Pa", "first"), eta=("eta", "max")).reset_index()
    return d[["Tc", "Pc"]].to_numpy(float), d["eta"].to_numpy(float) * 100


def membrane_data():
    _, props, objs = blend_sample(6000)
    feas = np.array([o is not None for o in objs])
    return props[feas], objs[feas].astype(float)


def main():
    style.apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    stats = {}
    for name, (props, obj), color in [("ORC", orc_data(), style.STAGE_COLOR["one-stage"]),
                                      ("membrane", membrane_data(), "#c1440e")]:
        g, twin_frac = twin_gaps(props, obj)
        stats[name] = (len(g), np.median(g), np.percentile(g, 90), twin_frac)
        xs = np.sort(g)
        ax.plot(xs * 100, np.arange(1, len(xs) + 1) / len(xs) * 100, color=color, lw=2.0,
                label=f"{name}  (median {100*np.median(g):.1f}% · p90 {100*np.percentile(g,90):.0f}%)")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 100)
    ax.set_xlabel("twin objective gap, % of the objective's whole range (log scale)")
    ax.set_ylabel("% of twin pairs with a gap this small or smaller")
    ax.axhline(50, color="#c3c2b7", lw=0.8, ls=":")
    ax.axhline(90, color="#c3c2b7", lw=0.8, ls=":")
    ax.legend(loc="upper left")
    ax.set_title("How lossy is the 2-property summary?  (distribution of property-twin gaps)")
    fig.text(0.5, -0.06,
             "A 'twin pair' = two DIFFERENT chemicals whose two properties nearly coincide "
             f"(within {RADIUS} in normalized property space).\n"
             "If the property summary were lossless, every gap would be 0. The curve's tail "
             "is chemistry the summary does not record\n(e.g. ORC mixture glide) — a noise "
             "floor for the property→performance model and a ceiling for any property-guided method.",
             ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, "bottleneck_sufficiency", figdir=REPO / "viz" / "figures" / "analysis")
    for k, (n, med, p90, tf) in stats.items():
        print(f"{k}: {n} twin pairs ({100*tf:.0f}% of candidates have a twin)  "
              f"median gap {100*med:.1f}%  p90 {100*p90:.0f}% of objective range")
    print("wrote", out)


if __name__ == "__main__":
    main()
