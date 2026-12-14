"""Exact ground truth for the membrane case study (shared by the analysis scripts).

The inner problem is bilinear in (area, pressure) with a product constraint, and thickness
always optimizes to its lower bound, so the true optimum is closed-form: the best of the
feasible box corners and the constrained-hyperbola arc. Validated to zero error against a
600x600 grid (see session notes 2026-08-19); also used for the inner-optimizer regret audit.
"""
from __future__ import annotations

import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np

# This module imports orc_bo directly, so it must put the chosen variant tree on sys.path
# itself rather than relying on whichever script imported it having done so first.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _variant import DATA_DIR, REPO_ROOT  # noqa: E402

from orc_bo.config import MembraneConfig  # noqa: E402
from orc_bo.systems.membrane import black_box_properties  # noqa: E402

REPO = REPO_ROOT
LIBRARY = DATA_DIR / "polymer_library.csv"


def load_descriptors() -> dict[str, tuple[float, float]]:
    with open(LIBRARY, encoding="utf-8") as fh:
        return {r["polymer_id"]: (float(r["FFV"]), float(r["d_spacing"]))
                for r in csv.DictReader(fh)}


def exact_optimum(ffv: float, d: float, mem: MembraneConfig) -> float | None:
    """True inner optimum for a material; None if infeasible at every module design."""
    P, al, sig = black_box_properties(ffv, d, mem)
    K = mem.w_rec * P * mem.barrer_si * al / mem.thickness_lo
    dp_min = mem.min_flux * mem.thickness_lo / (P * mem.barrer_si)
    dp_lo, dp_hi = max(mem.dp_lo, dp_min), mem.dp_hi
    if dp_lo > dp_hi or sig <= 0:
        return None
    u = mem.pressure_area_limit * sig
    if mem.area_lo * dp_lo > u:
        return None
    f = lambda A, dp: K * A * dp - mem.area_cost * A - mem.pressure_cost * dp  # noqa: E731
    cands = [f(A, dp) for A in (mem.area_lo, mem.area_hi) for dp in (dp_lo, dp_hi)
             if A * dp <= u + 1e-12]
    lo, hi = max(mem.area_lo, u / dp_hi), min(mem.area_hi, u / dp_lo)
    if lo <= hi:
        a_opt = math.sqrt((mem.pressure_cost / mem.area_cost) * u)
        cands += [f(A, u / A) for A in {lo, hi, min(max(a_opt, lo), hi)}]
    return max(cands) if cands else None


def blend_sample(n: int, seed: int = 1, include_pures: bool = True):
    """(descriptor array, property array [log10 P_A, alpha], exact objective array) for the
    pures plus n random binary blends; infeasible candidates carry objective = None."""
    mem = MembraneConfig()
    lib = list(load_descriptors().values())
    rng = np.random.default_rng(seed)
    pts = list(lib) if include_pures else []
    for _ in range(n):
        i, j = rng.choice(len(lib), 2, replace=False)
        x = rng.uniform(0.05, 0.95)
        pts.append((x * lib[i][0] + (1 - x) * lib[j][0],
                    x * lib[i][1] + (1 - x) * lib[j][1]))
    desc, props, objs = [], [], []
    for ffv, d in pts:
        P, al, _ = black_box_properties(ffv, d, mem)
        desc.append((ffv, d))
        props.append((math.log10(P), al))
        objs.append(exact_optimum(ffv, d, mem))
    return np.array(desc), np.array(props), np.array(objs, dtype=object)


def realizable_cloud(x_steps: int = 19):
    """Property points [log10 P_A, alpha] of ALL pures + all pair/composition blends."""
    mem = MembraneConfig()
    lib = np.array(list(load_descriptors().values()))
    xs = np.linspace(0.05, 0.95, x_steps)
    ff, dd = [lib[:, 0]], [lib[:, 1]]
    for i, j in itertools.combinations(range(len(lib)), 2):
        ff.append(xs * lib[i, 0] + (1 - xs) * lib[j, 0])
        dd.append(xs * lib[i, 1] + (1 - xs) * lib[j, 1])
    ff, dd = np.concatenate(ff), np.concatenate(dd)
    P = mem.perm_scale * np.exp((ff - mem.perm_ffv_ref) / mem.perm_ffv_tau) * (1 + mem.perm_d_coef * dd)
    A = mem.sel_scale * np.exp(-(ff - mem.perm_ffv_ref) / mem.sel_ffv_tau) \
        * np.exp(-((dd - mem.sel_d_center) ** 2) / mem.sel_d_width)
    return np.stack([np.log10(P), A], 1)
