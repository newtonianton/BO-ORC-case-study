"""Generate the committed polymer library for the membrane case study (Hammond A.12).

Samples N base polymers in descriptor space (FFV, d_spacing) by scrambled Sobol, then
verifies by EXACT ENUMERATION (the property map and module model are analytic) that the
shaped problem has the intended structure:

  1. a meaningful fraction of the library is genuinely infeasible (no module design meets
     the min-flux constraint) -> GPC2 has a real boundary to learn;
  2. the best binary BLEND beats the best PURE polymer by a real margin -> the mixture
     arms are load-bearing;
  3. the objective spread across materials is a large fraction of its magnitude -> the
     search is about the material, not the module.

The inner optimum for a polymer is found on a dense (A_m, dp) grid at delta = delta_lo
(the objective is strictly improved by thinner membranes and no constraint opposes it),
which is exact to grid resolution ONLY. ⚠ The grid under-reports: the printed pure-best
1361.5 / blend-best 1545.3 are 1367.4 / 1562.0 by the closed-form solver
(viz/membrane_truth.exact_optimum, 2026-09-11). Use that solver for ground truth; this
script's checks are for library SHAPE (dead fraction, blend > pure), not for the numbers.

Output: orc_bo/data/polymer_library.csv  (polymer_id, FFV, d_spacing) -- committed.
The chosen shaping constants (W_REC, MIN_FLUX) are printed and must match MembraneConfig.

Usage:  python scripts/make_polymer_library.py
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import qmc

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "orc_bo" / "data" / "polymer_library.csv"

# Library design -------------------------------------------------------------------------
N_POLYMERS = 160          # > evaluation budget (100), so one-hot cannot simply enumerate
SOBOL_SEED = 42
FFV_RANGE = (0.10, 0.30)
D_RANGE = (3.0, 8.0)
# No PURE polymer is sampled inside this high-performance hole (FFV > lo and d in band):
# real polymer families cluster, leaving gaps that blends interpolate into. Blends of
# hole-edge polymers reach the optimal chain spacing (d ~ 5) at high FFV; pures cannot --
# this is what makes the mixture arms load-bearing.
HOLE_FFV_LO = 0.24
HOLE_D_BAND = (4.2, 5.8)

# Shaped problem constants (must match MembraneConfig defaults) --------------------------
W_REC = 1.0e3             # recovery weight (paper: 1) -- makes the material term O(costs)
MIN_FLUX = 4.0e-5         # g1 threshold (paper: 1e-6) -- polymers with FFV < ~0.16 are
                          # infeasible at EVERY module design (~30 % of the box)

MEM = SimpleNamespace(
    perm_scale=1000.0, perm_ffv_ref=0.15, perm_ffv_tau=0.05, perm_d_coef=0.1,
    sel_scale=50.0, sel_ffv_tau=0.1, sel_d_center=5.0, sel_d_width=4.0,
    strength_scale=100.0, strength_ffv_ref=0.4, strength_d_ref=10.0,
)

AREA = (10.0, 1000.0)
THICK_LO = 0.1
DP = (1.0, 20.0)
PRESSURE_AREA_LIMIT = 100.0
AREA_COST, PRESSURE_COST = 0.1, 10.0


def props(ffv: float, d: float):
    p_a = MEM.perm_scale * math.exp((ffv - MEM.perm_ffv_ref) / MEM.perm_ffv_tau) \
        * (1.0 + MEM.perm_d_coef * d)
    alpha = MEM.sel_scale * math.exp(-(ffv - MEM.perm_ffv_ref) / MEM.sel_ffv_tau) \
        * math.exp(-((d - MEM.sel_d_center) ** 2) / MEM.sel_d_width)
    sigma = MEM.strength_scale * (MEM.strength_ffv_ref - ffv) * (MEM.strength_d_ref - d)
    return p_a, alpha, sigma


def best_objective(ffv: float, d: float, n_grid: int = 80):
    """Exact-to-grid inner optimum at delta = THICK_LO. Returns (objective|None if infeasible)."""
    p_a, alpha, sigma = props(ffv, d)
    ams = np.exp(np.linspace(math.log(AREA[0]), math.log(AREA[1]), n_grid))
    dps = np.linspace(DP[0], DP[1], n_grid)
    am_g, dp_g = np.meshgrid(ams, dps, indexing="ij")
    j_a = p_a * dp_g / THICK_LO * 1e-10
    feasible = (j_a >= MIN_FLUX) & (dp_g * am_g / sigma <= PRESSURE_AREA_LIMIT)
    if not feasible.any():
        return None
    obj = W_REC * j_a * am_g * alpha - AREA_COST * am_g - PRESSURE_COST * dp_g
    return float(obj[feasible].max())


def main() -> None:
    sob = qmc.Sobol(d=2, scramble=True, seed=SOBOL_SEED)
    u = sob.random(512)   # power of 2; rejection-sample the hole, take the first N
    f_all = FFV_RANGE[0] + u[:, 0] * (FFV_RANGE[1] - FFV_RANGE[0])
    d_all = D_RANGE[0] + u[:, 1] * (D_RANGE[1] - D_RANGE[0])
    keep = ~((f_all > HOLE_FFV_LO) & (d_all > HOLE_D_BAND[0]) & (d_all < HOLE_D_BAND[1]))
    ffvs = f_all[keep][:N_POLYMERS]
    ds = d_all[keep][:N_POLYMERS]
    assert len(ffvs) == N_POLYMERS, "Sobol pool too small after hole rejection"

    # ---- shaped-problem checks by enumeration ----
    pure = [best_objective(f, d) for f, d in zip(ffvs, ds)]
    n_dead = sum(1 for o in pure if o is None)
    feas = [o for o in pure if o is not None]
    print(f"library: N={N_POLYMERS}  infeasible: {n_dead}/{N_POLYMERS} "
          f"({100 * n_dead / N_POLYMERS:.0f} %)")
    print(f"pure objectives: best {max(feas):.2f}  median {np.median(feas):.2f}  "
          f"worst {min(feas):.2f}")

    best_pure = max(feas)
    best_blend, blend_pair = -math.inf, None
    xs = np.linspace(0.05, 0.95, 19)
    for i in range(N_POLYMERS):
        for j in range(i + 1, N_POLYMERS):
            for x1 in xs:
                f = x1 * ffvs[i] + (1 - x1) * ffvs[j]
                d = x1 * ds[i] + (1 - x1) * ds[j]
                o = best_objective(f, d, n_grid=40)
                if o is not None and o > best_blend:
                    best_blend, blend_pair = o, (i, j, x1)
    i, j, x1 = blend_pair
    print(f"best blend: p{i:03d}[{x1:.2f}]&p{j:03d} -> {best_blend:.2f}  "
          f"(FFV={x1 * ffvs[i] + (1 - x1) * ffvs[j]:.3f}, "
          f"d={x1 * ds[i] + (1 - x1) * ds[j]:.2f})")
    print(f"blend-best - pure-best margin: {best_blend - best_pure:+.2f} "
          f"({100 * (best_blend - best_pure) / abs(best_pure):+.1f} %)")
    print(f"shaping constants: W_REC={W_REC:g}  MIN_FLUX={MIN_FLUX:g} "
          "(MembraneConfig must match)")

    OUT.write_text("polymer_id,FFV,d_spacing\n" + "".join(
        f"p{k:03d},{ffvs[k]:.6f},{ds[k]:.6f}\n" for k in range(N_POLYMERS)))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
