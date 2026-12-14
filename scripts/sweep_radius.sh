#!/usr/bin/env bash
# radius_norm sweep: find the largest radius at which two-stage's targeting loop actually
# performs property screens instead of starving.
#
# WHY. `radius_norm` is a radius in the 2-D NORMALISED PROPERTY SPACE (Tc, Pc on [0,1]^2), not
# in the 61-dimensional one-hot space where it would indeed be tiny. One disc of radius 0.15
# covers pi*0.15^2 ~= 7% of the whole box, and measured on bench/hpc_campaign the union of a
# run's realized points already covers a MEDIAN 60% of it. Inverse design then steers p* toward
# high-P_reach regions -- i.e. into the covered part -- so ~95% of Step-8 targets are already
# reached. A pre-reached target triggers no new screen, so no new fluid is realized, so every
# candidate has already been simulated, so the loop stops with "no novel candidate".
#
#   radius_norm  0.15   0.10   0.05   0.02
#   box covered  0.64   0.41   0.16   0.04
#
# WHAT TO LOOK AT. Judge on `n_loop_screens` and the evaluation count FIRST, eta second. An arm
# that buys no property information after initialisation cannot demonstrate an information
# advantage however fair the cost accounting is; restoring the mechanism is the prerequisite for
# the comparison meaning anything.
#
# Usage (TOTAL is the whole pot in UNITS, not a run count):
#   bash scripts/sweep_radius.sh                       # defaults below (2500-unit pot)
#   SEEDS=0,1,2,3,4,5,6,7 TOTAL=2500 bash scripts/sweep_radius.sh
#   PY=python bash scripts/sweep_radius.sh             # on Linux/HPC after activating the venv
set -u
cd "$(dirname "$0")/.."

PY=${PY:-./venv/Scripts/python.exe}
OUT=${OUT:-bench/radius_sweep}
ARCH=${ARCH:-nested}
export ORC_BO_ARCHITECTURE="$ARCH"
SEEDS=${SEEDS:-0,1,2,3,4}
# TOTAL is the whole pot IN UNITS (e.g. 2500), not a count of runs. One process evaluation
# costs PROCESS_COST units, so the run count the engine actually uses is TOTAL / PROCESS_COST.
TOTAL=${TOTAL:-2500}
PROCESS_COST=${PROCESS_COST:-50}
MODE=${MODE:-mixture}
RADII=${RADII:-"0.15 0.10 0.05 0.02"}
WORKERS=${WORKERS:-6}

if (( TOTAL % PROCESS_COST != 0 )); then
  echo "TOTAL ($TOTAL) must be a whole multiple of PROCESS_COST ($PROCESS_COST)" >&2
  exit 2
fi
export ORC_BO_COST_BUDGET=$(( TOTAL / PROCESS_COST ))
export ORC_BO_PROCESS_COST="$PROCESS_COST"
echo "pot = $TOTAL units = $ORC_BO_COST_BUDGET process evaluations at $PROCESS_COST each"
export ORC_BO_LAB_COST=0          # free screening: isolates the mechanism from the price
# DEPRECATED 2026-09-18: the ORC recuperator is being removed from the cycle model. Every bench
# tree written before this date ran it ON and reads roughly 1.2 pp higher, so results from here
# on are NOT efficiency-comparable with them. Set this back to 1 only to reproduce such a tree.
export ORC_BO_RECUPERATOR=0
export ORC_BO_GRID_POLISH=1
export ORC_BO_STEP8_PROPOSAL=inverse
export ORC_BO_N_SCREEN_INIT=${ORC_BO_N_SCREEN_INIT:-150}
export ORC_BO_N_SIM_INIT=${ORC_BO_N_SIM_INIT:-10}

for r in $RADII; do
  echo "=== radius_norm=$r ==="
  ORC_BO_RADIUS_NORM="$r" "$PY" -m benchmarks.run_benchmark \
    --stages twostage --modes "$MODE" \
    --seed-list "$SEEDS" --n-init 20 \
    --backend REFPROP --workers "$WORKERS" \
    --outdir "$OUT/r$r"
done

echo
echo "=== summary: evaluations / loop screens / best eta ==="
"$PY" - "$OUT" <<'EOF'
import pathlib, re, sys
import numpy as np, pandas as pd

root = pathlib.Path(sys.argv[1])
print(f"{'radius':<9}{'seeds':>6}{'evals':>8}{'loop_screens':>14}{'lab_screens':>13}{'best eta %':>12}")
for d in sorted(root.glob("r*")):
    ev, loop, lab, eta = [], [], [], []
    for s in sorted(d.glob("*/seed_*")):
        csv = s / "scbo_results.csv"
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        if not len(df):
            continue
        txt = (s / "summary.txt").read_text(errors="ignore")
        ev.append(len(df))
        eta.append(df["eta"].max() * 100)
        for key, acc in (("n_loop_screens", loop), ("n_lab_screens", lab)):
            m = re.search(rf"{key}:\s*(\d+)", txt)
            acc.append(int(m.group(1)) if m else 0)
    if ev:
        print(f"{d.name[1:]:<9}{len(ev):>6}{np.median(ev):>8.0f}"
              f"{np.median(loop):>14.0f}{np.median(lab):>13.0f}{np.median(eta):>12.3f}")
EOF
