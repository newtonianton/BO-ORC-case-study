#!/usr/bin/env bash
# Resumable launcher for the inverse-methodology campaign (bench/inverse50).
#
# The paper's two-stage method (step8_proposal=inverse) at the converged budget, replacing
# bench/overnight's two-stage arms, which ran the forward-screening PROPOSAL ablation
# (step8_proposal=screen -- a candidate-selection strategy, not to be confused with property
# screens, the lab-scale lookups that lab_cost prices). One-stage arms are NOT re-run: they
# never touch step8_proposal, so bench/overnight's seeds 0-19 pair directly.
#
# Free PROPERTY screening (lab_cost=0) keeps the trajectory price-independent so one campaign
# re-costs to every screen price; the per-row `screens` column carries the interleaved
# property screens.
#
# Resumable: a seed is complete iff its summary.txt has the `n_loop_screens` note (written
# after the Step-8 loop). Anything else -- missing or crashed mid-run -- is re-run from
# scratch (RunWriter opens with "w", so partials are overwritten cleanly). Mixture runs
# before pure: it is the scientific payload; pure is 2x2 completeness.
set -u
cd "$(dirname "$0")/.."

ARCH=${ARCH:-nested}
export ORC_BO_ARCHITECTURE="$ARCH"
if [ "$ARCH" = "joint" ]; then
  export ORC_BO_COST_BUDGET=${ORC_BO_COST_BUDGET:-200}
else
  export ORC_BO_COST_BUDGET=${ORC_BO_COST_BUDGET:-50}
fi
export ORC_BO_LAB_COST=0
export ORC_BO_PROCESS_COST=50
# DEPRECATED 2026-09-18: the ORC recuperator is being removed from the cycle model. Every bench
# tree written before this date ran it ON and reads roughly 1.2 pp higher, so results from here
# on are NOT efficiency-comparable with them. Set this back to 1 only to reproduce such a tree.
export ORC_BO_RECUPERATOR=0
export ORC_BO_GRID_POLISH=1
export ORC_BO_STEP8_PROPOSAL=inverse

# Interpreter is overridable so the same launcher works on Windows (Git Bash, venv/Scripts)
# and on Linux/HPC (PY=python after activating the environment).
PY=${PY:-./venv/Scripts/python.exe}
OUT=${OUT:-bench/inverse50}

for mode in mixture pure; do
  pending=()
  for s in $(seq 0 19); do
    summary="$OUT/twostage_${mode}/seed_$(printf '%03d' "$s")/summary.txt"
    grep -q "n_loop_screens" "$summary" 2>/dev/null || pending+=("$s")
  done
  if [ ${#pending[@]} -eq 0 ]; then
    echo "twostage_${mode}: all 20 seeds complete, skipping"
    continue
  fi
  seedlist=$(IFS=,; echo "${pending[*]}")
  echo "twostage_${mode}: running seeds ${seedlist}"
  "$PY" -m benchmarks.run_benchmark \
    --stages twostage --modes "$mode" \
    --seed-list "$seedlist" --n-init 5 \
    --backend REFPROP --workers 6 --outdir "$OUT"
done
echo "inverse50 campaign complete"
