# Running Campaigns on Imperial RCS HPC

One PBS array task per `(arm, seed)` pair, single core each. Seeds are independent, so this is
pure CPU throughput (**do not request GPUs** — REFPROP is CPU Fortran and the GPs are small).

---

## 1. REFPROP Setup (ORC mixtures only; membrane needs no REFPROP)

Check for a central installation first (`module avail refprop`). If building from your own NIST
single-user license, keep it strictly private under `$HOME`:

```bash
module load cmake gcc
git clone https://github.com/usnistgov/REFPROP-cmake.git && cd REFPROP-cmake
mkdir build && cd build
cmake .. -DREFPROP_FORTRAN_PATH=$HOME/refprop/fortran -DCMAKE_BUILD_TYPE=Release
cmake --build .
cp librefprop.so $HOME/refprop/
chmod -R 700 $HOME/refprop
```

`$HOME/refprop` must contain `librefprop.so`, `FLUIDS/`, and `MIXTURES/`.

## 2. Python Environment & Verification

```bash
module load Python/3.13.5-GCCcore-14.3.0
python -m venv $HOME/orcbo-venv
source $HOME/orcbo-venv/bin/activate
pip install -r requirements.txt pytest
```

Verify REFPROP and the test suite from the repository root (`$HOME/orc_bo`):

```bash
export ORC_BO_REFPROP_PATH=$HOME/refprop
python -c "from orc_bo import thermo; print(thermo.critical_properties('Isopentane','n-Hexane',0.5))"
python -m pytest -q   # expect 130 passed with REFPROP available
```

---

## 3. Available PBS Launchers

All launchers run from the repository root (`cd "$REPO"`), accept
`-v TIER=joint|nested|nested_polish` (setting `ORC_BO_TIER`, scaling `ORC_BO_COST_BUDGET` and
radius settings accordingly; legacy `-v ARCH=joint|nested` remains supported), and include
resume guards skipping seeds whose `summary.txt` already contains `total cost spent`.

| Script | Default `TIER` | Arms × Seeds | Default Output |
|---|---|---|---|
| `scripts/hpc/campaign.pbs` | `joint` | 4 ORC arms × `N_SEEDS` | `bench/hpc_campaign` |
| `scripts/hpc/equal_init.pbs` | `nested_polish` | 6 equal-start ORC mixture arms × 50 | `bench/equal_init` |
| `scripts/hpc/hard_library.pbs` | `nested_polish` | 4 culled ORC mixture arms × 50 | `bench/hard_library` |
| `scripts/hpc/init_sweep.pbs` | `nested_polish` | 2 ORC + 4 membrane init-size arms × 50 | `bench/init_sweep` |
| `scripts/hpc/membrane.pbs` | `nested` | 4 membrane arms × 50 | `bench/membrane_v1` |
| `scripts/hpc/membrane_descriptor.pbs` | `nested` | 2 descriptor membrane arms × 50 | `bench/membrane_desc` |
| `scripts/hpc/radius_sweep.pbs` | `nested_polish` | 4 radii + 1 ref ORC mixture × 8 | `bench/radius_sweep` |
| `scripts/hpc/representation_ablation.pbs` | `nested_polish` | 8 one-hot/descriptor ORC arms × 50 | `bench/repr_ablation` |

### Example Submissions (3-Tier Ladder × Both Case Studies)

```bash
mkdir -p logs
# Smoke test (note: PBS rejects single-element -J 1-1; use 1-2)
qsub -J 1-2 -v TIER=joint,N_SEEDS=50,OUTDIR=bench/orc_joint_smoke scripts/hpc/campaign.pbs

# ORC — 4 arms × 50 seeds = 200 tasks per tier
qsub -J 1-200 -v TIER=joint,N_SEEDS=50,OUTDIR=bench/orc_joint scripts/hpc/campaign.pbs
qsub -J 1-200 -v TIER=nested,N_SEEDS=50,OUTDIR=bench/orc_nested scripts/hpc/campaign.pbs
qsub -J 1-200 -v TIER=nested_polish,N_SEEDS=50,OUTDIR=bench/orc_nested_polish scripts/hpc/campaign.pbs

# Membrane — 4 arms × 50 seeds = 200 tasks per tier
qsub -J 1-200 -v TIER=joint,N_SEEDS=50,OUTDIR=bench/membrane_joint scripts/hpc/membrane.pbs
qsub -J 1-200 -v TIER=nested,N_SEEDS=50,OUTDIR=bench/membrane_nested scripts/hpc/membrane.pbs
qsub -J 1-200 -v TIER=nested_polish,N_SEEDS=50,OUTDIR=bench/membrane_nested_polish scripts/hpc/membrane.pbs
```

## 4. Checking Completeness & Resubmitting

A seed is complete iff its `summary.txt` contains **`total cost spent`**:

```bash
for d in bench/<campaign>/*/; do
  printf '%-22s %s\n' "$(basename "$d")" \
    "$(grep -l 'total cost spent' "$d"/seed_*/summary.txt 2>/dev/null | wc -l)"
done
```

Because every launcher carries a resume guard, simply re-submitting the array (or missing
indices) skips completed seeds and cleanly overwrites crashed partials.

## 5. Platform Parity

Never pair arms run on Linux HPC against arms run on Windows locally: torch/BLAS differences
prevent bit-for-bit seed identity across platforms.
