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
python -m pytest -q   # expect 112 passed with REFPROP available
```

---

## 3. Available PBS Launchers

All launchers run from the repository root (`cd "$REPO"`), accept `-v ARCH=nested|joint`
(setting `ORC_BO_ARCHITECTURE` and scaling `ORC_BO_COST_BUDGET` accordingly), and include
resume guards skipping seeds whose `summary.txt` already contains `total cost spent`.

| Script | Default `ARCH` | Arms × Seeds | Default Output |
|---|---|---|---|
| `scripts/hpc/campaign.pbs` | `joint` | 4 ORC arms × `N_SEEDS` | `bench/hpc_campaign` |
| `scripts/hpc/equal_init.pbs` | `nested` | 6 equal-start ORC mixture arms × 50 | `bench/equal_init` |
| `scripts/hpc/hard_library.pbs` | `nested` | 4 culled ORC mixture arms × 50 | `bench/hard_library` |
| `scripts/hpc/init_sweep.pbs` | `nested` | 2 ORC + 4 membrane init-size arms × 50 | `bench/init_sweep` |
| `scripts/hpc/membrane.pbs` | `nested` | 4 membrane arms × 50 | `bench/membrane_v1` |
| `scripts/hpc/membrane_descriptor.pbs` | `nested` | 2 descriptor membrane arms × 50 | `bench/membrane_desc` |
| `scripts/hpc/radius_sweep.pbs` | `nested` | 4 radii + 1 ref ORC mixture × 8 | `bench/radius_sweep` |
| `scripts/hpc/representation_ablation.pbs` | `nested` | 8 one-hot/descriptor ORC arms × 50 | `bench/repr_ablation` |

### Example Submissions

```bash
mkdir -p logs
# Smoke test (note: PBS rejects single-element -J 1-1; use 1-2)
qsub -J 1-2 -v ARCH=joint,N_SEEDS=50,OUTDIR=bench/joint_smoke scripts/hpc/campaign.pbs

# Full 4-arm joint ORC campaign (50 seeds -> 200 tasks)
qsub -J 1-200 -v ARCH=joint,N_SEEDS=50,OUTDIR=bench/joint_campaign_v2 scripts/hpc/campaign.pbs

# Full 4-arm nested ORC campaign
qsub -J 1-200 -v ARCH=nested,N_SEEDS=50,OUTDIR=bench/campaign_nested scripts/hpc/campaign.pbs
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
