# Running the campaign on Imperial RCS HPC

One array task per `(stage, mode, seed)` triple, single core each. Seeds are independent, so
this is a pure throughput workload: ~80 seed-units that take ~11 h locally finish in well under
an hour given enough concurrent tasks.

**GPUs are not useful here** — REFPROP is CPU Fortran and cannot be offloaded, and the GPs are
tiny (<= 50 training points), so the acquisition optimisation dominates. Request CPU only.

---

## 0. Before anything: check for a central REFPROP

```bash
module avail refprop
```

If RCS already provides REFPROP centrally, use it and skip §2 — it also removes the licensing
question below entirely.

## 1. Licence note (read once)

A single-user NIST licence is tied to **you, not the machine**: *"the license to use it applies
to you, not for your computer; and thus you can install the program on all computers that are
for your use only."* NIST does not explicitly address shared clusters. So:

- install under your own `$HOME`, never in a shared/project space
- `chmod 700 $HOME/refprop` so only your jobs can read it
- if you want certainty, email NIST before running the full campaign

You must supply the FORTRAN source from your own licensed copy; it is not in this repo.

## 2. Build `librefprop.so`

```bash
module load cmake gcc                      # need cmake + gfortran
git clone https://github.com/usnistgov/REFPROP-cmake.git && cd REFPROP-cmake
mkdir build && cd build
cmake .. -DREFPROP_FORTRAN_PATH=$HOME/refprop/fortran -DCMAKE_BUILD_TYPE=Release
cmake --build .
cp librefprop.so $HOME/refprop/
chmod -R 700 $HOME/refprop
```

`$HOME/refprop` must end up containing `librefprop.so` **and** the `FLUIDS/` and `MIXTURES/`
data directories — CoolProp needs both.

## 3. Python environment

```bash
module load Python/3.13                    # or: module load anaconda3/personal
python -m venv $HOME/orcbo-venv
source $HOME/orcbo-venv/bin/activate
pip install -r requirements.txt
```

All dependencies have Linux wheels. Install the CPU build of torch — a GPU build wastes install
time and buys nothing.

## 4. Verify REFPROP before submitting anything

```bash
export ORC_BO_REFPROP_PATH=$HOME/refprop
python -c "import CoolProp.CoolProp as CP; print(CP.PropsSI('Tcrit','REFPROP::R134a'))"
```

Then check a **mixture**, which is the path that actually matters — mixtures are REFPROP-only in
this codebase (`thermo.critical_properties` raises rather than falling back to HEOS):

```bash
python -c "
from orc_bo import thermo
print(thermo.critical_properties('Isopentane','n-Hexane',0.5))"
```

Finally run the suite: `python -m pytest tests/ -q` (expect 59 passed).

## 5. Submit

```bash
mkdir -p logs
qsub -J 1-1  scripts/hpc/campaign.pbs      # smoke: one task first
qsub         scripts/hpc/campaign.pbs      # full 80-task array
qsub -J 1-80%20 scripts/hpc/campaign.pbs   # or cap concurrency at 20
```

Override defaults with `-v`, e.g. `qsub -v REPO=$HOME/orc_bo,OUTDIR=bench/hpc_campaign ...`.

Index map (`N_SEEDS=20`): tasks 1–20 one-stage pure, 21–40 one-stage mixture, 41–60 two-stage
pure, 61–80 two-stage mixture.

## 6. Check completeness and resubmit stragglers

A seed is complete iff its `summary.txt` contains **`backend could not evaluate`** — the last
note written, by *both* pipelines. Do **not** use `n_loop_screens` here: that note is written
only by `twostage.py`, so it silently reports every one-stage seed as incomplete. (It is a
valid marker in `scripts/run_inverse50.sh`, which runs two-stage arms only.)

Crashed partials are detectable this way and are overwritten cleanly on re-run
(`RunWriter` opens `"w"`):

```bash
# incomplete or killed seeds
for f in bench/hpc_campaign/*/seed_*/summary.txt; do
  grep -q "backend could not evaluate" "$f" || echo "INCOMPLETE: $f"
done

# completed count, per arm
for d in bench/hpc_campaign/*/; do
  printf '%-22s %s\n' "$(basename "$d")" \
    "$(grep -l 'backend could not evaluate' "$d"/seed_*/summary.txt 2>/dev/null | wc -l)"
done
```

Resubmit any missing index individually with `qsub -J <idx>-<idx> scripts/hpc/campaign.pbs`.

Then aggregate: `python -m benchmarks.aggregate_results bench/hpc_campaign`.

---

## Do not mix platforms

torch/BLAS differences mean a seed will **not** reproduce bit-for-bit between Windows and Linux.
Run all four arms on the cluster, or all four locally — never pair cluster two-stage results
against local one-stage results. That is the same trap that made `bench/overnight`'s one-stage
arm unusable after the `snap_to_mixture` fix, in a new disguise.

## Scaling to 50 seeds

The power analysis (sd of the paired per-seed difference = 0.509 pp) puts the minimum detectable
effect at 0.32 pp for n=20 — larger than every effect measured so far. For 0.20 pp resolution
you need ~50 seeds per arm: submit with `-v N_SEEDS=50` and `-J 1-200`.
