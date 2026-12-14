# `orc_bo` — Multi-Stage Bayesian Optimization for Material & Process Design

Constrained Bayesian optimization comparing a **one-stage** pipeline (direct BO over chemical
representations) against a **two-stage** pipeline (cheap property screening → property-space
inverse design) across two process-design case studies:

1. **ORC working fluids** (`system="orc"`): pure fluids and binary mixtures from a 61-species
   library (`orc_bo/data/Joback_Refrigerants.csv`), maximizing subcritical Organic Rankine Cycle
   thermal efficiency $\eta$ subject to pressure-ordering and full-profile pinch constraints
   (CoolProp HEOS for pure fluids, REFPROP for mixtures).
2. **Gas-separation membranes** (`system="membrane"`): pure polymers and binary blends from a
   160-polymer library (`orc_bo/data/polymer_library.csv`, shaped Hammond et al. Appendix A.12
   benchmark; see [`docs/membrane_methodology.md`](docs/membrane_methodology.md)), targeting
   $(\log_{10} P_A, \alpha)$ and optimizing module area, thickness, and pressure drop.

Both **one-hot** and **descriptor** chemical representations (`ORC_BO_CHEM_REPR=onehot|descriptor`)
are supported, and continuous proposals are snapped to concrete pure species or binary blends.

---

## Two Architectures (`ORC_BO_ARCHITECTURE`)

Both architectures live in the single root `orc_bo/` package and are selected via
`--architecture {nested,joint}` or `ORC_BO_ARCHITECTURE`:

| | `nested` *(default)* | `joint` |
|---|---|---|
| outer search space | chemicals only (`[0,1]^feat_dim`) | chemicals **+** operating point `u` (`[0,1]^(feat_dim+op_dim)`) |
| process variables | solved per chemical by inner SCBO (TuRBO) + grid polish | outer search dimensions, re-optimized after chemical resolves |
| simulations / eval (ORC) | ~386 | **1** |
| recorded `eta` | chemical's *optimized* objective | objective **at the sampled operating point** |
| typical HPC budget | 100 evals (5,000 units) | 400 evals (20,000 units) |

⚠ **Efficiencies are not comparable across `nested` and `joint`**, or across pre-2026-09-18
recuperated runs vs. current non-recuperated runs. Every `summary.txt` header records the
architecture and full resolved configuration.

---

## Repository Layout

```
orc_bo/
  config.py          Frozen dataclasses (ORC, BO, mixture, two-stage, thermo, membrane, paths)
                     + TOML and ORC_BO_* env-var loader.
  logging_setup.py   Logging and warning configuration.
  thermo.py          CoolProp/REFPROP wrapper, screen counting, and dead-pair caching.
  geometry.py        Vertex/edge snapping (one-hot & descriptor), canonical keys, REFPROP strings.
  descriptors.py     Chemical feature matrices (one-hot identity vs RDKit descriptors).
  orc_model.py       ORCSimulator: subcritical ORC model with full-profile pinch and global +
                     per-point local Carnot guards.
  constraints.py     ORC constraint vector + MixtureConstraintManager screening helpers.
  scbo.py            Dimension-generic SCBO/TuRBO core + ORC pressure bounds & grid polish.
  targeting.py       PropNormalizer, GP/variational GPC helpers, greedy maximin, targeting loop.
  seeding.py         Reproducible seed derivation from PYTHONHASHSEED / JOBACK_SEED.
  cli.py             python -m orc_bo.cli onestage|twostage ...
  systems/           Case-study seam: base.py (System), orc.py, membrane.py.
  pipelines/         common.py (shared LHS initial design, RunWriter), onestage.py, twostage.py.
  data/              Fluid, culled-fluid, SMILES/RDKit descriptor, and polymer CSVs.

benchmarks/          Multi-seed parallel runner (run_benchmark.py) and CSV/LaTeX aggregator.
scripts/             Chys Table 4 validation (validate_chys.py), library/descriptor builders,
                     and HPC PBS launchers (scripts/hpc/).
viz/                 Plotting & deep-GP diagnostic suite (see viz/README.md).
bench/               Retained campaign datasets (see docs/DATA_CATALOG.md).
docs/                Data catalog, experiment log, and membrane methodology.
tests/               Unified pytest suite covering both nested and joint architectures.
```

---

## Installation

```bash
python -m venv venv
venv/Scripts/python -m pip install -r requirements.txt        # Windows
# source venv/bin/activate && pip install -r requirements.txt # Unix

# Development / testing / RDKit descriptor generation:
pip install -r requirements-dev.txt
```

- **Pure-fluid ORC** runs on CoolProp **HEOS** (no license needed).
- **Binary-mixture ORC** requires a licensed **REFPROP** installation reachable by CoolProp
  (`ORC_BO_REFPROP_PATH`). Pairs REFPROP cannot evaluate raise and are skipped.
- **Membrane** is purely analytic (no REFPROP needed).

Select the backend with `--backend {HEOS,REFPROP}` or `ORC_BO_BACKEND`.

---

## Usage

Run commands from the repository root. The seed is read from `PYTHONHASHSEED`.

```bash
# One-stage, pure ORC fluids (nested default, HEOS)
PYTHONHASHSEED=0 python -m orc_bo.cli onestage \
    --mode pure --backend HEOS --architecture nested \
    --n-init 3 --scbo-budget 10 --outdir runs/pure_onestage

# Two-stage, binary ORC mixtures (joint architecture, REFPROP)
PYTHONHASHSEED=0 python -m orc_bo.cli twostage \
    --mode mixture --backend REFPROP --architecture joint \
    --n-init 5 --scbo-budget 20 --outdir runs/mixture_joint

# Multi-seed benchmark + aggregation
python -m benchmarks.run_benchmark \
    --stages onestage,twostage --modes pure,mixture \
    --backend REFPROP --architecture nested \
    --seeds 20 --n-init 20 --workers 4 --outdir bench/my_run
python -m benchmarks.aggregate_results bench/my_run --latex
```

Each seed writes `scbo_results.csv`, `sequence.csv`, and `summary.txt` under
`<outdir>/<stage>_<mode>/seed_XXX/`.

### Configuration via TOML & Environment Variables

Pass `--config path/to/config.toml` or set `ORC_BO_*` env vars (`ORC_BO_ARCHITECTURE`,
`ORC_BO_SYSTEM`, `ORC_BO_BACKEND`, `ORC_BO_CHEM_REPR`, `ORC_BO_COST_BUDGET`,
`ORC_BO_PROCESS_COST`, `ORC_BO_LAB_COST`, `ORC_BO_N_SCREEN_INIT`, `ORC_BO_N_SIM_INIT`,
`ORC_BO_RADIUS_NORM`, `ORC_BO_RADIUS_MODE`, `ORC_BO_RADIUS_COVERAGE`, `ORC_BO_INIT_SELECTION`,
`ORC_BO_DATA_CSV`, `ORC_BO_GRID_POLISH`, `ORC_BO_RECUPERATOR`). Always load configuration via
`orc_bo.config.load_config()`.

---

## Testing & Validation

```bash
python -m pytest -q                  # 112 tests (nested + joint, ORC + membrane, REFPROP auto-skips if absent)
python scripts/validate_chys.py      # Check (A): cycle fidelity vs Chys et al. (2012) Table 4
```

- `tests/golden/golden_values.json` pins HEOS ORC outputs.
- `tests/test_paper_fidelity.py` verifies Chys et al. (2012) Table 4 fidelity (mean $|\Delta\eta|
  \approx 0.11\text{ pp}$).
- `ORCConfig.use_recuperator` is **deprecated** (`False` by default) and retained solely for
  `scripts/validate_chys.py`, since Chys et al. Table 4 is a recuperated cycle.
