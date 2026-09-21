# orc_bo — Bayesian optimization for ORC working fluids

Constrained Bayesian optimization for selecting Organic Rankine Cycle (ORC) working
fluids — both **pure fluids** and **binary mixtures** — to maximize cycle thermal
efficiency subject to pressure and pinch constraints.

The optimizer searches a relaxed one-hot fluid space. Continuous suggestions are *snapped*
to a concrete fluid: to the nearest vertex (a pure fluid) or to a point on an edge between
two vertices (a binary mixture, with its mole fraction set by the projection).

---

## Two architectures, side by side

The runnable code exists twice, as two sibling trees that differ only in **how the process
variables (evaporating and condensing pressure) are handled**:

| | `nested/` | `joint/` |
|---|---|---|
| outer search | chemicals only | chemicals **and** process variables |
| process variables | solved per chemical by an inner SCBO (TuRBO) + grid polish | outer search dimensions |
| simulations per evaluation | ~386 | **1** |
| recorded `eta` | that chemical's *optimised* efficiency | efficiency **at the sampled operating point** |
| default budget | 100 evaluations (5 000 units) | 400 evaluations (20 000 units) |

⚠ **Efficiencies are not comparable across the two trees.** A joint evaluation buys one
simulation where a nested evaluation bought a whole inner optimisation, so joint η is
materially lower by construction. That is the point of the comparison, not a regression.
Every `summary.txt` declares which architecture produced it.

Each tree is self-contained (`orc_bo/`, `benchmarks/`, `scripts/`, `tests/`, its own
`pyproject.toml` and its own copy of `orc_bo/data/`). `bench/`, `viz/` and `docs/` are shared
at the repo root. `orc_bo` is not pip-installed, so imports resolve from the working
directory — you select a variant by changing into it:

```bash
cd nested && ../venv/Scripts/python.exe -m pytest
cd joint  && ../venv/Scripts/python.exe -m benchmarks.run_benchmark ... --outdir ../bench/<name>
```

The viz suite is shared and reads `ORC_BO_VARIANT` (default `nested`) to decide which tree to
import from. On the HPC, each tree's `.pbs` launchers default to their own variant and accept
`qsub -v VARIANT=joint`.

The module map below describes `nested/orc_bo/`; `joint/orc_bo/` is identical except that the
pipelines call `System.evaluate` (one simulation at a given operating point) instead of
`System.inner_optimize`. `scbo.py` is retained there but no pipeline imports it — it still
backs `scripts/validate_chys.py` and the SCBO tests.

---

## Architecture

The package is a small core of single-responsibility modules with two pipelines on top.
Data flows: **config → thermo/geometry → orc_model → scbo → pipelines**.

```
orc_bo/
  config.py          Frozen dataclasses for all constants (ORC, BO, mixture, two-stage,
                     thermo, paths). Loads defaults, an optional TOML file, and env overrides.
  logging_setup.py   configure_logging(); modules log via logging, never print.
  thermo.py          The ONLY module that calls CoolProp/REFPROP. Pure & mixture
                     properties, isentropic enthalpy. Mixtures are REFPROP-only; a pair
                     REFPROP cannot evaluate raises and the pipelines skip it.
  geometry.py        snap_to_vertex (pure), snap_to_mixture (edge), composition snapping,
                     canonical keys.
  orc_model.py       ORCSimulator: one ORC evaluation -> (eta, sink_pinch, source_pinch),
                     using saturation-temperature pinch logic (handles mixture glide).
  constraints.py     ORC SCBO constraints + MixtureConstraintManager (composition,
                     miscibility, property ranges, weighted GWP/ODP/cost).
  scbo.py            SCBO/TuRBO trust-region constrained optimization of operating
                     conditions for a fixed fluid.
  targeting.py       Two-stage stage-1 blocks: PropNormalizer, target GP, variational GP
                     classifier (GPC), maximin space-filling.
  seeding.py         Reproducible seed derivation from PYTHONHASHSEED / JOBACK_SEED.
  cli.py             python -m orc_bo.cli onestage|twostage ...
  pipelines/
    common.py        Fluid loading, candidate realization, incremental result writing.
    onestage.py      One-stage qEI BO directly in one-hot space (pure or mixture).
    twostage.py      Two-stage property targeting -> GPC space-filling -> SCBO -> cEI.
  data/Joback_Refrigerants.csv

benchmarks/
  run_benchmark.py     Multi-seed, parallel runner (pure/mixture x onestage/twostage),
                       with an optional hyperparameter sweep.
  aggregate_results.py Per-seed best-efficiency stats (mean, std, bootstrap CI) -> CSV/LaTeX.

tests/                 pytest suite; REFPROP-only tests auto-skip when REFPROP is absent.
```

### How the modules interact

1. `config.load_config()` produces an `AppConfig` bundle.
2. A pipeline loads fluids (`pipelines.common.load_fluids`) and builds the one-hot basis.
3. BO proposes a continuous point; `geometry` snaps it to a pure fluid or mixture.
4. `pipelines.common.realize_candidate` turns the selection into a working-fluid string and
   its critical properties via `thermo`.
5. `scbo.optimize_operating_conditions_robust` runs the inner TuRBO loop, calling
   `orc_model.ORCSimulator.simulate` for each operating point.
6. Results are written incrementally; `benchmarks/aggregate_results.py` summarizes them.

---

## Installation

```bash
python -m venv venv
venv/Scripts/python -m pip install -r requirements.txt        # Windows
# source venv/bin/activate && pip install -r requirements.txt # Unix
```

* **Pure-fluid** optimization works with the CoolProp **HEOS** backend (no extra license).
* **Mixture** optimization requires **REFPROP** (a licensed product reachable by CoolProp).
  A mixture pair REFPROP cannot evaluate raises during the property screen and the
  pipelines skip it; there is no analytic mixing-rule fallback.

Select the backend with `--backend {HEOS,REFPROP}` or the `ORC_BO_BACKEND` env variable.

### Dataset format

`data/Joback_Refrigerants.csv` carries two names per fluid because HEOS and REFPROP do not
share a naming convention:

* `fluid` — the display / CoolProp-**HEOS** name (e.g. `Dichloroethane`, `n-Butane`). Used
  for labels and pure-fluid critical properties.
* `REFPROP_STANDARD` — the **REFPROP** name (e.g. `R150`, `BUTANE`). Used when building the
  mixture string handed to REFPROP. If this column is blank for a row, the display name is
  reused (CoolProp resolves many display names to REFPROP fluids on its own).

Only fluids REFPROP can model as mixture components belong here; pseudo-pure fluids such as
SES36 (HEOS-only) are excluded so mixtures stay REFPROP-consistent.

---

## Usage

Both pipelines share the same flags: `--mode {pure,mixture}`, `--n-init`, `--scbo-budget`,
`--outdir`, `--backend`, `--csv`, `--config`, `--log-level`. The seed comes from
`PYTHONHASHSEED`, so runs are reproducible.

> **Run these from inside a variant directory** (`cd nested` or `cd joint`) — that is what
> selects the architecture. Results paths shown as `bench/...` become `../bench/...` from
> there, so both variants write into the one shared results tree at the repo root.

### Pure fluids

Snap to one-hot vertices; each candidate is a single fluid. Runs on the HEOS backend, so no
REFPROP is required.

```bash
# One-stage, pure fluids
PYTHONHASHSEED=0 python -m orc_bo.cli onestage \
    --mode pure --backend HEOS \
    --n-init 3 --scbo-budget 10 \
    --outdir runs/pure_onestage
```

Outputs (under `runs/pure_onestage/seed_000/`):

| file | contents |
|------|----------|
| `scbo_results.csv` | one row per evaluation: phase, fluid, Tc, Pc, eta, pressures |
| `sequence.csv`     | order of evaluation |
| `summary.txt`      | list of evaluated fluids |

Both pipelines tag every evaluation with a standardized `phase`: **`INIT`** for the initial
batch (before surrogate-guided search) and **`OPT`** for the surrogate-guided optimization
loop. The two-stage pipeline additionally emits `TARGET` log lines during property-space
targeting (Steps 1–6), which produce no result rows. Logs read `[PHASE order] fluid: eta=…`.

### Mixture fluids

Snap to edges between vertices; each candidate is a binary mixture with a mole fraction.
Use the REFPROP backend for accurate mixture thermodynamics.

```bash
# One-stage, binary mixtures (REFPROP backend)
PYTHONHASHSEED=0 python -m orc_bo.cli onestage \
    --mode mixture --backend REFPROP \
    --n-init 3 --scbo-budget 10 \
    --outdir runs/mixture_onestage

# Two-stage property targeting (mixtures)
PYTHONHASHSEED=0 python -m orc_bo.cli twostage \
    --mode mixture --backend REFPROP \
    --n-init 5 --scbo-budget 3 \
    --outdir runs/mixture_twostage
```

#### Two-stage pipeline steps

The two-stage pipeline runs an 8-step procedure. The numbering is inherited from the
original algorithm's flowchart; in the current code Steps 1–5 happen up front as one
setup/targeting block and only **Steps 6–8 produce output**. These are logged (and, for
Steps 7–8, tagged in the `phase` column) with the standardized labels **`TARGET`** (Step 6),
**`INIT`** (Step 7), and **`OPT`** (Step 8) — the same `INIT`/`OPT` labels the one-stage
pipeline uses, so the two pipelines' result files are directly comparable.
It uses three precise notions of "feasibility" (see the `twostage.py` glossary):
**reachability** (a property target is near a realizable fluid), **validity** (a fluid has a
constraint-feasible operating point), and **constraint feasibility** (a specific
`(p_evap, p_cond)` satisfies the pressure/pinch constraints).

**Stage 1 — Targeting (Steps 1–6):** find realizable mixtures near desirable `(Tc, Pc)` regions.

1. **Initial sampling** — draw `n_init` Latin-hypercube points in one-hot fluid space and
   snap each to a binary mixture.
2. **Property evaluation** — compute `(Tc, Pc)` for each initial mixture with REFPROP
   (pairs REFPROP cannot evaluate are skipped) and fit the property normalizer.
3. **Initial targets** — draw `n_property_targets` Latin-hypercube points as goals over the
   observed `(Tc, Pc)` range. Optionally (`use_tc_band=True`, **off by default**) restrict the
   `Tc` axis to the **operable band** `[tc_min_k or source, tc_max_k or source+200 K]`, which
   keeps targets on fluids that can run the cycle (excludes e.g. 700 K siloxanes) but injects a
   domain prior the one-stage pipeline does not receive — so it is disabled for a budget-matched,
   prior-free comparison.
4. **Targeting** — for each unmet target, a GP over one-hot space proposes a mixture that
   moves toward it (qLogEI); realize it and record its properties (`run_targeting`), up to
   `target_budget` tries per target.
5. **Reachability labelling** — `success_mask` marks which targets have a realized fluid
   within `radius_norm` (i.e. *reached*).
6. **GPC space-filling** *(phase `TARGET`)* — while fewer than `required_valid_init` targets are
   reached: train the **reachability** GPC, propose new targets (over the same `Tc` range as
   Step 3) in regions it predicts reachable (`greedy_maximin`), and re-run targeting. Stops
   when enough targets are reached or `gpc_max_rounds` is hit. `required_valid_init` also caps
   the Step-7 batch; set it equal to `n_init` to match the one-stage pipeline's initial budget.

**Stage 2 — Realization & exploitation (Steps 7–8):** turn reached mixtures into operable designs.

7. **SCBO realization** *(phase `INIT`)* — for each reached mixture, SCBO optimizes the operating
   pressures `(p_evap, p_cond)` subject to the constraints, returning efficiency (or the
   infeasible penalty). This is where **validity** is actually tested.
8. **cEI exploitation** *(phase `OPT`)* — a bounded loop proposing further mixtures, scored by
   **EI × reachability (`P_prop`) × validity (`P_sys`)**, SCBO-ing each and feeding the
   outcome back to retrain the validity GPC and the efficiency GP. Runs `--scbo-budget`
   proposals (falling back to `[twostage] system_budget`). Early stopping after
   `failure_allowance` consecutive invalid evaluations is **disabled by default**
   (`failure_allowance = 0`) so the full budget is spent; set it `> 0` to re-enable.

### Benchmarks

```bash
# 10 seeds of pure one-stage, 4 workers, then aggregate
python -m benchmarks.run_benchmark \
    --stages onestage --modes pure --backend HEOS \
    --seeds 10 --n-init 3 --scbo-budget 10 \
    --outdir bench/pure --workers 4

# Aggregate any results tree into a summary table (CSV + LaTeX)
python -m benchmarks.aggregate_results bench/pure --latex
```

A hyperparameter sweep adds extra config directories:

```bash
python -m benchmarks.run_benchmark --stages onestage --modes mixture \
    --seeds 20 --sweep-n-init 3,5 --sweep-budget 10,20 --outdir bench/sweep
```

### Configuration via TOML

Any constant can be overridden in a TOML file passed with `--config`:

```toml
[orc]
t_in_source_c = 150.0
turbine_eff = 0.65

[twostage]
required_valid_init = 5
radius_norm = 0.05
```

---

## Testing

Each variant carries its own suite; both must pass.

```bash
cd nested && ../venv/Scripts/python.exe -m pytest -q   # 90 tests
cd joint  && ../venv/Scripts/python.exe -m pytest -q   # 99: the same 90, plus
                                                       # tests/test_joint_architecture.py
```

The geometry, thermo, ORC-model (golden values), constraints, and targeting
tests run on any machine. Tests marked `@pytest.mark.refprop` exercise the REFPROP mixture
path and are skipped automatically when REFPROP is unavailable — run them on a
REFPROP-licensed machine to validate the mixture pipeline end-to-end.

The ORC golden values in `tests/golden/` were captured from the simulation via the HEOS
backend; `test_orc_model.py` asserts the refactored code reproduces them.

---

## Notes and scope

* The ORC model is a saturated subcritical cycle at a single operating point (no superheat),
  with source/sink conditions and efficiencies in `config.ORCConfig`.
* **The recuperator is deprecated** (2026-09-18). `ORCConfig.use_recuperator` defaults to
  `False`, every launcher in `scripts/` now exports `ORC_BO_RECUPERATOR=0`, and enabling it
  by either route raises a `DeprecationWarning` and adds a `recuperator:` note to the run's
  `summary.txt`. The code path (`ORCSimulator._recuperated_evap_inlet`, `dt_recup_k`) is
  **retained, not removed**, because `scripts/validate_chys.py` needs it: Chys et al. (2012)
  Table 4 is a recuperated cycle, so it is the only configuration in which the project's one
  external validation of the cycle model is like-for-like. Note the consequence — every bench
  tree written before this date ran the recuperator ON and reads ~1.2 pp higher, so its
  efficiencies are **not comparable** with runs made from here on.
* Mixture flammability/azeotropy are not modeled; `MixtureConstraintManager` offers
  composition, miscibility, property-range, and weighted GWP/ODP/cost screening for
  multi-criteria extensions (e.g. efficiency vs GWP).
* Visualization is intentionally out of scope for this package; the benchmark aggregator
  emits tables only.
