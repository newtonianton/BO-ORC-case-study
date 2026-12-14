# CLAUDE.md — Operational Context for `orc_bo`

Constrained Bayesian optimization comparing **one-stage** (direct BO over chemical representation)
against **two-stage** (cheap property screening → property-space inverse design) on two
process-design case studies: **ORC working fluids** (61 species, pure + binary mixtures,
CoolProp/REFPROP) and **gas-separation membranes** (160 polymers, Hammond et al. A.12 shaped
variant).

- Architecture overview & CLI usage: [`README.md`](README.md)
- Retained datasets & figure mapping: [`docs/DATA_CATALOG.md`](docs/DATA_CATALOG.md)
- Full campaign history, stats & diagnostics: [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)
- Membrane case-study formulation: [`docs/membrane_methodology.md`](docs/membrane_methodology.md)

This file records the **active invariants, configuration gotchas, and open items** not obvious
from reading the code alone.

---

## 1. Two Architectures in One Package (`ORC_BO_ARCHITECTURE`)

Both architectures live in the unified root `orc_bo/` package and are selected via
`BOConfig.architecture` (`ORC_BO_ARCHITECTURE=nested|joint`, or `--architecture {nested,joint}`,
default `"nested"`):

| | `nested` (default) | `joint` |
|---|---|---|
| outer search | chemicals only, `[0,1]^feat_dim` | chemicals **+** operating point `u`, `[0,1]^(feat_dim+op_dim)` |
| process variables | inner SCBO + grid polish per chemical | outer search dimensions, re-optimized after chemical resolves |
| simulations / eval | ~386 (ORC) | **1** |
| recorded `eta` | chemical's *optimized* objective | objective **at the sampled operating point** |
| evaluated chemicals | excluded from re-selection | **revisitable** at new operating points (only unrealizable retired) |
| GPR2 training set | valid evaluations only | **all evaluations (failures included)** — never revert |
| typical HPC budget | 100 evals (5,000 units) | 400 evals (20,000 units) |

⚠ **Never compare or pool $\eta$ across `nested` and `joint`**, or across recuperator ON (all
pre-2026-09-18 ORC trees) vs. recuperator OFF. Every `summary.txt` header records the
architecture and full resolved config.

---

## 2. Cost Model Invariants (pinned by `tests/test_cost_model.py` & `tests/test_joint_architecture.py`)

- **Resource pot** = `cost_budget * process_cost` (e.g., 100 × 50 = 5,000 units for nested;
  400 × 50 = 20,000 for joint). Both pipelines stop dynamically via `common.affords_simulation()`
  — never reintroduce a pre-computed evaluation count for two-stage.
- **One shared LHS pool (`common.initial_design`)**: both arms draw from one `n_screen_init`-size
  LHS pool so one-stage's `n_init` chemicals nest inside two-stage's screened pool. Never draw
  separate LHS pools (`random(20)` is not a prefix of `random(150)`). In `joint`, both arms also
  share `common.initial_operating_points()`.
- **Every distinct screened chemical is billed once** through `RunWriter`'s per-row `screens`
  delta plus end-of-run `flush_screens()` — **both** one-stage and two-stage pay.
- **Failed property screens are charged**, keyed on distinct chemical (`thermo._mark_screened`).
  A dead pair (`_FAILED_PAIRS`, keyed on `(backend, frozenset(pair))`) is blacklisted **only on
  `AbstractState` load failure**, never on a composition-specific `T_critical()` solver failure.
- **Terminology**: never write bare "screening". Use **property screen** for a lab-scale
  measurement (`lab_cost` / `screens` column) and **forward-screening proposal** for the
  deprecated `step8_proposal="screen"` strategy.

---

## 3. Critical Code & Modeling Gotchas

- **Always build config with `load_config()`**, never `AppConfig()` (which ignores `ORC_BO_*` env
  vars).
- **Code style in `orc_bo/`**: keep `orc_bo/**/*.py` uniformly free of comments and docstrings
  (tests, benchmarks, scripts, and `viz/` remain commented).
- **Recuperator is deprecated (`use_recuperator=False` default)**: retained *only* for
  `scripts/validate_chys.py` (Chys et al. 2012 Table 4 is recuperated). Enabling it raises
  `DeprecationWarning` and logs a `recuperator: DEPRECATED` summary note.
- **Carnot guard (`orc_model.py`)**: enforces both the global source/sink Carnot bound (~0.2954)
  and the **per-point local Carnot bound** (`1 - T_bub_cond / T_dew_evap`), which physically
  rejects corrupt REFPROP mixture flashes (e.g. `butene + HeavyWater` at ~24% over a 1.2 pressure
  ratio). For historical pre-guard ORC bench trees, `viz/style.py::ORC_ETA_CEIL` (default `0.135`,
  overridable via `ORC_BO_ETA_CEIL`) still masks those four legacy rows.
- **`step8_proposal` defaults to `"inverse"`** (the paper's method). `"screen"` is retained but
  deprecated and bills its Monte-Carlo screens through `RunWriter`.
- **`chem_representation="onehot"` must remain byte-identical** (`feature_matrix` returns exact
  `torch.eye`; `initial_design` snaps in fluid-index space regardless of representation).
  Regenerate `orc_bo/data/fluid_descriptors.csv` via `scripts/compute_descriptors.py` (needs
  RDKit from `requirements-dev.txt`), never hand-edit.
- **Mixtures are REFPROP-only** on ORC; pairs REFPROP cannot build raise and are skipped.
- **Plotting rules**: prefer best-so-far vs evaluation count or fixed-resource cost grids using
  an **unchanging seed set** across x (avoid survivorship dips/kicks). Palette: one-stage blue
  `#2a78d6`, two-stage aqua `#1baf7a` (`viz/style.py::STAGE_COLOR`).
- **Platform parity**: do not pair Windows local arms against Linux HPC arms (torch/BLAS drift).

---

## 4. Open Items

- **Membrane inner SCBO**: `membrane_v1` showed an arm-dependent inner-SCBO regret tail and
  cross-platform variance, though exact closed-form polish is intentionally **not** wired into
  `systems/membrane.py` so the inner optimization algorithm is assessed fairly without analytical
  shortcuts (the `scbo.py` Sobol-init state bug fix still improves SCBO directly).
- **Joint membrane spacing**: membrane in `joint` uses log scaling for `(A_m, delta)` and linear
  `dp` (measured 7.6% overall / 12.5% viable feasibility vs 0.5% for all-linear), and has not
  yet had a full HPC campaign run (`scripts/hpc/membrane.pbs -v ARCH=joint`).
- **Joint campaign re-run**: `bench/joint_campaign` predates `eff2723` and the post-cleanup bug
  fixes (including dynamic Step-8 `effective_radius`, `run_scbo` init-state seeding, and
  `run_targeting` retry counting); re-run with
  `qsub -J 1-200 -v ARCH=joint,N_SEEDS=50,OUTDIR=bench/joint_campaign_v2 scripts/hpc/campaign.pbs`.
- **Windows `venv/` in OneDrive**: `venv/` inside OneDrive triggers Files On-Demand reparse
  points; consider relocating the local venv outside OneDrive (e.g., `C:\venvs\orc_bo`).
