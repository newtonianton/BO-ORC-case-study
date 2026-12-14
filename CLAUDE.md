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

## 1. Three Experimental Tiers in One Package (`ORC_BO_TIER`)

All three tiers live in the unified root `orc_bo/` package and are selected via
`ORC_BO_TIER=joint|nested|nested_polish` or `--tier {joint,nested,nested_polish}` (which sets
`BOConfig.architecture` and `BOConfig.grid_polish` via `apply_tier`; legacy
`ORC_BO_ARCHITECTURE=nested|joint` overrides remain supported):

| | `joint` | `nested` | `nested_polish` |
|---|---|---|---|
| `architecture` / `grid_polish` | `joint` / `False` | `nested` / `False` | `nested` / `True` |
| outer search | chemicals **+** operating point `u`, `[0,1]^(feat_dim+op_dim)` | chemicals only, `[0,1]^feat_dim` | chemicals only, `[0,1]^feat_dim` |
| process variables | outer search dimensions, re-optimized after chemical resolves | raw inner SCBO per chemical | inner SCBO + black-box numerical grid polish (2-D ORC, 3-D membrane) |
| simulations / eval | **1** | inner SCBO only | inner SCBO + coarse-to-fine grid |
| recorded `eta` | objective **at the sampled operating point** | chemical's SCBO-optimized objective | chemical's polished objective |
| evaluated chemicals | **revisitable** at new operating points (only unrealizable retired) | excluded from re-selection | excluded from re-selection |
| GPR2 training set | **all evaluations (failures included)** — never revert | valid evaluations only | valid evaluations only |
| typical HPC budget | 400 evals (20,000 units) | 100 evals (5,000 units) | 100 evals (5,000 units) |

⚠ **Never compare or pool $\eta$ across `joint` and `nested`/`nested_polish`**, or across
recuperator ON (all pre-2026-09-18 ORC trees) vs. recuperator OFF. Every `summary.txt` header
records the tier (`joint`, `nested`, or `nested_polish`) and full resolved config.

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

- **Membrane inner polish (`nested_polish`)**: `systems/membrane.py::_grid_polish_module` uses a
  **pure black-box numerical 3-D coarse-to-fine grid polish** calling only `simulator.simulate`
  (no closed-form analytical shortcuts, so optimization algorithms are assessed fairly, symmetric
  with ORC's 2-D `_grid_polish`). Use `TIER=nested` to isolate raw SCBO and `TIER=nested_polish`
  to assess SCBO + numerical grid polish.
- **3-Tier HPC campaigns**: Run all three tiers (`TIER=joint`, `TIER=nested`, `TIER=nested_polish`)
  across both case studies (`scripts/hpc/campaign.pbs` for ORC, `scripts/hpc/membrane.pbs` for
  membrane) on the post-fix unified codebase. Existing `bench/joint_campaign` predates `eff2723`
  and the post-cleanup bug fixes, and no full `membrane` `joint` or `nested_polish` HPC campaign
  exists yet.
- **Windows `venv/` in OneDrive**: `venv/` inside OneDrive triggers Files On-Demand reparse
  points; consider relocating the local venv outside OneDrive (e.g., `C:\venvs\orc_bo`).
