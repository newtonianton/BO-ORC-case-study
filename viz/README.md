# Visualisation & Analysis Suite (`viz/`)

Plotting and diagnostic scripts for the ORC and membrane campaigns. Shared palette,
matplotlib defaults, and data loaders live in [`style.py`](style.py); repo-root and dataset
path helpers live in [`_variant.py`](_variant.py).

Run any script from the repository root, e.g.:

```bash
python viz/ablation_plots.py
```

Environment overrides read by `style.py`:
- `ORC_BO_BENCH` — default results root (defaults to `bench/campaign_v2`).
- `ORC_BO_ETA_CEIL` — artifact ceiling for historical pre-local-Carnot recuperated ORC trees
  (default `0.135`).

---

## Campaign & Ablation Plots

| Script | Data source(s) | Output(s) | What it shows |
|---|---|---|---|
| `ablation_plots.py` | `bench/campaign_v2`, `bench/repr_ablation/descriptor` | `figures/campaign_v2/campaign_v2_trajectory.png`, `figures/repr_ablation/representation_ablation.png` | One-stage vs two-stage ORC trajectories (shared init) and one-hot vs RDKit descriptor ablation. |
| `hard_library_plots.py` | `bench/campaign_v2`, `bench/hard_library/cull{10,20}` | `figures/hard_library/hard_library_trajectory.png` | Library-density ablation (full vs cull10 vs cull20 mixtures). |
| `equal_init_plots.py` | `bench/equal_init/{full,cull10,cull20}` | `figures/equal_init/equal_init_trajectory.png` | Equal-start causal control (both arms simulate identical first-10 chemicals). |
| `membrane_plots.py` | `bench/membrane_v1` | `figures/membrane_v1/membrane_trajectory.png` | Membrane case-study trajectories (pure and blend modes vs exact optima). |
| `cost_axis_plots.py` | `bench/campaign_v2`, `bench/membrane_v1` | `figures/analysis/cost_axis.png` | Best-so-far vs cumulative resource cost re-priced at screen prices 1, 2, 5 units (replaces the removed `ratio_sweep*.py` scripts). |
| `joint_campaign_plots.py` | `bench/joint_campaign` | `figures/joint_campaign/best_eta_vs_cost.png` | Joint-architecture campaign best-so-far efficiency vs resource spent (complete paired seeds). |

## Diagnostic & Deep-GP Analysis Scripts

| Script | Data source(s) | Output(s) | What it shows |
|---|---|---|---|
| `gpc1_robeson.py` | `orc_bo/data/polymer_library.csv`, `membrane_truth.py` | `figures/membrane_v1/gpc1_vs_robeson.png` | True reachable membrane region (Robeson band) vs Stage-1 GPC1 decision boundary. |
| `bottleneck_sufficiency.py` | `bench/campaign_v2`, `membrane_truth.py` | `figures/analysis/bottleneck_sufficiency.png` | Property-twin objective gap CDF (irreducible noise floor of 2-D property compression). |
| `kernel_alignment.py` | `bench/campaign_v2`, `membrane_truth.py` | `figures/analysis/kernel_alignment.png` | Centered kernel alignment (CKA) comparing property vs one-hot similarity rulers. |
| `layer_validation.py` | `bench/membrane_v1`, `membrane_truth.py` | `figures/analysis/layer_validation.png` | Layer-wise accuracy and calibration audit of GPR1 and GPR2 against exact membrane truth. |
| `learning_curves.py` | `bench/campaign_v2`, `membrane_truth.py` | `figures/analysis/learning_curves*.png`, `learning_curves.json` | Supervised RMSE / MLL learning curves: mean baseline, flat GP, latent/semi-supervised DGP, and two-stage stack (`--replot` redraws from cache). |
| `latent_shape.py` | `membrane_truth.py` | `figures/analysis/latent_shape.png` | Partially-observed DGP hidden layer geometry and CKA vs supervision weight $\lambda$. |
| `property_dimension.py` | `membrane_truth.py` | `figures/analysis/property_dimension.png` | 2-property vs 3-property (adding strength $\sigma$) membrane screening learning curves. |

## Shared Helpers

- `style.py` — colorblind-safe stage palette (`#2a78d6` blue one-stage, `#1baf7a` aqua two-stage), matplotlib defaults, `ORC_ETA_CEIL`, `load_runs`, `savefig`.
- `_variant.py` — puts repo root on `sys.path` and exports `REPO_ROOT` and `DATA_DIR`.
- `membrane_truth.py` — exact closed-form inner solver for the membrane A.12 problem (`exact_optimum`, `blend_sample`, `realizable_cloud`).
