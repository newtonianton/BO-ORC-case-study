# Experiment & Analysis Log

Chronological record of the campaigns, algorithmic fixes, and diagnostic studies behind the
current codebase and paper claims. Current operational rules and invariants live in
[`CLAUDE.md`](../CLAUDE.md); the inventory of retained datasets lives in
[`docs/DATA_CATALOG.md`](DATA_CATALOG.md).

---

## 1. Early ORC Bug-Fix Arc (July 2026 — superseded trees in git history)

Between the early `prepinch` / `full2` / `full3` / `cost01` / `final*` / `overnight` /
`inverse50` runs and the August HPC campaigns, six major bugs/confounds were identified and
fixed:

1. **Full-profile pinch (`orc_model.py::_min_approach`)**: replaced endpoint pinch checks with
   minimum approach along the enthalpy profile including bubble/dew knots for zeotropic glide.
2. **Inner SCBO candidate-pool floor (`scbo.py`)**: restored `max(2000, 200 * dim)` (fixing a
   400-point cap at `dim=2` that had caused boundary-optimum bimodality in one-stage).
3. **Deterministic grid polish (`scbo.py::_grid_polish`)**: coarse `16x16` + two `9x9` local
   log-grid refinements, taking `max(SCBO, polish)`.
4. **Mixture orientation & uniform composition init (`geometry.py`, `common.py`)**: fixed
   equimolar collapse (`init_uniform_composition=True`), unlocking `Ethanol[0.90]&EthylBenzene[0.10]`
   at 13.30% (+1.2 pp over the old 12.09% ceiling).
5. **Step-8 default flipped to `inverse` (2026-07-31)**: `step8_proposal="screen"` (forward
   Monte-Carlo screening) was deprecated; `"inverse"` (the paper's method) became the default.
6. **Shared LHS pool & unified resource pot (2026-08-07)**: `bench/hpc_campaign` (50 seeds,
   2026-08-06) had a disjoint-init confound because `LatinHypercube.random(5)` is not a prefix
   of `.random(20)`. Replaced with `common.initial_design`, unified pot `cost_budget * process_cost`
   (5,000 units = 100 × 50), billing every distinct screened chemical once via `RunWriter`
   (including failed screens, with dead-pair blacklisting on load failures only), and
   `radius_norm=0.05` selected via `bench/radius_sweep` (8 seeds) to prevent candidate starvation.

---

## 2. Chys et al. (2012) Table 4 Validation

Implemented in `scripts/validate_chys.py` and pinned in `tests/test_paper_fidelity.py` against
`tests/data/chys2012_table4.csv` (11 pures + 8 binaries, recuperator ON, `dt_recup_k = 15 K`):

- **Check (A)** at Chys et al.'s operating points: mean $|\Delta\eta| = 0.108\text{ pp}$ over all
  16 evaluable points; 12/16 violate our pinch constraint under their heat-exchanger model; on
  the 4 pinch-comparable points, mean $|\Delta\eta| = 0.115\text{ pp}$ (worst $0.164\text{ pp}$).
- **Check (B)** constrained optima: 14/15 evaluated Table 4 fluids agree within 0.1 pp (Hexane
  matches 10.77% to 0.002 pp); R245fa-Pentane sits $-0.544\text{ pp}$ because Chys's point
  violates our pinch by 8.35 K.
- Note on methodology: Chys et al. Appendix B used GRG (not BO) with per-fluid inner pressure
  optimisation and composition folded into that solve. Thus `nested` is structurally closest to
  their cycle evaluation and `joint` is the furthest departure.

---

## 3. Definitive Nested Campaigns (August 2026 — retained in `bench/`)

All campaigns below ran on Imperial RCS HPC with the shared-LHS cost model (`cost_budget=100`,
`process_cost=50`, `lab_cost=0`, `n_screen_init=150`, `n_sim_init=10`, `n_init=20`, 50 seeds/arm;
ORC trees ran with recuperator ON).

### ORC `campaign_v2` & `repr_ablation` (2026-08-12)
- **`bench/campaign_v2` (one-hot)**: mixtures statistically **tied** (median 11.82% one-stage vs
  11.85% two-stage, two-stage wins 21/50, paired Wilcoxon $p = 0.30$); pures identical (~11.01%).
  Overturned the confounded `hpc_campaign` verdict.
- **`bench/repr_ablation/descriptor` (7 RDKit descriptors)**: ties one-stage (11.85%, $p=0.76$)
  and significantly **hurts two-stage mixtures** (11.57% vs 11.85%, 9/50 wins, $p=0.0003$).
- **Spurious HeavyWater artifact**: `cis-2-Butene[0.71]&HeavyWater[0.29]` produced 23.8–26.5% in
  4 rows across `campaign_v2`, `hard_library/cull20`, and `equal_init/cull20` (corrupt REFPROP
  estimated mixing rules at pressure ratio ~1.2). Masked at `ORC_ETA_CEIL = 0.135` in `viz/` for
  historical trees; now physically rejected at simulation time by the per-point local Carnot
  guard in `orc_bo/orc_model.py`.

### ORC `hard_library` (2026-08-14)
- `bench/hard_library/{cull10,cull20}` removed the top-10 / top-20 fluids (including
  Ethanol+EthylBenzene) to test lower density of good fluids.
- **Tie survives**: cull10 paired diff $-0.001\text{ pp}$ ($p=0.83$, 25/50); cull20 $-0.021\text{ pp}$
  ($p=0.38$). Two-stage's OPT gain grows with hardness ($+0.46 \to +0.65\text{ pp}$ vs one-stage
  $+0.25$), cancelled almost exactly by its maximin init deficit ($-0.23 \to -0.42\text{ pp}$).

### ORC `equal_init` (2026-08-17)
- `bench/equal_init/{full,cull10,cull20}` (`init_selection="nested"`, identical first-10 chemicals
  verified 50/50 across all libraries).
- **ORC tie is causally clean**: full $+0.044$ ($p=0.15$), cull10 $-0.005$ ($p=0.17$), cull20
  $+0.024$ ($p=0.81$). On ORC, 150 free screens do not pay even with identical starts.

### Membrane `membrane_v1` (2026-08-17) & `membrane_desc_local` (2026-09-11)
- Second case study via `System` seam: Hammond et al. (arXiv 2608.03045) Appendix A.12 shaped
  variant (`w_rec=1e3`, `min_flux=4e-5`), 160-polymer library with engineered blend-only optimum
  (exact closed-form optima: pure-best **1367.4** `p059`, blend-best **1562.0** `p030[0.48]&p086`,
  33% infeasible; earlier grid values 1361.5/1545.3 corrected 2026-09-11).
- **`bench/membrane_v1`**: **decisive two-stage win** at every checkpoint in both modes —
  mixture median 1480.1 vs 1369.8 (paired $+95.0$, $p=8\times10^{-8}$, 40/50; escapes pure
  ceiling in 48/50 vs 25/50); pure 1359.9 vs 1301.8 ($+58.2$, $p=2\times10^{-11}$, 43/50).
- **`bench/membrane_desc_local`** (10 local seeds, descriptor `(FFV, d_spacing)`): one-stage
  reaches median 1550 by eval 30, beating one-hot by $+190$ and two-stage by **$+69$**
  ($p=0.002$, 10/10), establishing the "perfect free descriptors" ceiling.
- **Inner-SCBO regret audit** (all 20,000 `membrane_v1` evals vs exact truth): median regret
  1.1%, but $>50\%$ regret tail on 12.4% of one-stage mixture vs 5.9% of two-stage evaluations,
  and non-reproducible across Linux vs Windows. Oracle re-analysis preserves verdicts (mixture
  $+74.2$, $p=7\times10^{-8}$). Before any membrane re-run, add a `max(SCBO, exact)` polish.

### Init-Size Sweep `init_sweep` (2026-08-20, 300 seeds)
- ORC one-stage at init 20/15/10 vs `campaign_v2` two-stage: final paired diff
  $-0.03 / +0.04 / +0.02\text{ pp}$ ($p=0.30/0.81/0.24$) — tie is invariant to init size.
- Membrane matched 15/15 init: two-stage still leads throughout — mixture $+76$ at eval 15
  ($p=2.5\times10^{-3}$), $+75$ at eval 100 ($p=1.7\times10^{-6}$, 41/50); pure $+59$
  ($p=4.5\times10^{-13}$, 48/50).

---

## 4. Mechanism & Deep-GP Diagnostics (August – September 2026)

- **Bottleneck sufficiency** (`viz/bottleneck_sufficiency.py`): property-twin gap median/p90 of
  range = ORC 2.2%/51% (glide chemistry missing from `(Tc, Pc)`) vs membrane 1.4%/26%.
- **Kernel alignment** (`viz/kernel_alignment.py`): property CKA vs one-hot CKA predicts campaign
  verdicts — ORC 0.02 vs 0.02 (tie), membrane 0.25 vs 0.08 (3.3×, win).
- **Layer audit** (`viz/layer_validation.py`, `viz/gpc1_robeson.py`): GPC1 recovers the Robeson
  band (88% grid agreement, TPR 98%, TNR 87%); GPR1 $r \approx 0.6\text{–}0.8$, GPR2 $r = 0.91$,
  all regression layers ~2× overconfident (~30% within $1\sigma$).
- **Supervised learning curves** (`viz/learning_curves.py`, 8 draws, 250 held-out blends):
  - In one-hot space nothing generalizes to unseen chemicals (flat GP and 2-layer latent DGP both
    worse than predicting the mean; DGP MLL collapses $-8 \to -21$). Only `ours: candidate
    screened` beats the mean on membrane (RMSE $385 \to 146$, MLL $-6.4$), while on ORC even true
    properties match the mean (RMSE 2.7 vs 2.6).
  - Over structural descriptors: membrane flat GP is near-exact (RMSE $188 \to 2.1$, MLL $-2.5$);
    ORC 7 RDKit descriptors still fail to beat the mean (2.9 vs 2.6).
- **Partially-observed DGP & latent shape** (`viz/learning_curves.py`, `viz/latent_shape.py`):
  supervising the hidden layer against measured properties with weight $\lambda$ cures DGP
  calibration collapse (MLL $-18.8 \to -7.45$ membrane, $-17.6 \to -2.44$ ORC); optimal $\lambda$
  is large (10–100, anchoring to measured properties), extra free latent dimensions hurt, and
  $\text{CKA}(\text{latent}, \text{performance})$ never exceeds true properties' own 0.18 (dipping
  non-monotonically at $\lambda = 1$).
- **Third membrane property ($\sigma$)** (`viz/property_dimension.py`): screening all 3 properties
  cuts candidate-screened RMSE at $N=80$ from 146 to **7.3** (MLL $-6.4 \to -2.9$, 20× better),
  approaching the descriptor ceiling (1.7), while recipe-only prediction remains at the mean.

---

## 5. Recuperator Deprecation & Joint Architecture (September 2026)

- **2026-09-18 (Recuperator deprecated)**: `ORCConfig.use_recuperator` now defaults to `False`
  (retained solely for `scripts/validate_chys.py`).
- **2026-09-21 (Joint architecture)**: searches `(chemicals, u)` in one BO loop where
  $u \in [0, 1]^{\text{op\_dim}}$ linearly interpolates each chemical's cached saturation-derived
  pressure window (feasible fraction 31.2–34.6% vs 0.2–1.2% for triple→critical). Optimal
  operating fractions correlate strongly with $T_c$ ($\text{corr}(u_1^*, T_c) = -0.966$,
  $\text{corr}(u_2^*, T_c) = -0.893$), which GPR2 over $(T_c, P_c, u)$ can exploit.
- **Key joint invariants**:
  - Novelty exclusion removed for evaluated chemicals (revisiting at new $u$ is required);
    unrealizable chemicals are retired (`unrealizable` set).
  - Screens count distinct chemicals ($\sum\text{screens} \le n_\text{evals}$).
  - Operating point $u$ is re-optimized with the snapped/realized chemical pinned.
  - GPR2 is fitted on **all** evaluations (failures included) — valid-only fitting caused 278/400
    exact duplicates; including failures raised feasibility 5.5% → 85% and best $\eta$
    9.261% → 9.980%.
  - Zero-variance GP guard (Sobol draw) and fail-closed degenerate boxes.
- **2026-09-21/22 (`bench/joint_campaign` & `eff2723` post-mortem)**: first 400-eval × 4-arm ×
  50-seed HPC campaign surfaced five issues fixed in `eff2723` (lazy reserve init until feasible,
  per-iteration re-scrambled Sobol grids, `effective_radius` pool-size scaling, retiring
  unrealizable pairs in one-stage, 24h walltime + resume guard in `campaign.pbs`). Note:
  `effective_radius` is currently computed once after Stage 1 rather than per Step-8 iteration
  (left unchanged during repository cleanup).
