# CLAUDE.md — project context for `orc_bo`

Constrained Bayesian optimization (SCBO/TuRBO) to select ORC working fluids (pure + binary
mixtures) maximizing cycle thermal efficiency η, comparing a **one-stage** pipeline (qEI directly
in a relaxed one-hot fluid space) against a **two-stage** pipeline (property screen → SCBO).
Validated against **Chys et al. (2012)**, *Potential of zeotropic mixtures as working fluids in
ORCs*, Energy 44:623–632 (source 150→135 °C, recuperator ON).

Architecture/setup live in `README.md`. This file records the operational knowledge, the two
campaigns that anchor the current results, the fixes between them, and the gotchas — the things
**not** derivable from the code.

---

## 0. THE FORK — `nested/` vs `joint/` (2026-09-21)

The runnable tree now exists **twice**. `git mv` put the original under `nested/`; `joint/` is a
copy in which the process variables became outer search dimensions. `bench/`, `viz/`, `docs/`,
`main.tex` and this file stay shared at the root. **Everything numbered below (§1–§8) describes
`nested/` unless it says otherwise** — every bench tree in §8 came from that architecture.

| | `nested/` | `joint/` |
|---|---|---|
| outer BO | chemicals only, `[0,1]^feat_dim` | chemicals **+** process variables, `[0,1]^(feat_dim+op_dim)` |
| process variables | inner SCBO + grid polish, per chemical | outer dimensions, re-optimised after the chemistry resolves |
| `simulate()` per evaluation | ~386 | **1** |
| recorded `eta` | `max_d η(X,d)` — that chemical's optimum | `η(X,d)` at the sampled point |
| budget | 100 evals (5 000 units) | **400 evals (20 000 units)** |

`orc_bo` is not pip-installed, so **imports resolve from the working directory** — `cd nested` or
`cd joint` selects the variant, with no import edits anywhere. Launchers default to their own
tree and take `qsub -v VARIANT=joint`; `--outdir` becomes `../bench/<name>`. The shared viz suite
picks a tree via `ORC_BO_VARIANT` (default `nested`) through `viz/_variant.py`.

⚠ **η is NOT comparable across the two trees**, by construction, and both `summary.txt` headers
now say which architecture wrote them. Joint will read materially lower: measured, 25 evaluations
spent entirely on `d` for a single *already-known* fluid still land 0.3–1.3 pp short of the grid
optimum nested reaches for free. In the joint loop those evaluations must also cover 61 chemical
dimensions, so that is an optimistic bound.

### What `d` is, and why the bounds are chemical-contingent

The BO searches `u ∈ [0,1]^op_dim`, a **fraction of that chemical's own usable window**, which
becomes a physical operating point only once the chemical is known. Resolution order — and the
reason there is no circularity — is: fit → maximise the acquisition (pure surrogate arithmetic,
no box needed) → snap/invert to a chemical → **then** build the box → map `u` → simulate once.

`op_bounds` is the **saturation-derived box** (`_derive_pressure_bounds`), interpolated
**linearly**. Both are revisions of the original specification, each forced by measurement:

| box / spacing | feasible fraction |
|---|---|
| triple→critical, log *(originally specified)* | **0.2 – 1.2 %** |
| triple→critical, conditional or linear | 0.2 – 1.2 % (linear erratic: 0.0 – 3.1 %) |
| saturation-derived, log (`nested`'s setting) | 20.7 – 23.5 % |
| **saturation-derived, linear** (`joint`) | **31.2 – 34.6 %** |

- Triple→critical fails because `p_triple` is microscopic — n-Pentane's box spans 7.6 orders of
  magnitude, isopentane's 10.6. At ~0.5 % feasible a 20-point init contains a feasible point with
  probability ≈ 9.5 %, so most seeds would fit the GP to a constant penalty.
- Linear beats log on the derived box on **three** independent tests: feasibility (+8–11 pp on
  pures, **+12–23 pp on mixtures**), surface roughness (−25 %), and a real qLogEI loop over `d`
  (wins 5/6 fluids, mean +1.00 pp, more feasible evaluations 6/6). Mechanism: `p_cond_lo` is set
  one `buf` (10 K) *below* the hard sink-pinch limit, so the bottom of the condenser range is
  infeasible by construction and log spacing crowds samples into exactly there.
- **A `(p_evap, ratio)` reparameterisation is not worth doing.** In log coordinates it is a shear,
  which preserves area: the naive version swaps a 50 % ordering-violation triangle for an
  identical 50 % sub-triple-pressure one. The conditional version does remove ordering violations
  but the freed area becomes sink-pinch violation (33 % → 49 %), netting **+0.6 pp**.
- **A chemical-independent temperature box was tested and rejected.** The derived pressure box is
  just the image of a fixed temperature box (dew at 15/140 °C, bubble at 25/65 °C) under each
  fluid's saturation curve, so parameterising `d` in temperature would give identical semantics
  for every fluid. It costs **−6 to −21 pp** feasibility on every fluid tested (uniform-in-T maps
  to a roughly log-like distribution in pressure) and buys only ~3 pp of relative cross-chemical
  RMSE reduction. Not a good trade.

### The `u` geometry, and the thing that may be the whole result

`u`'s physical meaning varies enormously: evaporator spans run **14.9× (R40) to 393 000×
(MethylLinolenate)**, median 55×. Against one shared GP lengthscale. It survives anyway —
leave-one-fluid-out over 8 fluids × 40 points, one-hot chemistry, **beats predict-the-mean on
8/8** held-out fluids (RMSE 0.0399 vs 0.0536).

⚠ **Optimal fractions are almost perfectly predicted by Tc.** Over 20 fluids stratified by Tc:
`u₁*` spans 0.32–0.74 and `u₂*` 0.11–0.42, with **corr(u₁\*, Tc) = −0.966** and
**corr(u₂\*, Tc) = −0.893** (against Pc: −0.06, +0.25). R142b (Tc 137 °C) wants `u₁*` = 0.737;
MethylPalmitate (482 °C) wants 0.316.

In (Tc, u₁) space the optimum is close to a straight ridge, which **GPR2 — indexed on exactly
those coordinates — can learn from very few points, and one-stage's one-hot structurally cannot**
(every fluid sits √2 from every other, so its GP can only learn a global average fraction).
This is the *opposite* of nested's finding: there the inner SCBO solved `d` exactly per fluid, so
Tc→fraction knowledge was worth nothing, consistent with `bench/equal_init` showing the 150 free
screens do not pay on ORC. **The joint reframing restores an information advantage that the
nested architecture destroyed. Expect the ORC tie to break in two-stage's favour** — that
prediction is itself the reason to run this.

### Things that changed meaning in `joint/`

- **The novelty exclusion is GONE in both arms.** A chemical evaluated once was evaluated at ONE
  operating point; with optimal fractions spanning 0.32–0.74, "already simulated" does not mean
  "understood". Keeping the exclusion would strand every chemical at its first operating point and
  exhaust the library in `|library|` evaluations. Pinned by
  `test_a_chemical_may_be_revisited_at_a_different_operating_point`. **Side effect: two-stage's
  candidate-starvation stop is gone** — the smoke seed spends its whole pot instead of halting on
  "no novel candidate" at 41–47 of 50 (§4).
- **Screens count DISTINCT chemicals, not evaluations.** A revisit buys no new property knowledge,
  so `sum(screens) == distinct chemicals ≤ n_evals`. The old `== n_evals` invariant is dead.
- **The operating point is re-optimised after the chemistry resolves**, rather than carried
  forward from the proposal. One-stage re-maximises the acquisition with the chemical block pinned
  to the snapped fluid; two-stage re-maximises validity × EI with Y pinned to the chemical's
  *actual measured* properties. This is free (surrogate arithmetic, no simulations) and removes
  snap drift and target-vs-realised drift. It is a **no-op when targeting hits exactly**, so it
  only ever corrects. Do **not** instead simulate two operating points per proposal — that costs a
  full `process_cost` to buy one extra sample.
- **One-stage's property screen buys something different now.** §7 says it pays because
  "determining a chemical's properties is a prerequisite for simulating it" — under joint,
  simulating needs only the fluid string. What the screen actually buys is the **saturation-curve
  data the pressure window needs**. There is no property-free route: any parameterisation needs
  either the saturation curve or the critical/triple points, and the one genuinely property-free
  option (a global box shared by all fluids) is catastrophic. Keep `realize_candidate`'s lookup:
  the critical/triple values are load-bearing for **8 % of the library** — `p_evap_hi` raises for
  **R142b (Tc 137.1 °C)** and **R236EA (139.3 °C)**, the only fluids whose critical temperature is
  below the 140 °C evaporator ceiling (supercritical there, so `p_crit` *is* the right ceiling),
  and `p_evap_lo`/`p_cond_lo` clamp for **D4** and **MethylPalmitate**, solid at 15/25 °C.
- **`validate_chys.py` check (B) no longer reads a bench tree** in `joint/`. A joint campaign's
  `eta` is the objective at a *sampled* operating point, so scraping it would compare Chys's
  optimum against our un-optimised sample and indict the cycle model for a property of the search.
  It now calls the retained `optimize_operating_conditions_robust` directly, with the recuperator
  ON to match Table 4. Check (A) is untouched (mean |Δη| = 0.108 pp over 16 points, unchanged).
- **The nested optimiser is retained but unwired.** `scbo.optimize_operating_conditions*`,
  `_grid_polish`, `run_scbo` and `membrane.optimize_module*` all still exist in `joint/`; nothing
  in `joint/orc_bo/pipelines/` imports them. They back check (B), `test_scbo.py` and
  `test_membrane.py`'s Hammond fidelity assertions.
- ⚠ **GPR2 is fitted on ALL evaluated points, failures included — do not revert this to
  nested's valid-only rule.** In nested, GPR2 modelled η over *property* space, where an
  infeasible chemical has no meaningful η and GPC2 handled validity; fitting only valid points
  was correct. Under joint, feasibility is a function of the **operating point you chose**, so a
  failed point is a real measurement of the surface GPR2 models. Excluding them leaves expected
  improvement high at points already measured, and the loop re-proposes them forever.
  Measured on a completed 400-evaluation `twostage_pure` run: **278 of 400 evaluations were
  exact duplicate `(chemical, p_evap, p_cond)` triples** (122 distinct), against one-stage's
  **400/400 distinct, zero duplicates** — one-stage's GP always saw penalties, so its EI
  collapsed at anything sampled. The simulator is deterministic (0 duplicates returned a
  different η), so every repeat bought nothing at a full `process_cost`. After the fix:
  **0 duplicates, feasible fraction 5.5 % → 85 %** (matching one-stage's 83–88 %), best η
  9.261 % → 9.980 % in a fifth the budget. Pinned by
  `test_gpr2_is_fitted_on_failed_evaluations_too`.
  ⚠ **A novelty list over operating points is the wrong fix** and was rejected. Exact matching
  is useless — the next-best point on a 2048-point Sobol grid is its neighbour. A radius
  suppresses duplicates and legitimate local refinement with one hand-set threshold: **68 % of
  two-stage's evaluations sit within 0.05 of its own optimum**, so a radius-0.05 filter would
  gut convergence along with the waste (and caps any chemical at ~1/(π·0.05²) ≈ 127 points).
  This project already carries one such knob, `radius_norm`, which needed its own sweep.
- **Concentration on one chemical is NOT a bug** — it is what the joint architecture should do,
  since a chemical is a 2-D operating-point subspace rather than a point. Both arms do it to the
  same degree and both land on the chemical that yields their best result: one-stage put
  **279/400 evaluations on n-Octane** (its best, 9.713 %), two-stage **315/400 on
  MethylLinolenate** (its best, 9.261 %), visiting 20 and 23 of 61 fluids respectively. With
  only 61 pure fluids there is little chemical space to explore; the mixture arms visited
  225–259 distinct chemicals because that space is effectively continuous. Judge two-stage on
  **distinct operating points per chemical**, never on how concentrated it is.
- **Boxes are cached per chemical** and every bound fallback is counted and reported in
  `summary.txt` (`pressure box: ...`). Watch the **degenerate** count specifically: a degenerate
  fallback restores the 0.2 %-feasible triple→critical box for that chemical and would quietly
  cripple it. Measured 0/61 on pures and 0/6 on the mixtures tested.

### Dead runs: measured, and why they are rare (2026-09-21)

**~37 % of random mixture draws are infeasible at EVERY operating point** — measured over 59
chemicals drawn exactly as `initial_design` draws them. Pure: **0 %**. This is a property of the
library, not of the architecture, and the nested campaigns agree almost exactly: their INIT
feasible fraction for mixtures is **60.8 % (hpc_campaign) / 66.7 % (campaign_v2) / 65.0 %
(equal_init)** against the 63 % viable measured here, and 100 % for pure against 0 % hopeless.

The discriminator is `p_evap_hi`, the dew pressure at 140 °C: every viable draw reached ≥ 0.96 bar,
every hopeless one capped at ≤ 0.39 bar — too involatile to run this source at all. A hopeless
chemical costs **one evaluation in both architectures**; the difference is that nested's
evaluation is *conclusive* (it searched the whole box) while joint's is *ambiguous* (one miss
cannot separate "bad chemical" from "bad operating point").

That ambiguity is the only thing joint makes worse, and it is small at the campaign's settings:

| P(no feasible INIT), mixture | nested | joint |
|---|---|---|
| `n_init = 20` (the campaign) | ~0.37²⁰ ≈ 10⁻⁹ | **0.8 %** |
| `n_init = 8` | ~10⁻⁴ | 13.7 % |

Nested never hit one: **0/50 seeds in all three campaigns**. Do **not** generalise from a small
smoke — the `n_init = 8` smoke that surfaced this drew 5/8 hopeless and died, which is a 1-in-7
event at that setting and a 1-in-125 event at `n_init = 20`. Giving each init chemical 2–3
operating points would take 0.8 % to 0 % at a cost of ~40 evaluations per seed (10 % of budget);
that trade was considered and **rejected**.

Two cheap fixes were taken instead, neither of which costs budget or changes which chemicals are
drawn (so joint's pool stays identical to nested's):

1. **Zero-variance guard** (`onestage.py`). If every evaluation so far returned the same value the
   GP has no variance, the acquisition is flat, and its argmax **saturates coordinates at the box
   corners** — which makes `snap_to_mixture` return exactly `x1 = 0.5` every time and collapses
   the run into one repeated proposal. Measured: **5/5 equimolar snaps** on an all-penalty init
   versus 1/5 with a single feasible point. The guard draws a Sobol point instead. Re-running the
   seed that died: 0/20 feasible → **2/20, best η 7.73 %**. Pinned by
   `test_a_zero_variance_gp_draws_sobol_instead_of_a_flat_acquisition`.
   ⚠ This is why test stubs for `_evaluate` must **vary** — a constant stub silently routes
   proposals through Sobol and tests the wrong path.
2. **Degenerate boxes fail closed** (`systems/orc.py`). When both ends of a variable fall back to
   `[p_triple, p_crit]` the box is the ~0.2 %-feasible one; `op_bounds` now returns `None` and
   `evaluate` returns the penalty **without simulating**. The chemical is still drawn and still
   charged. Two-stage needs no guard: its proposal score always includes GPC1, which is trained on
   reachability labels rather than η and so never loses variance.

### Chys et al. did not use BO at all

Appendix B, p. 9: *"Optimizations were performed with the generalized reduced gradient method
[Lasdon et al. 1978] with a convergence tolerance fixed at 10⁻⁴. Multidimensional functions were
plotted to ascertain that the calculated maxima are global."* They **did** run a per-fluid inner
optimisation over the process variables, and folded **composition into that same solve**, while
never searching chemical identity (a curated list of 11 pures + 8 binaries + ternaries). So
**`nested/` is the architecture structurally faithful to their method and `joint/` is the furthest
departure from it** — deliberate, since Chys is the validation reference for the *cycle model*,
not for the search methodology, but say so in the write-up rather than letting a reviewer find it.

### Still open in `joint/`

- The smoke run must report, per arm: budget lost to `p_cond >= p_evap` and to each pinch
  violation, the per-bound fallback rate, **two-stage's real per-iteration cost** (it retrains both
  classifiers and runs a 61-dim targeting acquisition per proposal — CLAUDE.md already records
  membrane two-stage needing >6 h for this), and a log-vs-linear A/B under the real 63-dim search
  rather than the per-fluid `d`-only proxy the spacing was chosen on.
- Membrane keeps its **global product box and its existing log scaling** for area and thickness —
  untested territory; only the ORC spacing was measured.
- `viz` masks (`ETA_CEIL = 0.135`, five bare literals per §7) assume nested's η distribution.
  Parameterise before plotting joint results.

---

## 1. How to run a campaign

```bash
# venv python: ./venv/Scripts/python.exe   (Windows; REFPROP backend)
python -m benchmarks.run_benchmark \
  --stages onestage,twostage --modes pure,mixture \
  --backend REFPROP --seeds 20 --n-init 5 --workers 6 --outdir bench/<name>
```

- **`cost_budget` is the number of SCBO evaluations per run**, set via `ORC_BO_COST_BUDGET`
  (NOT `--scbo-budget`, which is the *inner* Thompson-sampling iteration count for one fluid).
- Key env vars (read by `config.load_config()`): `ORC_BO_COST_BUDGET`,
  `ORC_BO_LAB_COST`, `ORC_BO_PROCESS_COST`, `ORC_BO_GRID_POLISH`, `ORC_BO_STEP8_PROPOSAL`,
  `ORC_BO_VALIDITY_PRIOR`, `ORC_BO_BENCH` (viz data root). `ORC_BO_RECUPERATOR` still exists but
  is **deprecated** — see §7.
- **Resumable launcher:** `scripts/run_inverse50.sh` (in-repo; the old `scratchpad/run_overnight.sh`
  was lost when the scratchpad was wiped — keep launchers in `scripts/`, not the scratchpad). A
  seed counts as complete iff its `summary.txt` contains `n_loop_screens` (written at run end), so
  a crash (e.g. a Windows Update restart — killed the first overnight run at 03:23) costs only
  in-flight seeds; just re-run it. Crashed partials are overwritten cleanly (`RunWriter` opens "w").
- **Cost:** ~57 ms/`simulate()`, **~386 `simulate()` calls per fluid** (dominated by the grid
  polish), so budget 50 ≈ ~19 k sims/run; 80 units on 6 workers ≈ one overnight.
- Each seed dir has `scbo_results.csv` (`phase,order,…,eta,p_evap_bar,p_cond_bar,cost`),
  `sequence.csv`, and `summary.txt` (full config header + `# n_lab_screens: L` + sim counts).

---

## 2. The cost model — READ THIS (source of most confusion)

`cost_budget` = a **count of process-scale evaluations (SCBO runs)**, *not* a lab-unit budget.
Total resource = `cost_budget × process_cost` lab-units (`config.py:123-130`).

- **one-stage** spends it all on SCBO: `round(cost_budget)` evals (no screening).
- **two-stage** pays a screening bill first: `round(cost_budget − lab_cost·L / process_cost)`
  evals, where `L` = number of property screens (`n_lab_screens` in `summary.txt`).

**Consequence — two experimental framings that give different answers:**

| framing | what's fixed | ratio's effect | how we get it |
|---|---|---|---|
| **fixed eval-count** (all campaigns) | every arm does N evals | pure **accounting** — ratio only relabels the cost axis; same search, same η | the runs as-is |
| **fixed resource budget** | every arm spends B lab-units | **real** — cheaper `process_cost` ⇒ more evals ⇒ higher η; ratio can flip the winner | **re-cost** one long free-screening trajectory (cost never changes the search, so a ratio's k evals are just the first k of the same run) |

The campaigns used the **fixed eval-count** framing, which is why cost-vs-η plots show
"truncation" (each arm ends at `n_evals × process_cost`, then best-so-far holds flat — *not*
convergence). The fixed-budget framing is the meaningful one for the cost trade-off.

---

## 3. The fixes (between the pre-fix and post-fix campaigns)

Four changes. The first is model-correctness (shifts absolute η for **both** pipelines); the
middle two fixed the inner SCBO's **boundary-optimum bimodality** (which had stranded one-stage
low); the last is cost accounting.

1. **Full-profile pinch** — `orc_model.py::_min_approach`. Samples the minimum temperature
   approach *along* each heat exchanger (incl. bubble/dew "knots" for mixture glide) instead of
   the over-conservative endpoint check (bubble vs source-outlet). Removed a spurious
   over-constraint that rejected feasible operating points.
2. **Candidate-pool floor** — `scbo.py:355`
   `n_cand = min(bo.n_candidates, max(2000, 200 * dim))`. A mis-port had dropped the
   `max(2000, ·)` floor, turning `200*dim` into a **cap of 400** at dim=2 — 5× under reference,
   the root cause of the bimodality. A/B: pool 400 splits isopentane+hexane **9.9 / 11.6 %**;
   pool 2000 lands **11.56–11.57 %** every run (matches a dense grid). The pool is the *inner*
   Thompson-sampling menu (2000 Sobol points in the 2-D pressure trust region); only
   `batch_size=4` of them are ever simulated, so enlarging it added **zero** sims.
3. **Grid polish** — `scbo.py:212-264`, gated at `scbo.py:401-406`. Deterministic coarse
   (16×16) + two shrinking local refines (9×9) log-grid over the derived pressure box; keep
   `max(SCBO, polish)`. Budget-free backstop for the boundary optimum; `max(...)` ⇒ never worsens.
   Config: `grid_polish=True`, `grid_polish_coarse=16`, `grid_polish_fine=9`.
4. **Failed inits are free** — `pipelines/onestage.py` dropped the `add_cost(lab_cost)` charges on
   failed realizations and added an init refill (draw a larger LHS pool, take the first `n_init`
   that realize); `thermo.py` increments the screen counter only after a *successful* evaluation.

---

## 4. The two anchor campaigns (this is the part to trust)

### PRE-FIX — `bench/prepinch/`  (pre-pinch, pre-pool/polish; `grid_polish` absent from its config)
Config: `cost_budget=20`, `process_cost=10`, `lab_cost=1`, recuperator ON, 20 seeds. Has the full
ratio-sweep tree set (`final, final_pc20, final_pc50, final_pcfree, final_inverse, final_vprior`).
**This is the data behind the stale `viz/figures/ratio_sweep/ratio_sweep.png` (2026-07-27).**

| config | evals | median final η |
|---|---|---|
| onestage_mixture | 19–20 | **10.78 %** (stuck low — bimodality) |
| twostage_mixture | 14–16 | 11.02 % |
| onestage_pure | 20 | 10.68 % |
| twostage_pure | 14–18 | 10.72 % |

The "one-stage stuck / two-stage clearly wins" picture here is an **artifact** of the
boundary-optimum bimodality (inner search under-reporting good fluids) + the short 20-eval budget.

### POST-FIX DEFINITIVE — `bench/overnight/`  ← USE THIS
Config: `cost_budget=50`, `process_cost=10`, **`lab_cost=0` (free screening)**, recuperator ON,
REFPROP, `grid_polish=True`, `scbo_n_init=10`, `n_candidates=5000`, 20 seeds, 6 workers, 80 units,
50 evals/arm. Free screening ⇒ both pipelines get all 50 SCBOs (no eval-count confound), and the
lab-cost sweep is recovered by re-costing (screen counts `L` in each `summary.txt`).

| config | evals | mean η | median | std | IQR | min | max |
|---|---|---|---|---|---|---|---|
| onestage_mixture | 50 | 11.601 | 11.620 | 0.364 | 0.526 | 10.536 | 12.056 |
| twostage_mixture | 50 | 11.680 | 11.705 | 0.309 | 0.310 | 10.791 | 12.098 |
| onestage_pure | 50 | 11.007 | 11.008 | 0.008 | 0.012 | 10.996 | 11.021 |
| twostage_pure | 50 | 11.010 | 11.009 | 0.006 | 0.007 | 10.999 | 11.019 |

- **Mixtures are statistically TIED** (paired Wilcoxon **p = 0.47**, two-stage wins 11/20, same
  ~12.1 % ceiling). Two-stage's only edge is **variance** (IQR 0.31 vs 0.53). Pures identical.
- **Crossover** — one-stage leads early (dense good fluids → fast random init), two-stage overtakes
  ~eval 30 (median best-so-far):

  | eval | 3 | 5 | 8 | 12 | 20 | 35 | 50 |
  |---|---|---|---|---|---|---|---|
  | one-stage | 10.49 | 10.84 | 11.20 | 11.26 | 11.37 | 11.53 | 11.62 |
  | two-stage | 10.26 | 10.54 | 10.82 | 11.07 | 11.25 | 11.62 | 11.71 |

- Screen counts `L`: mixture 37–49 (med ~42), pure 20–59 (med ~29).
- **Best fluid found: EthylBenzene + n-Heptane, 12.09 %** (x≈0.49); **697** distinct combos across
  all campaigns.

### INVERSE METHODOLOGY — `bench/inverse50`  (2026-07-31, paper's method at converged budget)
Config = `bench/overnight` but `step8_proposal=inverse` (the paper's method; overnight's two-stage
ran the forward-screening ablation). Two-stage arms only; pair against overnight's one-stage.
Code state: property-screen dedup + canonicalization + per-row `screens` column (this tree has it).

| config | evals (med, range) | mean η | med η | sd | loop screens (med) |
|---|---|---|---|---|---|
| inverse_mixture | 44 (35–50) | 11.497 | 11.587 | 0.368 | **0** (0–42) |
| inverse_pure | 35 (26–50) | 11.003 | 11.004 | 0.011 | 3 |

vs overnight (paired, same seeds): mixture inverse−fwd **−0.245 pp** (p=0.13), inverse−one-stage
−0.03 pp (p=0.41); same gaps at matched eval counts, so not an eval-count artifact. Pure
inverse−fwd −0.007 pp (p=0.01, negligible size).

- **Inverse design terminates EARLY despite free screening + `failure_allowance=0`** — candidate
  starvation: pre-reached targets ⇒ no new property screens ⇒ no new realized fluids ⇒ "no novel
  candidate" stop. Loop screens vs evals: Spearman **r=0.74** (mixture). The smoke-run mechanism
  (P_reach steers p\* into covered territory, `radius_norm=0.15` ≈ Stage-1 coverage spacing)
  confirmed at full budget.
- **Verdict: the paper's inverse-design loop is ≤ the forward-screening ablation at converged
  budget** — statistically tied on pure/one-stage comparisons, ~0.2 pp behind forward-screening on
  mixtures (ns), while doing *less* of the property screening it is designed to do. The knob to
  make inverse actually screen is `radius_norm` (not env-exposed yet).

### DEFINITIVE (CURRENT) — `bench/hpc_campaign/`  (2026-08-06, Imperial RCS HPC, 50 seeds/arm)
Config: `cost_budget=50`, `process_cost=50`, `lab_cost=0`, recuperator ON, REFPROP,
`grid_polish=True`, `step8_proposal=inverse` (the paper's method), `init_uniform_composition=True`,
200 PBS array tasks × 1 core. **The first campaign with ALL FOUR arms on the corrected
`snap_to_mixture` orientation + uniform-composition init**, so one-stage and two-stage are
pairable for the first time — this SUPERSEDES `bench/overnight` and `bench/inverse50`, whose
one-stage arms predate the orientation fix. All 200 seeds completed, none truncated.

| config | evals (med) | mean η | median | sd | IQR | min | max |
|---|---|---|---|---|---|---|---|
| onestage_mixture | 50 | **11.646** | 11.709 | 0.378 | 0.492 | 10.907 | 12.948 |
| twostage_mixture | 47 | 11.397 | 11.467 | 0.530 | 0.646 | 10.228 | 13.302 |
| onestage_pure | 50 | 11.010 | 11.011 | 0.006 | 0.008 | 10.999 | 11.020 |
| twostage_pure | 41 | 11.010 | 11.011 | 0.006 | 0.007 | 10.996 | 11.020 |

> ⚠ **ITS CROSS-ARM COMPARISON IS CONFOUNDED (found 2026-08-07).** The two arms did not start
> from the same fluids. One-stage drew a 20-point LHS pool and simulated the first 5 that
> realized; two-stage drew its *own* 5-point LHS, only *screened* those, and simulated whatever
> its property targeting landed on instead. `LatinHypercube(d, seed).random(5)` is not the first
> 5 rows of `.random(20)` — LHS stratifies over `n` — so at the same seed the arms began from
> **disjoint samples**. Two-stage's INIT sits **0.83 pp lower** (9.570 vs 10.397) for that reason
> alone, and the decomposition below shows its *optimisation* phase then out-gains one-stage
> (+1.83 vs +1.25 pp). Fixed by the shared `common.initial_design`; **the campaign must be
> re-run before the mixture verdict means anything.** Pure arms are unaffected in practice.

- **ONE-STAGE NOW WINS ON MIXTURES — the verdict flipped.** Paired two-stage − one-stage
  **−0.248 pp** (median −0.330), two-stage wins only **16/50**, Wilcoxon **p = 0.0033**. Not an
  eval-count artifact: truncating both arms of each pair to the shorter arm still gives
  **−0.201 pp, p = 0.020**. Pure stays identical (p = 0.78). **But see the warning above: the
  gap decomposes into an init-sampling difference, not a search-quality one.**
- **Decomposition (this is the part that survives):** INIT best one 10.397 / two 9.570
  (−0.827); OPT gain one +1.249 / two **+1.828**; final −0.248. Two-stage's BO is *not* the weak
  component. Feasible fraction one 0.889 / two 0.674 — two-stage spent a third of its
  evaluations on infeasible points, ≈31 useful evaluations against one-stage's ≈44.
- **The variance conclusion REVERSED too.** Two-stage is now the *noisier* arm (sd 0.530 vs 0.378,
  IQR 0.646 vs 0.492, min 10.23 vs 10.91). The old "two-stage is steadier, so reliability
  separates them" claim came from the pre-fix code and is dead.
- **No crossover.** One-stage leads at *every* checkpoint (median best-so-far):

  | eval | 3 | 5 | 8 | 12 | 20 | 30 | 40 | 50 |
  |---|---|---|---|---|---|---|---|---|
  | one-stage | 10.22 | 10.94 | 11.09 | 11.28 | 11.44 | 11.54 | 11.61 | 11.71 |
  | two-stage | 9.58 | 10.42 | 10.90 | 10.93 | 11.18 | 11.39 | 11.44 | 11.49 |

- **New optimum: `Ethanol[0.90] & EthylBenzene[0.10]`, 13.30 %** (two-stage s23) — **+1.2 pp above
  the old 12.09 % ceiling**. Found independently by one-stage s15 as `EthylBenzene[0.08]&Ethanol
  [0.92]`, **12.95 %**, at the same pressures (p_evap ≈ 3.8 bar, Tc ≈ 517 K), so it is
  cross-validated, not a single-seed fluke. It sits at x₁ ≈ 0.9 — **unreachable by the old
  equimolar-collapsed sampler, i.e. the init bug was hiding the library's best fluid.**
  ⚠ *Unvalidated:* ethanol is strongly polar/H-bonding; check whether REFPROP has a fitted binary
  interaction parameter for ethanol+ethylbenzene or is falling back to estimated mixing rules
  before this number goes in the paper.
- Init fix confirmed in the data: equimolar fraction (|x₁−0.5|<0.01) is **4.0 % in INIT** (was
  100 %) and 11.1 % in OPT; **4652** distinct mixture combos (was 697); feasible fraction 0.892.
- Property screens (two-stage): pure stage-1 med 36 (21–59) + loop med 4; mixture stage-1 med 45
  (32–52) + **loop med 0 (0–72)**. The `bench/inverse50` candidate-starvation mechanism persists —
  inverse design still terminates early (47/41 evals) having done ~no loop property screening.
- Power: sd of the paired per-seed difference is 0.660 pp ⇒ MDE 0.261 pp at n=50. The measured
  0.248 pp is marginal *parametrically*, but the sign is consistent (34/50 seeds) so the rank test
  is comfortable. Treat effects below ~0.25 pp as still unresolved.

### INTERMEDIATE — `bench/final*/`  (post-fix, budget 20, `lab_cost=1`, 2026-07-28)
CORE campaign (`final`, `final_inverse`, `final_vprior`, `final_pc20`). one-stage_mixture 11.37 %
(20 evals) vs two-stage 11.09 % (only **15–16** evals — screening ate ~4–5 of the 20, the
**eval-count confound**). `ratio_sweep.py` reads these trees, but `final_pc50`/`final_pcfree` were
deleted, so it can't reproduce the stale figure.

---

### The cost model (re-specified 2026-08-07) — READ BEFORE COMPARING ARMS

One shared resource pot, `cost_budget × process_cost` (**5 000 units** = 100 × 50). A process
evaluation costs **50**; a property screen costs **L** ∈ {0, 1, 2, 5}, the swept variable.

| | init screens | init simulations | per loop iteration |
|---|---|---|---|
| one-stage | `n_init` = 20 (prerequisite for the 20 it runs) | 20 | `50 + 1·L` |
| two-stage | `n_screen_init` = **150**, LHS-selected | **10** of those 150 | `50 + 3·L` |

At `L = 0` both reach 100 simulations. At `L = 5` one-stage gets ~90, two-stage ~67. **Two-stage
buys breadth of chemical knowledge and pays for it in simulations — that is the whole
experiment.** Verified at reduced scale (pool 30, pot 1 000): at `L = 5` one-stage did 18 sims
with 18 screens (18·50 + 18·5 = **990**), two-stage 14 sims with 30 + 21 screens
(14·50 + 51·5 = **955**); at `L = 0` both did 20 and spent exactly 1 000.

Five changes, all pinned by `tests/test_cost_model.py`.

1. **One LHS pool, nested** — `common.initial_design(..., n_take)`. A single pool of
   `n_screen_init` points is drawn once; two-stage screens all of it, one-stage takes the
   leading `n_take` that realize. One-stage's chemicals are therefore a **strict subset** of
   two-stage's. The arms no longer simulate the same fluids — two-stage deliberately simulates
   fewer — but they sample the same region of chemical space.
   ⚠ Never draw two pools: `LatinHypercube(d, seed).random(20)` is **not** the first 20 rows of
   `.random(150)`, because LHS stratifies over `n`. That is precisely what made
   `bench/hpc_campaign` incomparable.
1b. **Two-stage picks its 10 by maximin spread in normalised property space**
   (`targeting.greedy_maximin`) — this is what the screening was bought for. The old Stage-1
   property-target sweep is gone; targets are still drawn to seed GPC1, but labelled
   reached/missed against the already-screened pool, which costs **no extra screens**.
   ⚠ Removing that sweep also removed the guarantee that *some* target is reached. Step 8's
   entry guard therefore tests the **combined** GPC1 training set for both classes, not
   `labels.sum() > 0`: measured property points enter as positives, so unreached targets plus
   measured points is already well-posed. With the old guard, small `radius_norm` (the whole
   point of the sweep) would silently skip Step 8 and reduce two-stage to its initial batch —
   at radius 0.03 only ~4 % of property space is within radius of a screened point, so most
   seeds reach nothing.
2. **Every newly screened chemical is billed once, wherever it entered** — through
   `RunWriter.record`'s per-row `screens` delta plus an end-of-run `flush_screens()`. The
   separate `writer.add_cost(...)` in `_propose_by_inverse_design` was **deleted**: keeping both
   billed the same chemical twice. **BOTH arms now pay** — one-stage is no longer built with
   `log_screens=False`. Screens are not one-per-row: an initial design realizes its whole batch
   before the first row is written, so that batch lands on row 1. The *total* is the invariant.
2b. **Failed lookups are charged** (`thermo.critical_properties` marks *before* attempting). A
   REFPROP pair with no mixing model returns nothing but still consumed lab effort. The chemical
   is recorded either way, so a retry stays free. `thermo.failed_screen_count()` and the
   `n_failed_screens:` summary note expose it per arm — worth watching, since whichever arm
   proposes more REFPROP-incompatible pairs now pays for it.
   **A known-bad PAIR is charged once, not once per composition** (`_FAILED_PAIRS`, keyed by
   `(backend, pair)`). Availability is a property of the pair — `Water|R114` fails at every x₁ —
   and a smoke run hit that one pair at **8 different compositions**; billing each would be
   charging to rediscover the same fact. The backend is part of the key because a mixture
   unevaluable on HEOS may be fine on REFPROP (keying on names alone broke
   `test_refprop_mixture_matches_within_tolerance` via cross-test pollution).
   ⚠ **Only a LOAD failure condemns a pair.** CoolProp raises the same exception types for two
   very different things: `AbstractState(...)` failing ("Could not load these fluids: WATER|R114")
   means no mixture model exists — dead at every composition; `T_critical()` failing after the
   state loaded is a numerical failure *at that mole fraction only*. There is no error code
   separating them, so the construction gets its own `try` and only that path calls
   `_remember_dead_pair`. Blacklisting on any error would silently kill a usable mixture after
   one unlucky composition. Pinned by
   `test_a_solver_failure_does_not_blacklist_the_whole_pair`.
3. **Resource-driven stopping** — the up-front `k_total`/`step7_budget`/`step8_budget` split is
   **gone**. Screens spent mid-run change what is affordable, so the evaluation count is not
   knowable in advance; both pipelines now ask `common.affords_simulation()`. Pot =
   `common.resource_pot(config)` = `cost_budget × process_cost`, identical for both arms.
4. **Spend-it-and-stop rule** — if a proposal screens chemicals and the simulation then no longer
   fits, the screens are billed and the run stops (`trailing_screens:` note in `summary.txt`).
   Screening that really happened is charged rather than forgiven.

⚠ **Side-effect on the deprecated forward-screening arm.** `_propose_by_cei` realizes a
Monte-Carlo pool (~2 900 property screens/run) that was previously neither counted nor charged.
Routing all billing through `RunWriter` means those screens are now **both**, so
`step8_proposal="screen"` will terminate almost immediately at any `lab_cost > 0`. That is the
honest accounting — it really does perform them — but it makes the old `bench/overnight`
two-stage arm non-reproducible at a non-zero screen price. Use `inverse` (the default).

Config: `ORC_BO_N_SCREEN_INIT` (150), `ORC_BO_N_SIM_INIT` (10), `--n-init` (20, one-stage).
`scripts/hpc/campaign.pbs` sets `COST_BUDGET=100`, `PROCESS_COST=50`, `LAB_COST=0` and leaves
`ORC_BO_RADIUS_NORM` deliberately unset — pick it from the sweep and export it explicitly.

### `radius_norm` — the starvation control, and why 0.15 is huge

It is a radius in the **2-D normalised property space** (Tc, Pc on [0,1]²), *not* in the
61-dimensional one-hot space where it would indeed be negligible. One disc of radius 0.15 covers
π·0.15² ≈ **7 % of the whole box**; measured on `bench/hpc_campaign` (median 47 realized points
per seed) the union already covers a **median 60 %** of it. Inverse design then steers `p*` toward
high-`P_reach` regions — into the covered part — which is why 95 % of Step-8 targets were
pre-reached. Pre-reached target ⇒ no new screen ⇒ no new realized fluid ⇒ every candidate already
simulated ⇒ "no novel candidate" ⇒ stop.

| radius_norm | 0.15 | 0.10 | 0.05 | 0.02 |
|---|---|---|---|---|
| box already covered | 0.64 | 0.41 | 0.16 | 0.04 |

**Probe confirms it is reversible** (`scripts/sweep_radius.sh`, 2 seeds, pool 25, budget 14):
loop property screens **2 at radius 0.15 vs 15 at 0.03** — 7.5× more — with both arms still
spending the full budget. Run the full sweep (5 seeds × 0.15/0.10/0.05/0.02) and export the chosen
value as `ORC_BO_RADIUS_NORM` before the campaign. Judge on **loop screens and eval count first,
η second**: an arm that buys no information after init cannot show an information advantage.

### Paper fidelity is now checked, not asserted

`scripts/validate_chys.py` + `tests/test_paper_fidelity.py`, against
`tests/data/chys2012_table4.csv` (Table 4 transcribed from `Original Paper.pdf` p. 5: 11 pures +
8 binaries; ternaries excluded). **Check (A)** evaluates our cycle at the paper's *own* operating
points; **check (B)** compares our *optimised* η to theirs on any Table 4 fluid a campaign
evaluated.

- (A) all 16 evaluable points: mean |Δη| = **0.108 pp** — this is the origin of the long-claimed
  "~0.11 pp", now reproducible.
- **12 of 16 of the paper's operating points violate our pinch constraint** (they optimised under
  their own heat-exchanger model), so η there is one our optimiser would reject. Pass/fail is
  judged on the 4 comparable points (mean 0.115 pp, worst 0.164 pp).
- Pure **Hexane** is the clearest case: their point violates our minimum approach by 2.44 K and
  reads +0.38 pp high, yet check (B) shows our *constrained* optimum for Hexane is 10.77 % against
  their 10.77 %. The model agrees; the comparison point was outside our feasible set.
- (B) on `bench/hpc_campaign`: 15 Table 4 fluids evaluated, 14 within 0.1 pp (most within 0.01 pp).
  The exception is **R245fa-Pentane, −0.544 pp** — their operating point for it violates our
  pinch by 8.35 K, so our constrained optimum simply cannot reach it. Constraint-model
  difference, not an optimiser failure.
- Isobutane and Solkatherm (SES36) are **not in the fluid library**, so 3 Table 4 rows are
  reported as skipped rather than silently dropped.

### Hard-library campaign (2026-08-14) — the tie survives lowered density

`bench/hard_library/{cull10,cull20}` (2 mixture arms × 50 seeds each, campaign_v2 protocol,
libraries from `scripts/make_culled_library.py`: top-10/top-20 fluids removed **including the
Ethanol+EthylBenzene 13.33 % optimum** — the user's "continuous outcomes" reading; the
needle-preserving variant was NOT run). Result: the one/two-stage tie is INVARIANT to density
— final paired diff cull10 **−0.001 pp (p=0.83**, two-stage wins 25/50, the most perfect tie
measured), cull20 −0.021 (p=0.38). Mechanism: an almost exact cancellation that *scales with
hardness* — two-stage's OPT gain grows (+0.46→+0.65 pp vs one-stage's flat +0.25) but its
maximin init deficit grows equally (−0.23→−0.42 pp). Ceilings dropped as designed (max found
12.03/11.86); at cull20 neither arm reliably reaches the 11.96 ceiling (0–1/50 within
0.15 pp). Same-shape trajectories: one-stage leads mid-run (p≈0.01–0.02 at evals 40–60), gap
decays to zero. Two more butene+HeavyWater spurious-eta artifacts masked (seeds 018/041,
cull20 twostage). Analysis: `viz/hard_library_plots.py`.

**RESULTS (2026-08-17, both campaigns 50/50 complete, every arm spent exactly 5000):**

- **`bench/equal_init` — the ORC tie is now CAUSALLY clean.** Identical-first-10 invariant
  held 50/50 on all three libraries (diff exactly 0 at eval 10). After the shared start,
  two-stage dips slightly behind at eval 20 (its first proposals explore; cull20 −0.121,
  p=0.00), recovers, and finishes statistically even everywhere: full +0.044 (p=0.15,
  26/50), cull10 −0.005 (p=0.17), cull20 +0.024 (p=0.81). **On ORC the 150 free property
  screens demonstrably do NOT pay** — and provably not because of the init. One spurious
  HeavyWater row (cull20) masked. Analysis: `viz/equal_init_plots.py`.
- **`bench/membrane_v1` — THE DEMONSTRABLE TWO-STAGE WIN.** Two-stage leads at EVERY
  checkpoint in BOTH modes: mixture final median 1480.1 vs 1369.8 (paired +95.0, p=8e-8,
  40/50), pure 1359.9 vs 1301.8 (+58.2, p=2e-11, 43/50) — and the gap does NOT decay
  (+95 at eval 100). Blend exploitation is the mechanism: two-stage escapes the pure
  ceiling (1361.5) in **48/50** seeds vs one-stage's 25/50; its best seeds hit 1544.8 ≈
  the enumerated blend optimum 1545.3. Loop screens healthy (mixture med 238, zero
  starved). Two-stage pure sits essentially AT the pure optimum. Analysis:
  `viz/membrane_plots.py`. Paper story: the architecture's value is problem-dependent and
  the method pair DETECTS it — information is worthless when good materials are dense
  (ORC, all densities, even with equal starts) and decisive when the optimum requires
  crossing a knowledge gap (engineered blend-only optimum + 33 % infeasibility).
- ⚠ Ops note: membrane two-stage seeds need >6 h walltime (GPC retrains + 160-dim acqf
  per proposal); `membrane.pbs` now has 24 h + a resume guard that skips complete seeds.
- **Init-size sweep (`bench/init_sweep`, 2026-08-20, 300 seeds, all complete/clean):**
  (a) ORC tie is INVARIANT to one-stage's init size — one-stage at init 20/15/10 vs
  campaign_v2 two-stage: final paired diff −0.03/+0.04/+0.02, p=0.30/0.81/0.24. (b) The
  membrane win is NOT an init artifact — at MATCHED 15/15 inits two-stage still leads at
  every checkpoint: mixture +76 at eval 15 (p=2.5e-3), +75 at eval 100 (p=1.7e-6, 41/50);
  pure +59 (p=4.5e-13, 48/50). Figure: `viz/figures/analysis/init_sweep.png`.
- **Deep-GP analysis instruments (2026-08-19, `viz/{bottleneck_sufficiency,
  kernel_alignment,layer_validation}.py` + shared `viz/membrane_truth.py` exact solver):**
  property-twin noise ORC 2.2 %/51 % (med/p90 of range) vs membrane 1.4 %/26 %; **kernel
  alignment PREDICTS the verdicts** — property-ruler CKA vs one-hot: ORC 0.02 vs 0.02 (no
  advantage → tie), membrane 0.25 vs 0.08 (3.3× → win); layer audit: GPR1 r≈0.6–0.8,
  GPR2 r=0.91 vs exact truth, but ALL regression layers ~2× overconfident (≈30 % in 1σ).
  Membrane inner-SCBO regret audit: median 1.1 %, arm-independent; oracle re-analysis
  keeps every verdict (mixture +74 at p=7e-8).
- **Learning curves vs a latent deep GP (2026-09-10, `viz/learning_curves.py`, cached in
  `viz/figures/analysis/learning_curves.json`; `--replot` redraws):** supervised test
  RMSE / mean log predictive density vs N∈{5..80} evaluations (8 draws, 250 held-out
  chemicals; N = first N of a 150-chemical screen pool). Models: predict-the-mean, flat GP
  (one-stage's), 2-layer latent DGP (hidden width 2, DSVI; Adam vs Hebbal natural-gradient
  recipe — indistinguishable), ours end-to-end (recipe→GPR1→GPR2), ours with the candidate
  screened (GPR2 on measured properties = the pipeline's decision situation).
  **Result: in one-hot space NOTHING generalises to unseen chemicals — flat GP and DGP are
  worse than predicting the mean at every N on both systems, and the DGP's MLL falls with
  more data (membrane −8 → −21: overconfident latent). Depth cannot repair the
  representation. Ours end-to-end ≈ the mean (recipe→property is the wall: GPR1 α r≈0.5).
  The only model that beats the mean is ours given ONE cheap screen of the candidate:
  membrane RMSE 385 → 146, MLL −6.4 (best); on ORC even true properties don't help (RMSE =
  mean's 2.7) — the tie from a third, search-free angle.** Stage-0 gate for a deep-BO
  campaign arm: FAILED — a latent DGP has nothing to learn its middle layer from at ≤80
  evaluations; the pipeline's edge is heterotopic (buy the middle layer per candidate), not
  small-data learning. Caveats: uniform-random test set (BO only needs accuracy near the
  optimum); ORC truth = best-found η; 'screened' costs one screen per candidate (declared).
  Training-seed noise measured (5 refits, same data): DGP RMSE swings ±40, MLL 5–9 units;
  MLL below the mean-predictor in 10/10 fits, RMSE beats it only on a lucky seed (361 vs 385
  at N=80) — say "at best marginally more accurate, never better calibrated".
- **Descriptor-input learning curves (2026-09-11, `learning_curves_descriptors.png`;
  membrane `_feature_matrix` now honours `chem_representation="descriptor"` = min-max
  (FFV, d)):** the "descriptors were free" upper bound. **Membrane: a flat GP over (FFV, d)
  is essentially exact — RMSE 188 → 2.1 (N=5→80, range ~1700), MLL −2.5 — 70× better than
  our candidate-screened stack (146)**; the latent DGP over descriptors also learns (335 →
  18) but slower and worse-calibrated (MLL −5.1). Depth is unnecessary once the
  representation is good. **ORC: 7 RDKit descriptors help nobody** — flat GP 2.9 vs mean 2.6
  RMSE at N=80, DGP-over-descriptors reaches the mean line (2.7, MLL −2.40 vs −2.39) but
  never beats it; consistent with the `bench/repr_ablation` campaign (−0.10 pp, p<0.001 for
  two-stage). **Paper consequence:** the membrane's difficulty is ENTIRELY that the chemistry
  is hidden — anyone holding (FFV, d) needs no screens and beats two-stage outright (it
  reduces to Hammond's own bilevel BO over x_BB). Two-stage's niche is therefore problems
  where measured properties carry signal that cheap descriptors do not (measurement beats
  computation); the ORC/membrane pair brackets it but neither is that case. In-practice
  cost caveat: FFV is group-contribution cheap, d-spacing needs diffraction on a sample.
  HPC arm ready: `scripts/hpc/membrane_descriptor.pbs` (one-stage descriptor, 2 arms ×
  50 seeds → `bench/membrane_desc`); local 10-seed preview in `bench/membrane_desc_local`.
- **Descriptor one-stage campaign, membrane mixture, 10 local seeds (2026-09-11,
  `bench/membrane_desc_local`, paired vs `membrane_v1` seeds 0–9):** INIT identical 20/20
  (shared pool, representation-independent), then by eval 30 median 1550 vs one-hot 1310 /
  two-stage 1482; final +190 vs one-hot and **+69 vs two-stage (p=0.002, 10/10)**; every seed
  escapes the pure ceiling and lands within 1 % of the true blend optimum, typically finding
  the exact optimal pair p030&p086 within ~8 proposals. **The "perfect free representation"
  ceiling on a search: with the chemistry visible, plain BO needs ~10 proposals.**
- **Partially-observed deep GP + lambda sweep (2026-09-14, `viz/learning_curves.py`:
  `_SemiDGP` / `_fit_semi_dgp` / `eval_semi_dgp`):** hidden layer supervised against the
  screened pool's measured properties with strength `lambda` (0 = plain latent DGP,
  large = middle layer IS the property space, trained jointly); `h_dim > n_sup` adds free
  dimensions alongside the supervised two. Loss = outer ELBO (N evaluations) + lambda x
  per-datapoint E_q[log p(properties | hidden)] (M screens).
  ⚠ Two implementation facts, both verified, both of which changed the design:
  (1) `model.hidden(x)` returns a MultitaskMultivariateNormal whose leading
  num_likelihood_samples copies are IDENTICAL expansions -- `[0]` gives the variational
  marginals; sampling happens only when feeding the next layer. (2)
  `_DeepGPVariationalStrategy.kl_divergence()` ALREADY sums the hidden layer's KL, so the
  supervision must add the DATA-FIT term only -- a second full ELBO double-counts that KL
  and makes lambda secretly rescale the hidden layer's regularisation.
  Mechanism check: hidden-vs-measured-property correlation −0.08/−0.12 at lambda=0 vs
  **+1.000/+0.990 at lambda=10**, learned hidden noise 0.69 → 0.011 (it CHOOSES to trust
  them). Results (median of 3 draws; references = predict-the-mean / ours):
  **membrane** N=20 lambda=0 → 425 RMSE, −13.2 MLL; lambda=10 → **374 / −7.37** (mean line
  392 / −7.39); N=80 lambda=0 → 395 / −18.8; lambda=10 → 391 / **−7.45**.
  **ORC** N=80 lambda=0 → 3.77 / −17.6; lambda=10 → **2.78 / −2.44** (mean 2.6 / −2.39).
  **Conclusions: (a) observing the middle layer CURES the latent DGP's calibration
  collapse (MLL −18.8 → −7.45 membrane, −17.6 → −2.44 ORC) and is the only thing that has;
  (b) the optimal lambda is LARGE (10–100) — near-total trust in the measured properties,
  i.e. at these data scales there is nothing to discover; (c) EXTRA FREE DIMENSIONS HURT
  (h_dim=4, n_sup=2: 427/−11.4 membrane, 3.71/−14.8 ORC) — the direct answer to "shouldn't
  the DGP pick its own latent dimensions?": given the chance, it gets worse; (d) it still
  does NOT approach the candidate-screened model (membrane 146 at N=80) — measuring an
  unseen chemical's properties beats inferring them, the recipe→property wall again.**
  Tentative: lambda=1 is non-monotonically WORSE than both ends (membrane N=80 RMSE 571) —
  a half-pinned representation looks like the worst of both worlds; 3 draws only, verify
  before quoting. Paper framing: "at realistic materials data scales, discovering a latent
  space is infeasible; the practical question is how strongly to anchor it to something
  cheap you can measure" — with lambda=0 (the DGP's own promise) as one end of the axis
  rather than a strawman.
- **Latent-shape figure (2026-09-14, `viz/latent_shape.py` →
  `viz/figures/analysis/latent_shape.png`):** the hidden layer PLOTTED against the true
  property space as lambda turns on (membrane, 150 screened polymers, N=40), coloured by
  exact objective, plus two kernel-alignment curves vs lambda. CKA(latent, property):
  **0.07 → 0.15 → 0.33 → 0.94 → 0.94** for lambda 0/0.1/1/10/100 — the learned space
  visibly becomes the Robeson band. CKA(latent, performance): 0.12 → 0.08 → 0.03 → 0.17 →
  0.17, against the TRUE property space's own 0.18 (dotted reference). **Reading: no
  lambda produces a latent that organises performance BETTER than the properties do — the
  performance curve never exceeds the reference line, so at N=40 there is no
  representation to discover that the screens cannot buy.** Note the performance curve
  DIPS at lambda=1 (0.03, below lambda=0), the same non-monotone mid-lambda hole the RMSE
  sweep showed — a half-pinned representation is genuinely the worst of both worlds, now
  seen in two independent measures. Use this figure to answer "aren't you assuming the
  properties are the right latent space?": we measured, and at this data scale they are
  the best available.
- **Screening the THIRD property (2026-09-15, `viz/property_dimension.py` →
  `property_dimension.png`; 8 draws, same harness/draws/test set as the learning curves):**
  sigma (strength) is in the objective via the burst constraint but is NOT screened — a
  deliberate choice so GPC2 had a boundary to learn. Measured cost of that choice, membrane,
  'candidate screened' RMSE at N = 5/10/20/40/80:
  2 properties **346 / 323 / 245 / 160 / 146** (MLL −7.7 … −6.4)
  3 properties **405 / 165 / 80 / 27 / 7.3** (MLL −11.4 … **−2.9**)
  **→ 20x more accurate at N=80 and approaching the descriptor ceiling (1.7). The
  2-property screen, not the architecture, is what caps two-stage on the membrane.**
  ⚠ But 'recipe only' (predict an unseen chemical from identity alone) is NOT improved —
  2-prop 428 vs 3-prop 380 at N=80, both ≈ the mean line (385), and 3-prop is WORSE
  calibrated (MLL −10.7 vs −8.2): GPR1 must now predict three properties from one-hot and
  fails at all three. So the third property pays ONLY where the candidate is measured,
  i.e. exactly the pipeline's decision situation. Also note 3-prop is worse at N=5 (405 vs
  346) — more property dims need more evaluations before GPR2 can use them.
  Cost caveat (unresolved): a screen is one chemical's property determination and the black
  box returns all three from one call, so 3-property screening is not obviously 3x the
  price — but P/alpha come from one permeation experiment while sigma needs a separate
  mechanical test. Price it before claiming the win. Next step if pursued: extend the
  pipeline's property space to 3-D (targeting, GPC1, maximin and radius_norm all assume 2-D).
  ⚠ Ops note: GPR1 depends only on the screen pool, NOT on N — fit it once per (draw, k) and
  reuse across the N grid. Refitting per N made this sweep ~5x slower and look hung; a
  faulthandler stack trace (`faulthandler.dump_traceback_later`) located it immediately,
  whereas Get-Process CPU readings were matching a wrapper process and reported 0s — trust
  stack traces, not process monitors, for "is it stuck or slow".
- ⚠ **CORRECTED GROUND TRUTH (2026-09-11):** exact optima are **pure-best 1367.4 (p059),
  blend-best 1562.0 (p030[0.48]&p086, FFV 0.298, d 4.78; +14.2 %)**. The old 1361.5 / 1545.3
  came from `scripts/make_polymer_library.py`'s GRID inner solve (n_grid 80/40) and were
  ~0.4 % / ~1.1 % low; the descriptor arm exceeded the "optimum" and exposed it. Constants
  fixed in `viz/membrane_plots.py` and `docs/membrane_methodology.md`; escape counts
  unchanged at the new threshold (one 25/50, two 48/50). "Two-stage best seeds hit the
  optimum" is now "within 1.1 %".
- ⚠ **Inner-SCBO regret has a fat, ARM-DEPENDENT tail (audit over all 20 000 membrane_v1
  evaluations vs exact truth):** median regret ~1 % as reported, but **>50 % regret on
  12.4 % of one-stage mixture evaluations vs 5.9 % of two-stage's** (pure 18 % / 14.5 %) —
  the SCBO occasionally settles on a terrible module for a feasible material; false
  infeasibles are negligible (≤0.7 %). One-stage suffers 2× more (it evaluates more
  boundary-adjacent chemicals). Verdicts survive the oracle re-analysis (mixture +74.2 at
  p=7e-8, 41/50; pure +57.7) but magnitudes shift ~20 %. **Also: inner results are NOT
  reproducible across machines** — identical INIT chemicals scored differently on the HPC
  (Linux) vs locally (Windows), same config, e.g. p121&p111 −113 (HPC) vs 624 (local) vs
  truth 638. **Fix before any membrane re-run: add an exact-solution polish to the
  membrane inner optimize — `max(SCBO, exact_optimum)`, the analogue of ORC's grid polish
  and Hammond's "solve what you can exactly" — which removes the tail, the platform
  dependence, and the arm asymmetry at zero cost.**

**Equal-start ablation (designed 2026-08-14, `bench/equal_init`, run 2026-08-17):** since
screens are free in the base model, the init confound is removable — `ORC_BO_INIT_SELECTION=
nested` makes two-stage simulate the IDENTICAL first-10 pool chemicals one-stage does
(`twostage.init_selection`, default "maximin" pinned). Curves coincide to eval 10 by
construction; divergence after = the value of the 150 screens + property machinery alone.
`scripts/hpc/equal_init.pbs` = 6 arms ({full,cull10,cull20} × stage, N_INIT=10, N_SIM_INIT=10,
nested) × 50 seeds = 300 tasks. Pinned by
`test_nested_init_makes_both_arms_simulate_the_identical_initial_set`.

### The System seam + membrane case study (2026-08-13) — second case study for the paper

The pipelines are now generic BO machinery over a discrete library + 2-D targeted property
space + inner operating-point SCBO; everything ORC enters through a **System** object
(`orc_bo/systems/{base,orc,membrane}.py`, selected by `ORC_BO_SYSTEM` / `config.system`,
default `"orc"`). Conventions: `Candidate.tc/pc` = the two TARGETED properties (whatever
`System.measure` returns); `inner_optimize` returns `(objective, *operating_point)` with the
objective recorded in the `eta` column (aggregation works unchanged); screens register via
`thermo.mark_screen` so the cost model is system-independent; `System.is_valid` replaces the
hardcoded `eta > 0` (membrane's feasible objectives can be NEGATIVE — validity there tests
against the −300 sentinel). `run_scbo` (`scbo.py`) is the extracted dimension-generic TR
core; `run_targeting` takes a `measure` callback.

- **ORC is provably untouched**: two byte-identity guards (after the extraction, after the
  threading) re-ran pre-refactor REFPROP smoke seeds — `scbo_results.csv` byte-identical for
  both pipelines. Test monkeypatch point for the inner optimizer MOVED to
  `orc_bo.systems.orc.optimize_operating_conditions_robust` (tests/test_cost_model.py).
- **Membrane = Hammond et al. arXiv 2608.03045 A.12** (polymer for gas separation), the
  *shaped variant*: the published objective is DEGENERATE for material search (recovery term
  3.4e-3 vs costs 11.0 at their own optimum — material worth 0.03 %; and all 441 grid
  polymers feasible ⇒ GPC2 single-class). Two documented deviations in `MembraneConfig`:
  `w_rec=1e3` (paper 1) and `min_flux=4e-5` (paper 1e-6). `tests/test_membrane.py` pins
  fidelity at the ORIGINAL constants (inner SCBO reproduces J*=10.997; note δ is
  UNIDENTIFIABLE at paper weights — it only enters via the 3e-3 term — so only (A_m, Δp)
  are asserted there; the shaped test pins δ).
- **Library** (`orc_bo/data/polymer_library.csv`, from `scripts/make_polymer_library.py`):
  160 Sobol polymers in (FFV, d) with an engineered HOLE (FFV>0.24 ∧ 4.2<d<5.8) so no pure
  polymer is near-optimal but blends reach in — enumerated ground truth: pure-best 1361.5,
  blend-best 1545.3 (+13.5 %), 53/160 (33 %) infeasible under shaped min-flux. Targeted
  properties are **(log10 P_A, α)** — P_A spans 76×, hence the log.
- **Run it**: `ORC_BO_SYSTEM=membrane ORC_BO_DATA_CSV=.../polymer_library.csv`, backend flag
  inert (analytic, no REFPROP). `scripts/hpc/membrane.pbs` = 4 arms × 50 seeds, campaign_v2
  pot. ~18.5 s per inner optimize ⇒ ~31 min per 100-eval seed (GP fits dominate, not the
  µs simulate) ⇒ ~17 h locally on 6 workers or ~40 min as 200 HPC tasks.
- ⚠ The ORC viz/stats masks (`0 < eta < 0.135`) DO NOT APPLY to membrane results (objective
  scale −300..~1550). Parameterize analysis; never blind-reuse `viz/ablation_plots.py`.

### Chemical-representation ablation (2026-08-11) — one-hot vs descriptors

Toggle `ORC_BO_CHEM_REPR` / `config.bo.chem_representation`, default `"onehot"`. Tests the
hypothesis that a chemistry-aware feature map helps where one-hot can't: in one-hot space every
distinct fluid is √2 from every other, so the GP cannot generalise across chemicals.

- **The representation is a matrix `M`**, row j = fluid j's feature vector; a mixture is
  `x1·M[j1]+(1-x1)·M[j2]`. `"onehot"` → `M = I` (`orc_bo/descriptors.py::feature_matrix`
  returns exactly `torch.eye`, so the one-hot path is **byte-identical** to before — pinned by
  `test_onehot_feature_matrix_is_exactly_the_identity` and the golden values). `"descriptor"` →
  7 RDKit physico-chemical descriptors (MW, logP, TPSA, H-donors, H-acceptors, rotatable bonds,
  rings), min-max normalised to [0,1] (so the acquisition box `[0,1]^d` stays valid and blends
  stay in-cube). Both pipelines swap the SAME `M` — one-stage's GP input, two-stage's GPR1 input,
  and every derived bound follow `M.shape[1]` automatically.
- **Descriptors are read from a committed CSV**, computed offline:
  `orc_bo/data/fluid_smiles.csv` (curated, formula-verified against CoolProp for all 61 fluids) →
  `scripts/compute_descriptors.py` (RDKit) → `orc_bo/data/fluid_descriptors.csv`. **RDKit is
  build-time only** (`requirements-dev.txt`); the runtime/cluster never needs it.
- **Snapping is representation-aware.** Pure = nearest fluid by feature distance (works for both).
  Mixture: one-hot keeps the edge-projection heuristic (`snap_to_mixture`, valid only for the
  orthonormal basis); descriptor uses nearest-blend enumeration over a pair×composition pool
  (`snap_to_mixture_descriptor`). Dispatched by `snap_selection(..., representation=...)`.
- **The initial design is representation-INDEPENDENT** (`common.initial_design` snaps the LHS in
  fluid-index space with an internal identity, only the stored `x_feat` differs), so the one-hot
  and descriptor arms start from the *same* fluids and the ablation isolates GP generalisation,
  not initialisation.
- Descriptor geometry sanity (measured): n-Pentane–n-Hexane 0.09, n-Pentane–Water 0.74,
  D4–Water 1.46 — similar near, dissimilar far, vs one-hot's uniform 1.414.
- **Run it:** `scripts/hpc/representation_ablation.pbs` (8 arms = onehot/descriptor × stage ×
  mode; `-J 201-400` runs descriptor-only to pair against `campaign_v2`'s one-hot). Same pot /
  `radius_norm=0.05` as the main campaign.
- ⚠ **Expectation, honestly:** the `radius_norm` sweep showed extra *information* didn't help, and
  good fluids are dense enough that one-hot + restarts already finds them, so descriptors may
  help only marginally — most plausibly in the mixture space. The 7-dim set over ~58 fluids is
  the main scientific risk (dimensionality); "no benefit" is a clean result, not a bug.

## 5. Current conclusions

> **Rewritten 2026-08-06 from `bench/hpc_campaign`.** The previous mixture verdict ("statistically
> tied; two-stage steadier") came from campaigns whose one-stage arm predates the
> `snap_to_mixture` orientation and uniform-composition fixes. Both halves of it were wrong.

- **Pure fluids:** one-stage ≡ two-stage (~11.01 %, ≈0 variance). Easy space; both converge instantly.
  This is the one conclusion that survived every code fix unchanged.
- **Mixtures: UNRESOLVED, pending a re-run.** `bench/hpc_campaign` measures one-stage ahead by
  0.25 pp (p = 0.003), but the two arms started from **different initial fluids** (see the §4
  warning), and the whole gap is an initialisation/feasibility effect: two-stage starts 0.83 pp
  lower and then *out-gains* one-stage during optimisation. What is NOT supported is "one-stage
  searches better". Re-run on the shared initial design before drawing any mixture conclusion.
- **Why the search is easy despite a huge space:** good fluids are *dense* (≈25 % of random inits
  ≥10 %, ≈10 % ≥11 %), so finding one is easy. The **one-hot** encoding can't generalize chemistry
  (fluids are orthogonal corners) — but empirically that costs one-stage nothing here, because
  dense good fluids mean random restarts substitute for generalization.
- **Ratio-dependent verdict (fixed-budget framing): NO LONGER SUPPORTED.** It rested entirely on
  two-stage's late overtake, which does not happen in `bench/hpc_campaign` — one-stage leads at
  every eval count, so no screen price can make two-stage win. The cost sweep now only quantifies
  how much *extra* two-stage spends to finish behind. `viz/ratio_sweep_fixedbudget.py` still points
  at `bench/overnight` and must be re-pointed before its figures are used again.
- **Paper fidelity:** at Chys et al.'s reported operating points our η reproduces Table 4 to
  mean |Δη| ≈ 0.11 pp (recuperator ON); their best binary Isopentane+n-Hexane = 11.58 %.

---

## 6. Plotting guidance (learned the hard way)

- **Native, artifact-free axis = best-so-far vs EVALUATIONS**, not cost. All evals, no truncation.
  Overlay **budget frontiers** (vertical lines) to show where a given budget must stop.
- **The cost-sweep plotting code is `viz/ratio_sweep_fixedbudget.py`** (re-costs `bench/overnight`;
  the earlier `scratchpad/ratio_final_plots.py` was lost with its scratchpad). Re-costing model
  (verified — it reproduced the old figure's eval counts exactly before the reframing):
  one-stage `k·PROCESS_COST`, two-stage `L·lab_cost + k·PROCESS_COST`, `L` from `summary.txt`.
- **Current framing (2026-07-30): one SCBO always costs 50 units; the SWEPT variable is the price
  of a lab screen — 0, 1, 2, 5 units** (= process-to-lab 50×/25×/10×). Columns = screen price,
  rows = mode, one shared x-axis. Two views from one script:
  - `main()` → `ratio_sweep_fullrange.png` — **fixed effort.** All 50 SCBOs always run, so
    one-stage always lands on exactly **2500 u** and two-stage's overspend past that vertical
    line *is* its screening bill: **pure 0/30/59/148 u (+0/1/2/6 %)**, **mixture 0/42/84/210 u
    (+0/2/3/8 %)**.
  - `main(budget=2500)` → `ratio_sweep_fixedbudget.png` — **fixed resource.** Everyone spends
    2500 u, so a dearer screen costs two-stage evaluations: mixture **50 / 49 / 48 / 45** evals.
  The two views bracket the trade-off; neither alone is the whole story.
- **Median across seeds that end at different costs:** HOLD each finished seed at its final best
  *when it stopped because the budget ran out* (its budget is spent, its answer stands) — do **not**
  NaN it. NaN-ing shrinks the median pool near the right edge and produces non-monotone
  survivorship dips (this caused a spurious "green line goes down" in an earlier 20× panel).
  **When it stopped because the EVALUATIONS ran out, the opposite holds: stop the curve.** Holding
  it flat draws a plateau the run never demonstrated. Each arm therefore ends at its own last eval
  (one-stage at 2500, two-stage `L·lab_cost` later).
- **Seeds end at different costs even at fixed effort** — `L` varies (mixture 37–49), so the
  two-stage arms finish spread over ~600 u at the 5-unit screen. Truncating the *aggregate* at the
  shortest seed is mandatory: without it the right edge is a median over the surviving large-`L`
  seeds and green kicked visibly upward at the axis end. Same survivorship trap, new disguise.
- For a fully clean fixed-budget sweep with room to raise B, run **one long free-screening
  trajectory (~150–200 evals)** and re-cost everything from it.

---

## 7. Gotchas

- **Build config via `load_config()`**, never `AppConfig()`. Only `load_config()` applies the
  `ORC_BO_*` env vars; `AppConfig()` uses defaults — a throwaway validation once printed
  η ~1.2 pp low because it missed the recuperator setting this way.
- **THE RECUPERATOR IS DEPRECATED (2026-09-18).** Campaigns run the plain subcritical cycle:
  `use_recuperator` defaults `False`, every launcher in `scripts/` now exports
  `ORC_BO_RECUPERATOR=0`, enabling it by either route raises a `DeprecationWarning`
  (`config.RECUPERATOR_DEPRECATION`) and writes a `recuperator: DEPRECATED, ENABLED …` note into
  `summary.txt`. **It is retained, not removed**, and there is exactly one sanctioned caller:
  `scripts/validate_chys.py`, which forces it on because Chys et al. Table 4 *is* a recuperated
  cycle (dt_recup = 15 °C). Deleting the path deletes check (A) — the project's only external
  validation of the cycle model — so it must outlive the campaign-side deprecation.
  ⚠ **Every bench tree in §8 ran the recuperator ON** (their `summary.txt` says
  `use_recuperator=True`) and reads ~1.2 pp higher than a run made today. Do **not** pool or
  compare η across the boundary; the next campaign re-baselines all four arms. To reproduce an
  old tree, set the launcher's `ORC_BO_RECUPERATOR` back to 1.
- **The Carnot guard is NOT the artifact filter — do not deprecate it, and do not trust it to
  catch bad property data** (measured 2026-09-18 over all 2 158 seed-runs / 47.4 M `simulate`
  calls in `bench/`). It fires: 1 536 rejections (0.003 % of calls) in 82 seeds, **every one a
  mixture arm**. Ceiling = `min(eta_max=0.35, carnot=0.2954)` — `eta_max` can therefore *never*
  bind and is dead config; the live number is always 0.2954. At 2.2× the best legitimate η ever
  found (13.30 %) it has no false-positive risk, so it is a cheap, correct sanity guard and
  removing it would let the optimiser chase fake optima. **But the four artifacts that actually
  contaminated results all passed it**: butene+HeavyWater (D₂O) at **23.8 / 24.2 / 26.5 / 26.5 %**
  (`campaign_v2/twostage_mixture/seed_023`, `hard_library/cull20` seeds 018/041,
  `equal_init/cull20/seed_041`). Even the *tight* finite-stream bound (Lorenz, log-mean source
  150→135 / sink 25→35 = **0.2706**) misses them — they are thermodynamically admissible numbers
  from bad REFPROP D₂O mixing rules, so **no correct bound can catch them.** The real filter is
  the empirical `ETA_CEIL = 0.135` mask, which is re-declared as a bare literal in
  `viz/{ablation_plots,cost_axis_plots,bottleneck_sufficiency,kernel_alignment,learning_curves}.py`
  — five copies, and only 0.2 pp above the best real fluid, so a genuine 13.6 % fluid would be
  silently masked as an artifact. Define it once and widen it before the next campaign.
- **`viz/figures/ratio_sweep/ratio_sweep.png` is STALE** (2026-07-27, pre-fix, from `bench/prepinch`).
  Its `final_pc50`/`final_pcfree` trees are gone, so `ratio_sweep.py` can't regenerate it.
  `scratchpad/ratio_sweep_prefix.py` (which rendered `viz/figures/ratio_sweep_prefix/`) was lost
  with its scratchpad; re-create it by pointing `ratio_sweep.py`'s tree constants at `bench/prepinch`.
- **"Screening" means TWO UNRELATED THINGS — never write the bare word.** (1) A **property
  screen**: one lab-scale determination of one chemical's properties (a call of M; what
  `n_lab_screens`, `n_loop_screens`, the `screens` column, and `lab_cost` count/price).
  (2) **Forward screening**: the `step8_proposal="screen"` *proposal strategy* — `_propose_by_cei`'s
  Monte-Carlo candidate pool, the ablation counterpart to inverse design. They are orthogonal:
  the forward-screening strategy performs property screens, and so does inverse design. Say
  "property screen" for cost/counting and "forward-screening proposal (`step8_proposal=screen`)"
  for the strategy.
- **`step8_proposal` now DEFAULTS to `inverse` (flipped 2026-07-31).** It defaulted to
  `"screen"`, which is why `bench/overnight` — the campaign behind every current figure —
  silently ran the ablation. The forward-screening path is retained but **deprecated**: it logs
  a warning at Step-8 entry, and it is not a like-for-like ablation as written (near-equimolar
  candidate pool; ~2 900 uncounted, uncharged property screens per run). Pinned by
  `tests/test_targeting.py::test_step8_defaults_to_the_papers_inverse_design`. **Every existing
  bench tree predates the flip**, so re-check `step8_proposal` in each `summary.txt` rather than
  assuming the default.
- **`step8_proposal`: forward screening (`"screen"`) is the ABLATION, `inverse` is the paper's
  method.** `main.tex` §Ablations lists the three arms as "one-stage / forward-screened cEI
  (*what Step 8 actually does*) / inverse design (*what the paper claims*)". The methodology
  (`main.tex` §Two-Stage Overview + §Targeting) is the inverse path: cEI over property space →
  p\* → GPR1 targeting performs **a small number** of property screens (`target_budget=3` per
  realisation), and those *are* charged (`twostage.py:580`). So under the methodology property
  screening runs ≈3 per SCBO, ≈180 per run — not the ≈2 900 property screens that the
  forward-screening ablation performs via `_propose_by_cei`'s `n_screen=64` Monte-Carlo pool.
  **`bench/overnight` — the definitive campaign behind every current figure — ran the
  forward-screening ablation**, and its Step-8 property screens are neither counted nor charged.
- **Property-screen bookkeeping (fixed 2026-07-30).** `n_lab_screens` is STAGE-1 ONLY in both modes —
  `twostage.py:302` reads the counter *before* Step 8 — so it alone cannot re-cost a run whose
  screening is interleaved. Loop screens are now carried by a per-row **`screens` column** in
  `scbo_results.csv` (delta since the previous row, `common.py::RunWriter._take_screens`), plus
  an `n_loop_screens:` summary note. Full cost path = `(n_lab_screens + cumsum(screens))·lab_cost
  + k·process_cost`. **Trees written before this date have no `screens` column**;
  `ratio_sweep_fixedbudget.py::_cost_path` falls back to the offset alone, which is exact for
  `bench/overnight` (its loop screens were never recorded) and understates any `inverse` run.
  **Since 2026-08-07 the column IS the charging path**, not just a log: `RunWriter.record`
  bills `lab_cost × screens` per row and `flush_screens()` catches trailing ones, so a chemical
  is billed exactly once wherever it entered. The old separate `writer.add_cost(...)` for
  targeting screens was deleted — keeping both double-billed. Note `realize_candidate` reaches a
  PURE critical point via `pure_critical_properties` (HEOS), which is **not** a screen, so
  two-stage's Stage 1 asks `thermo.critical_properties` explicitly to register the initial
  design's chemicals; re-asking is free because the counter keys on distinct chemicals.
- **A property screen = one DISTINCT chemical, not one lookup** (fixed 2026-07-30,
  `thermo._mark_screened`).
  It is *finding out a chemical's properties*, so re-reading one already in `D_cp` is free.
  The pipelines do this routinely — realizing a Stage-1-screened fluid for its SCBO run, and the
  nearest-fluid pick after inverse-design targeting, both re-derive a known critical point — and
  counting those repeats inflated `L` by ~1 per evaluation. Keyed on `(fluid1, fluid2, x1)`;
  a reversed pair `(B,A,1-x)` would count twice, but `mixture_key_canonical` upstream prevents it.
- **Never let the two arms build their own initial designs.** Both must call
  `common.initial_design`. Two "identical-looking" LHS draws are not identical: `random(5)` is
  not the first 5 rows of `random(20)`, because LHS stratifies over the number of points asked
  for. That single detail put the arms on disjoint starting fluids and produced the entire
  measured mixture gap in `bench/hpc_campaign`. Pinned by
  `test_a_five_point_lhs_is_not_the_first_five_of_a_twenty_point_lhs`.
- **`cost_budget` is a resource pot, not an evaluation quota for two-stage.** One-stage performs
  exactly `cost_budget` evaluations; two-stage performs however many fit after its screens are
  paid for, decided *during* the run. Do not reintroduce any pre-computed evaluation count —
  `test_onestage_spends_exactly_its_resource_pot` and the smoke at `lab_cost=5` guard this.
- **One-stage DOES pay for property screens (changed 2026-08-07).** It buys exactly one per
  chemical it simulates — determining a chemical's properties is a prerequisite for simulating
  it — so `n_init` at init and 1 per proposal. Two-stage buys far more (150 at init, then 3 per
  proposal), and *that* is the difference being measured. The old rule ("one-stage performs NO
  property screens; its lookups are inside `process_cost`") silently handed one-stage free
  property knowledge and is **dead**: it no longer uses `log_screens=False`, and
  `viz/ratio_sweep_fixedbudget.py::_arm` no longer zeroes its price. One-stage still never
  inspects properties to *choose* its next candidate (its GP is over the one-hot alone) — it
  pays for knowledge it needs, not knowledge it exploits.
  ⚠ `realize_candidate`'s PURE path goes through `pure_critical_properties` (HEOS), which does
  **not** register a screen, so it calls `thermo.mark_screen` explicitly. Without that, pure mode
  would be silently free in both arms.
- **Mixtures are REFPROP-only.** A pair REFPROP can't evaluate is skipped (`simulator.can_evaluate`).
- **`chem_representation="onehot"` MUST stay byte-identical.** `feature_matrix` returns exactly
  `torch.eye`, `snap_selection(representation="onehot")` calls the untouched `snap_to_mixture`,
  and `initial_design` snaps in fluid-index space regardless of representation — so the default
  arm reproduces every historical result. If the golden values or
  `test_onehot_feature_matrix_is_exactly_the_identity` ever move, the ablation has leaked into the
  baseline. The `Candidate` field is `x_feat` (was `x_onehot`) — it is a one-hot row under the
  default and a descriptor blend under `"descriptor"`; nothing downstream treats it as one-hot.
- **Descriptor CSVs are regenerated, not hand-edited.** Edit `data/fluid_smiles.csv`, then re-run
  `scripts/compute_descriptors.py` (needs RDKit, `requirements-dev.txt`) to rebuild
  `data/fluid_descriptors.csv`. A fluid missing from the descriptor CSV raises loudly
  (`descriptor_matrix`), never silently zero-fills.
- Colors: `viz/style.py::STAGE_COLOR` — one-stage `#2a78d6` (blue), two-stage `#1baf7a` (aqua).
- Results dashboard (private artifact, refreshed from `bench/overnight`):
  https://claude.ai/code/artifact/ebdd9ad2-52fe-45f8-bb5e-3780fb1b75fd

## 8. Bench tree inventory

- **NO CURRENT DEFINITIVE TREE.** Every tree below predates the 2026-08-07 cost model (§4), so
  none of them can answer "is it worth paying to look up a chemical's properties?". The campaign
  to run is `scripts/hpc/campaign.pbs -J 1-200 -v N_SEEDS=50` after the `radius_norm` sweep
  (`scripts/sweep_radius.sh`).
- `bench/hpc_campaign` — former definitive (2026-08-06). All 4 arms × 50 seeds on the corrected
  orientation + uniform-composition init, `step8_proposal=inverse`. **Superseded twice over**:
  its arms drew disjoint initial designs (§4 warning), and it predates the re-specified cost
  model (one-stage billed nothing for screens; two-stage screened ~45 up front, not 150). Still
  the source for the property-space coverage measurements behind the `radius_norm` sweep.
- `bench/inverse50` — paper's inverse-design method at budget 50 (2026-07-31); two-stage arms only.
  **Superseded**: its one-stage partner (`bench/overnight`) predates the orientation fix, so the
  cross-arm comparisons drawn from it are void. Mechanism findings (candidate starvation) stand.
- `bench/overnight` — former "post-fix definitive" (budget 50, free property screening; two-stage
  arm = forward-screening ablation, the *default* at the time — see §7). **Superseded**: pre-dates
  the orientation and init fixes. Retain only as the forward-screening ablation record.
- `bench/prepinch` — **PRE-FIX** definitive campaign + all ratio trees. Stale-figure source.
- `bench/final*` — post-fix CORE campaign (budget 20, `lab_cost=1`; two-stage eval-count confounded).
- `bench/full2`, `full3`, `cost0xx`, `cov08/40`, `relax01*` — earlier exploratory experiments.
