# The Membrane Case Study: Methodology

*Companion document to the ORC working-fluid study. Problem from Hammond et al.,
"Exploiting Separability in Multi-Scale Grey-Box Bayesian Optimization" (arXiv 2608.03045),
Appendix A.12, run here as a documented "shaped variant" (§6). Results tree:
`bench/membrane_v1`; system code: `orc_bo/systems/membrane.py`; library generator:
`scripts/make_polymer_library.py`; tests: `tests/test_membrane.py`.*

---

## 1. The engineering problem

A gas-separation membrane is a thin polymer film: a gas mixture is pressed against one side,
and the wanted species passes through faster than the unwanted one. Designing the process
means choosing two very different kinds of variables at once:

- **The material** — which polymer the film is made of, described by two structural
  descriptors: fractional free volume FFV ∈ [0.1, 0.3] (empty space between chains) and
  chain spacing d ∈ [3, 8] Å.
- **The module** — membrane area A_m ∈ [10, 1000] m², film thickness δ ∈ [0.1, 10] µm, and
  transmembrane pressure difference Δp ∈ [1, 20] bar.

The material's descriptors determine three **properties** through a known nonlinear map
(the analytic stand-in for a molecular simulation or ML property predictor):

| property | formula | meaning |
|---|---|---|
| permeability | P_A = 1000·exp((FFV−0.15)/0.05)·(1+0.1d) | how fast gas crosses (exponential in free volume) |
| selectivity | α = 50·exp(−(FFV−0.15)/0.1)·exp(−(d−5)²/4) | how well it discriminates the two gases |
| strength | σ = 100·(0.4−FFV)·(10−d) | mechanical load the film survives |

The permeability/selectivity pair encodes the **Robeson upper bound**: raising FFV makes the
polymer more permeable but less size-discriminating, so no material is simultaneously
excellent at both. Selectivity also peaks at an ideal chain spacing d ≈ 5 Å.

Given a material, the module problem is: maximize

> objective = w·(gas recovered)·α − 0.1·A_m − 10·Δp,   gas recovered = J_A·A_m,
> flux J_A = P_A·Δp/δ · 10⁻¹⁰

subject to **g₁**: J_A ≥ minimum flux (a uselessly slow membrane is worthless) and
**g₂**: Δp·A_m/σ ≤ 100 (push too hard over too much area and the film bursts).

The whole problem is therefore a **composition**: material x → properties M(x) → best
achievable objective after optimizing the module. This is the same mathematical skeleton as
the ORC study (fluid → (T_c, P_c) → best efficiency after optimizing pressures); only the
physics differs.

## 2. The discrete library and blends

The search space is a **library of 160 base polymers** — 160 quasi-random (Sobol) points in
the (FFV, d) box, committed as `orc_bo/data/polymer_library.csv`. Two modes:

- **Pure**: choose one library polymer.
- **Mixture**: choose a binary **blend** — two polymers with mixing fraction x₁; the blend's
  descriptors are the convex combination x₁·(FFV₁,d₁) + (1−x₁)·(FFV₂,d₂). Polymer-blend
  membranes are standard practice; mathematically this mirrors the ORC mixtures exactly
  (linear in the mixing fraction, nonlinear once pushed through the property map).

Two engineering choices make the library a *designed instrument* rather than a random one
(both verified by exact enumeration, possible because everything is analytic):

1. **A hole where the best materials would be.** No pure polymer is sampled in the
   high-performance region (FFV > 0.24 and 4.2 < d < 5.8). Real polymer families cluster and
   leave gaps; blends interpolate into them. Consequence: best pure polymer = **1367.4**,
   best binary blend = **1562.0** (+14.2%; exact closed-form inner solve — the library
   script's grid solve had reported 1361.5 / 1545.3) — *the optimum is only reachable by blending*, so
   the mixture machinery is forced to earn its keep.
2. **A genuinely infeasible region.** Under the shaped minimum-flux threshold, **53 of the
   160 polymers (33%) are infeasible at every module setting** — low-FFV materials simply
   cannot pass enough gas. The "which materials are dead?" classifier has a real boundary
   to learn.

## 3. The two pipelines under comparison

Both pipelines get an identical resource pot: 5,000 units = **100 simulations** at 50 units
each, where one "simulation" = fully optimizing the module (A_m, δ, Δp) for one candidate
material and reporting the best objective. A **property screen** — one evaluation of the
property map for one material — is logged separately and is free in the base campaign
(`lab_cost = 0`); a price sweep re-charges it afterwards.

**One-stage** (knowledge-free baseline): a Gaussian process directly over the 160-way
one-hot encoding of the library (blends are convex combinations of one-hot rows). It
simulates 20 random initial candidates, then repeatedly proposes the candidate maximizing
expected improvement, simulates it, and updates. It never looks at a property.

**Two-stage** (the architecture under test): first *screens the entire pool* — measures
(log₁₀ P_A, α) for 150 candidate materials — then works in **property space**:

- **GPR1 (realization)** learns material → properties, and inverts it: given a property
  target, which blend lands nearest?
- **GPC1 (reachability, P_reach)** learns which property targets any material can reach —
  here, the region under the Robeson frontier.
- **GPR2 (performance)** learns properties → objective from the simulations done so far.
- **GPC2 (validity, P_valid)** learns which materials survive operation (the 33% dead zone).
- **Proposals (inverse design)**: choose the property target p* maximizing
  P_reach·P_valid·EI, realize it as a concrete blend via targeted screening (~3 extra
  screens per proposal), and simulate the result.

Its initial design simulates only **10** materials, chosen by greedy maximin spread in
measured property space (coverage for the models), keeping 90 simulations for guided
proposals. The init sizes (20 vs 10) are architectural: one-stage starts blind and needs a
broad random sample; two-stage already knows everyone's properties and is deliberately
simulation-frugal — the trait that matters when screens cost money.

Both arms register every screen through the same counter, and every simulation costs the
same; per-row logging lets any trajectory be re-priced at nonzero screen cost afterwards.

## 4. The inner optimizer

For each candidate material, the module (A_m, δ, Δp) is optimized by the same trust-region
constrained Bayesian optimizer (SCBO) used for the ORC pressures — dimension 3, two
constraints, area and thickness searched in log-scale. The code is literally the same
extracted core (`run_scbo`); only the bounds, objective, and constraints are supplied by the
membrane system. Feasible objectives can be negative (costs can exceed recovery), so
infeasibility is reported as a sentinel value (−300), not as "objective ≤ 0".

## 5. Validation against ground truth

Because the property map and module model are closed-form, the case study has something the
ORC study cannot offer: **exactly known answers**.

- Enumeration over all 160 pures and all 12,720 pairs × compositions gives the true optima
  (pure 1367.4, blend 1562.0, exact solver) that campaign results are measured against.
- A fidelity test evaluates our white-box model at Hammond's ORIGINAL constants and
  operating point and reproduces his published optimum (J* = 10.997 at A_m=10, δ=0.1, Δp=1)
  before any shaping is applied.

## 6. The shaped variant (documented deviations from the published problem)

As published, A.12 cannot discriminate material-search methods, for two reasons found by
direct calculation:

1. **The material is worth 0.03% of the objective.** A unit conversion (Barrer → SI,
   ×10⁻¹⁰) leaves the recovery term at ~3×10⁻³ against cost terms of ~11 at the paper's own
   optimum. The best and worst materials differ by 3 parts in 10,000 — real, but invisible
   to any statistical comparison. (Hammond's purpose — testing whether one solver finds a
   well-defined optimum — is unaffected by this flatness, which is presumably why it went
   unnoticed; the tiny term still uniquely pins the optimum's location.)
2. **No polymer is ever infeasible** at the published flux threshold, so a validity
   classifier has nothing to learn.

The shaped variant changes exactly two constants, both config-pinned and test-guarded:
recovery weight **w = 1000** (paper: 1) and minimum flux **4×10⁻⁵** (paper: 10⁻⁶). After
shaping, material choice swings the objective from −157 to +1361 (pures) and 33% of the
library is genuinely dead. The physics, equations, constraint structure, and bounds are
untouched, and the original-constants fidelity test (§5) still passes.

## 7. Experimental protocol and headline results

Four arms (one/two-stage × pure/mixture), 50 seeds each, 100 simulations per seed, free
screens, identical settings otherwise. Results (`bench/membrane_v1`, all 200 seeds
complete):

| paired two-stage − one-stage | eval 20 | eval 60 | eval 100 |
|---|---|---|---|
| pure | +104 (p=8×10⁻⁸) | +119 (p=2×10⁻⁹) | +58 (p=2×10⁻¹¹, 43/50 wins) |
| mixture | +134 (p=1×10⁻⁶) | +98 (p=1×10⁻⁸) | **+95 (p=8×10⁻⁸, 40/50 wins)** |

- Two-stage leads at every checkpoint in both modes, and the gap **does not decay** with
  budget (unlike every ORC campaign).
- Mechanism: **blend exploitation**. Two-stage escapes the pure-polymer ceiling in 48/50
  seeds (one-stage: 25/50); its median run reaches 1480 vs one-stage's 1370 — one-stage's
  median is essentially *stuck at the pure ceiling*. Two-stage's best seeds reach 1544.8,
  i.e. within 1.1% of the true blend optimum (1562.0, exact solver).
- The win is not an initialization artifact: two-stage's 10-simulation init is *worse* than
  one-stage's 20 (median best 1219 vs 1250; only 49% feasible). Its lead is built by
  informed selection at matched spend (+98 at 10 evaluations each) and by guided proposals
  (its first ten proposals gain more than one-stage's second ten random draws), and is then
  defended against one-stage's faster late gains for the remaining 80 evaluations.
- Two-stage's information machinery was demonstrably active: median 238 loop screens per
  mixture run, zero starved seeds.

---

## 8. Parallels to the ORC case study

The two case studies run the **same code** on the same architecture — everything
domain-specific enters through one interface (the System seam), and byte-identity tests
guarantee the ORC results are untouched by the generalization. Component by component:

| component | ORC study | membrane study |
|---|---|---|
| outer choice | working fluid (61 library fluids) | polymer (160 library polymers) |
| mixture | binary zeotropic mixture, mole fraction x₁ | binary polymer blend, mixing fraction x₁ |
| targeted properties | (T_c, P_c), critical point | (log₁₀ P_A, α), transport properties |
| measurement map M | REFPROP / CoolProp lookup | Hammond's analytic structure→property map |
| one property screen | one lab-scale characterization | one simulation/ML property prediction |
| inner problem | 2-D: evaporating & condensing pressure | 3-D: area, thickness, pressure difference |
| inner constraints | pinch (×2) + pressure ordering | minimum flux + mechanical stability |
| objective (η column) | thermal efficiency η | shaped recovery-minus-cost score |
| reachability boundary (GPC1) | implicit envelope of the fluid cloud | the Robeson upper bound (named physical law) |
| validity (GPC2) | pinch-infeasible fluids (~10–40%) | dead low-flux polymers (33%, by design) |
| validity predicate | η > 0 | objective above the −300 sentinel |
| ground truth | Chys et al. Table 4 (≈0.11 pp agreement) | exact enumeration + Hammond's published optimum |
| cost model | identical: 100 sims × 50 units, screens logged and re-priceable | identical |

### 8.1 Surrogate inputs and outputs, side by side

Every Gaussian process in both studies consumes and produces the same *kinds* of object; only
the library size and the physical meaning of the quantities change. Properties and operating
variables are min–max normalized before entering any model, so what matters below is which
physical quantities go in and come out, not their units.

| surrogate | input → output | ORC | membrane |
|---|---|---|---|
| **one-stage GP** (the entire baseline model) | which candidate → how well it performs | composition over the 61 fluids → thermal efficiency | composition over the 160 polymers → recovery-minus-cost score |
| **GPR1** - realization (the learned measurement map) | which candidate → its two properties | composition over the 61 fluids → critical temperature and critical pressure | composition over the 160 polymers → gas permeability and selectivity |
| **GPC1** - reachability | a pair of *wanted* properties → chance any real candidate has them | wanted critical temperature and critical pressure → probability some fluid or mixture provides them | wanted permeability and selectivity → probability some polymer or blend provides them (i.e. the Robeson upper bound) |
| **GPR2** - performance | a pair of properties → how well a candidate with those properties performs | critical temperature and critical pressure → thermal efficiency | permeability and selectivity → recovery-minus-cost score |
| **GPC2** - validity | a pair of properties → chance such a candidate actually operates | critical temperature and critical pressure → probability a workable cycle exists | permeability and selectivity → probability a workable module exists |
| **inner SCBO** - one model for the objective, one per constraint | operating conditions → performance, and each constraint | evaporating pressure and condensing pressure → thermal efficiency, plus the two heat-exchanger pinch margins and the pressure-ordering margin | membrane area, film thickness and transmembrane pressure difference → score, plus the gas-flux margin and the mechanical-stability margin |

Training data behind each model (identical rules in both studies):

- **one-stage GP** — every candidate it has simulated, with its objective. Grows by one row
  per evaluation.
- **GPR1 (realization)** — every candidate whose properties have been *screened* (the whole 150-point
  initial pool, plus ~3 per proposal from targeted screening). This is the model the
  screening budget actually buys; it is refit once per targeting round.
- **GPC1 (reachability)** — the asked property targets with their reached/missed labels, **plus every
  measured property point as a positive** (a realizable candidate sits exactly there, so
  that point is reachable by construction).
- **GPR2 (performance)** — only *valid* simulated outcomes (≥3 required), since the infeasibility sentinel
  is a marker, not a performance value.
- **GPC2 (validity)** — all simulated candidates, labelled valid/invalid; trains only when both classes
  are present.

Four consequences worth stating explicitly:

1. **Only the realization model takes chemical identity as input.** Every other two-stage
   model works purely in the two-property space, which is why the machinery transferred to
   the membrane without modification: the two properties changed meaning (critical point ->
   permeability and selectivity), not role.
2. **The one-stage model is the only one whose input grows with the library** (61 fluids ->
   160 polymers). It sees a candidate only as an identity, with every distinct candidate
   exactly equidistant from every other, so it cannot generalize across chemistry at all: it
   learns each fluid or polymer independently. That is the structural disadvantage the
   property stack is meant to remove, and the reason the two studies' verdicts differ is
   *not* this encoding (common to both) but whether generalizing across chemistry is needed
   to find good candidates.
3. **Mixtures and blends enter every model identically** — as the composition-weighted
   average of their two components' inputs, in both the identity space and the property
   space.
4. **The only property-space deviation between the studies is a transform**: the membrane
   takes the logarithm of permeability before normalizing, because permeability spans a
   76-fold range across the design box and plain min–max scaling would squash that axis. ORC
   uses critical temperature and critical pressure directly.

The proposal step is likewise shared: inverse design looks for the pair of properties that
maximizes (chance a real candidate has them) × (chance it operates) × (expected improvement
in performance) — the reachability, validity and performance models multiplied together —
searched over a dense grid of the same two-property box in both studies. The winning
property target is then handed to the realization model, which finds the fluid mixture or
polymer blend that comes closest to it.

**The contrast is the finding.** On ORC, good fluids are *dense*: ~half of random initial
draws land above 10.5% efficiency, and the best materials form a broad band. Direct search
finds them without help, and the 150 free screens are worth nothing — a conclusion now
established three ways (full library, two culled libraries, and an equal-start ablation in
which both arms simulate the identical first ten fluids and still finish statistically
even). On the membrane, the landscape was engineered with a knowledge gap: a third of
materials are dead, no single material is near-optimal, and the optimum lies in a hole
only blends can reach. There the *same* information, at the *same* price, under the *same*
budget, wins by ~7% of objective value at p < 10⁻⁷ and finds the true optimum.

The paired case studies therefore make one claim together: **the value of a
property-screening stage is a property of the problem, not of the method** — it is
worthless when good candidates are dense and reachable by direct search, and decisive when
performance is concentrated behind a feasibility/knowledge barrier. A practitioner can
estimate which regime they are in (how often does a random candidate work? does the
optimum plausibly require combinations no single candidate achieves?) before paying for a
screening campaign — and the two-pipeline comparison provides the measurement instrument
when the answer is unclear.
