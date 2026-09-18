"""Two-stage property-targeting Bayesian optimization pipeline.

The two-stage method separates *where to look* (property space) from *how to operate*
(operating conditions):

Stage 1 - Targeting (Steps 1-6)
    Latin-hypercube initial mixtures are realized and their ``(Tc, Pc)`` recorded. Property
    targets are proposed and :func:`orc_bo.targeting.run_targeting` drives mixtures toward
    them. A **reachability** GP classifier then proposes additional space-filling targets
    until ``required_valid_init`` targets have been *reached*.

Stage 2 - Realization (Step 7) and exploitation (Step 8)
    The earliest reached targets are handed to SCBO, which optimizes operating conditions
    for each realized mixture. A bounded cEI loop then continues proposing mixtures, weighted
    by **reachability**, until the system budget or failure allowance is exhausted.

Terminology - "feasibility" is deliberately split into three precise notions; the codebase
uses these words consistently:

* **Reachability** (property-space feasibility): whether some realizable fluid/mixture lies
  within ``radius_norm`` of a target point in normalized ``(Tc, Pc)`` space. Modelled by the
  *reachability* GP classifier **GPC1** (``P_reach``; variables ``gpc1_model``/``gpc1_lik``);
  its labels come from :func:`orc_bo.targeting.success_mask`. NOTE: the historical field
  ``required_valid_init`` and log phrase "valid targets" both refer to *reachability* (a
  target was reached), NOT to validity below.
* **Validity** (operability feasibility): whether a fluid/mixture admits at least one ORC
  operating point that satisfies the constraints, i.e. SCBO returns a positive efficiency.
  Modelled by the *validity* GP classifier **GPC2** (``P_valid``; variables
  ``gpc2_model``/``gpc2_lik``).
* **Constraint feasibility** (operating point): whether a specific ``(p_evap, p_cond)``
  satisfies the pressure-ordering and pinch constraints. This is the SCBO inner-loop notion
  (see :mod:`orc_bo.scbo`); a fluid is *valid* iff at least one operating point is
  constraint-feasible.

This pipeline targets mixtures (the geometric projection produces binary mixtures). It
reuses the validated :mod:`orc_bo.targeting`, :mod:`orc_bo.scbo` and pipeline ``common``
building blocks. End-to-end mixture runs require the REFPROP backend; the plotting and
console-tee machinery of the original script is intentionally omitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

import torch
from scipy.stats import qmc
from torch.quasirandom import SobolEngine

from botorch.acquisition.analytic import LogExpectedImprovement

from ..config import AppConfig
from ..geometry import MixtureKey, format_mixture_name, mixture_key_canonical, snap_selection
from ..logging_setup import get_logger
from ..seeding import base_seed, derive_seed
from ..systems import System, build_system
from ..targeting import (
    PropNormalizer,
    fit_target_gp,
    gpc_predict_proba,
    greedy_maximin,
    run_targeting,
    success_mask,
    train_gpc,
)
from .. import thermo
from .common import (
    PHASE_INIT,
    PHASE_OPT,
    PHASE_TARGET,
    Candidate,
    Fluid,
    RunWriter,
    TKWARGS,
    format_run_header,
    initial_design,
)

logger = get_logger(__name__)

# Historical constant, retained for external readers; the pipeline itself now takes the
# property names from the active System (system.prop_names).
PROP_NAMES = ("Tc", "Pc")


def _resource_pot(config: AppConfig) -> float:
    """Total resource for the run, in lab-scale units.

    ``cost_budget`` is a count of process-scale evaluations, each costing ``process_cost``,
    so the pot is their product -- the same total one-stage is given. One-stage spends it
    entirely on simulations; two-stage spends part of it on property screens and therefore
    performs fewer simulations, which is the trade being measured.
    """
    return (config.bo.cost_budget or 0.0) * config.bo.process_cost


def _affords_simulation(writer: RunWriter, config: AppConfig) -> bool:
    """Whether another process evaluation still fits in what is left of the resource.

    Counts screens that have been performed but not yet billed, so a proposal cannot be
    simulated on resource its own screening has already consumed.
    """
    if config.bo.cost_budget is None:
        return True
    spent = writer.cost + writer.pending_screen_cost()
    return spent + config.bo.process_cost <= _resource_pot(config) + 1e-9


@dataclass
class TwoStageResult:
    """Summary of a two-stage run."""

    best_name: str
    best_eta: float
    n_scbo: int
    n_targets_satisfied: int
    outdir: Path


def _sample_band(
    n: int,
    tc_band: tuple[float, float],
    pc_bounds: tuple[float, float],
    *,
    lhs: bool = False,
    seed: int = 0,
) -> torch.Tensor:
    """Sample ``n`` property targets as real ``(Tc, Pc)`` within the operable band.

    ``Tc`` is drawn from ``tc_band`` and ``Pc`` from ``pc_bounds`` (the observed pressure
    range). Latin-hypercube stratification (``lhs=True``) is used for the few initial
    targets; plain uniform sampling for the many GPC-refill candidates.
    """
    if lhs:
        u = torch.tensor(qmc.LatinHypercube(d=2, seed=seed).random(n=n), **TKWARGS)
    else:
        u = torch.rand(n, 2, **TKWARGS)
    tc = tc_band[0] + u[:, 0] * (tc_band[1] - tc_band[0])
    pc = pc_bounds[0] + u[:, 1] * (pc_bounds[1] - pc_bounds[0])
    return torch.stack([tc, pc], dim=1)


def _reachability_training_set(
    asked_targets_real: torch.Tensor,
    labels: torch.Tensor,
    p_real: torch.Tensor,
    normalizer: PropNormalizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training data for the reachability GPC (GPC1).

    Asked property targets carry their reached/missed labels; every empirically measured
    property point is added as a positive example, since a realizable fluid sits exactly
    there and the point is therefore reachable by construction.
    """
    x = torch.cat([
        normalizer.to_norm(asked_targets_real, clip=False),
        normalizer.to_norm(p_real, clip=False),
    ])
    y = torch.cat([labels, torch.ones(p_real.shape[0], 1, **TKWARGS)])
    return x, y


def run_twostage(
    csv_path: Path,
    mode: str = "mixture",
    n_init: int = 5,
    scbo_budget: Optional[int] = None,
    outdir: Path = Path("runs/twostage"),
    config: Optional[AppConfig] = None,
    system: Optional[System] = None,
) -> TwoStageResult:
    """Run the two-stage pipeline and return a result summary.

    Parameters
    ----------
    csv_path:
        Dataset CSV listing candidate fluids.
    mode:
        Retained for CLI symmetry; the two-stage pipeline operates on mixtures.
    n_init:
        Number of Latin-hypercube initial mixtures.
    scbo_budget:
        Step-8 cEI budget (number of exploitation proposals). This is the ``--scbo-budget``
        CLI flag; when ``None`` it falls back to ``config.twostage.system_budget``. Note the
        total number of SCBO evaluations is roughly ``required_valid_init`` (Step 7) plus this.
    outdir:
        Output directory; a ``seed_XXX`` subdirectory is created within it.
    config:
        Application configuration; defaults to :class:`AppConfig` defaults.

    Returns
    -------
    TwoStageResult
        Best mixture found, its efficiency, and run statistics.
    """
    config = config or AppConfig()
    system = system or build_system(config)   # the case study; ORC by default
    ts = config.twostage
    if scbo_budget is None:
        scbo_budget = ts.system_budget
    seed = base_seed()
    subdir = Path(outdir) / f"seed_{seed:03d}"

    fluids = system.load_library(Path(csv_path))
    t_dim = len(fluids)
    # GP feature matrix (row j = fluid j): identity for one-hot, the normalised descriptor
    # matrix for the ablation. GPR1 maps this representation -> property space, so descriptors
    # give it structure to generalise over instead of orthogonal corners. Named ``onehot`` for
    # continuity with the many call sites that thread it; its width drives every derived bound.
    onehot = system.feature_matrix(fluids, config)
    simulator = system.make_simulator(config)
    logger.info(
        "Two-stage: %d fluids | n_init=%d n_targets=%d required_valid_init=%d radius_norm=%.3f "
        "gpc_max_rounds=%d scbo_budget=%d failure_allowance=%d scbo_max_retries=%d | backend=%s seed=%d",
        t_dim, n_init, ts.n_property_targets, ts.required_valid_init, ts.radius_norm,
        ts.gpc_max_rounds, scbo_budget, ts.failure_allowance, config.bo.scbo_max_retries,
        config.thermo.backend, seed,
    )

    evaluated_mixtures: Set[MixtureKey] = set()
    metadata: List[MixtureKey] = []
    p_rows: List[List[float]] = []
    # Chemicals whose properties came back, aligned row-for-row with p_rows/metadata.
    screened: List[Candidate] = []

    # ---- Stage 1, Step 1-5: characterise the whole initial pool ----
    # Both pipelines read the SAME pool from common.initial_design at a given seed. Two-stage
    # screens all of it; one-stage takes the leading slice, so one-stage's chemicals are a
    # strict SUBSET of these. The arms do not simulate the same fluids -- two-stage deliberately
    # simulates fewer, having spent the difference on knowing more.
    thermo.reset_screen_count()  # count Stage-1 lab-scale screens for the cost-weighted budget
    # Screen the WHOLE pool -- n_take=None. This is two-stage's opening purchase of
    # information: it characterises `n_screen_init` chemicals cheaply and will simulate only a
    # small, well-spread subset of them. One-stage draws the leading slice of this same pool,
    # so its chemicals are a strict subset of these.
    init_design = initial_design(mode, fluids, onehot, config, seed, None, evaluated_mixtures,
                                 realize=system.realize)
    for cand in init_design:
        # Register the property screen for this chemical through the system's measurement
        # map (for ORC: thermo.critical_properties -- realize_candidate reached a PURE
        # critical point through the HEOS path, which is not a screen, so ask explicitly;
        # re-asking an already-known chemical is free, the counter keys on distinct
        # chemicals). A failed measurement is still CHARGED -- lab effort was spent asking --
        # but yields no properties, so the candidate is dropped.
        props = system.measure((cand.j1, cand.j2, cand.x1), fluids, config)
        if props is None:
            logger.warning("Init screen failed for %s", cand.name)
            continue
        screened.append(cand)
        metadata.append((cand.j1, cand.j2, cand.x1))
        p_rows.append([float(v) for v in props])
    if not p_rows:
        raise RuntimeError("No initial candidate could be screened; check the backend")
    p_real = torch.tensor(p_rows, **TKWARGS)

    normalizer = PropNormalizer(system.prop_names)
    normalizer.fit_from_real_points(p_real)

    # Target-sampling box in real property units. The system supplies it (the ORC
    # implementation carries the historical Tc-band logic; the membrane spans the observed
    # ranges), so the pipeline holds no property semantics of its own.
    tc_band, pc_bounds = system.target_band(normalizer, config)

    # ---- Step 6 (phase TARGET): seed the reachability GPC -- for FREE ----
    # Property targets are drawn and labelled reached/missed against the chemicals already
    # screened above. No targeting run, so no additional property screens: with the pool in
    # hand we already know which parts of property space are reachable, and paying to
    # rediscover that would double-charge the same information.
    asked_targets_real = _sample_band(ts.n_property_targets, tc_band, pc_bounds, lhs=True, seed=seed)
    flags, _, _ = success_mask(
        normalizer.to_norm(p_real, clip=False),
        normalizer.to_norm(asked_targets_real, clip=False), ts.radius_norm,
    )
    # labels track REACHABILITY (a target was reached), not validity (operability). Both
    # classes need to be present or the GPC is a one-class classifier and undefined.
    labels = torch.tensor([[1.0 if f else 0.0] for f in flags], **TKWARGS)
    num_reached = int(sum(flags))
    logger.info("[%s] %d of %d property targets reached by the %d screened chemicals",
                PHASE_TARGET, num_reached, len(asked_targets_real), len(screened))

    # ---- Cost accounting: Stage-1 screening is already spent ----
    # There is no up-front split of the resource any more. Screens performed DURING the run
    # also come out of the pot, so how many simulations are affordable is not knowable before
    # the run starts -- nothing may depend on a pre-computed count. Both phases below simply
    # ask whether the next simulation still fits.
    n_lab = thermo.screen_count()
    cost_offset = config.bo.lab_cost * n_lab if config.bo.cost_budget is not None else 0.0
    if config.bo.cost_budget is not None:
        logger.info("Resource pot %.1f units (%.1f evals x %.0f); Stage-1 L=%d screens "
                    "already spent (%.1f units)",
                    _resource_pot(config), config.bo.cost_budget, config.bo.process_cost,
                    n_lab, cost_offset)

    # ---- Step 7 (phase INIT): simulate a SUBSET of the screened chemicals ----
    n_sim_init = min(ts.required_valid_init, len(screened))
    if ts.init_selection == "nested":
        # Equal-start ablation: simulate the FIRST n_sim_init pool chemicals -- the exact
        # set one-stage simulates at the same n_init (the shared pool nests, so the slices
        # coincide). Both arms' INIT phases are then identical by construction; any
        # post-init divergence is the value of the screens + property-space machinery.
        init_cands: List[Candidate] = list(screened[:n_sim_init])
        logger.info("[%s] simulating the first %d of %d screened chemicals (nested / "
                    "equal-start)", PHASE_INIT, len(init_cands), len(screened))
    else:
        # "maximin" (historical default): with the properties of `n_screen_init` chemicals
        # in hand, spend the few affordable simulations on a set that COVERS property space
        # rather than on wherever the random draw happened to land -- coverage for the GPs,
        # at the price of a lower-quality initial incumbent.
        p_norm_screened = normalizer.to_norm(p_real, clip=False)
        chosen_pts = greedy_maximin(None, p_norm_screened, k=n_sim_init)
        # Map the chosen property points back to their chemicals (nearest row, each once).
        init_cands = []
        taken: Set[int] = set()
        for pt in chosen_pts:
            d = torch.norm(p_norm_screened - pt.unsqueeze(0), dim=-1)
            for idx in torch.argsort(d).tolist():
                if idx not in taken:
                    taken.add(idx)
                    init_cands.append(screened[idx])
                    break
        logger.info("[%s] simulating %d of %d screened chemicals (maximin spread in "
                    "property space)", PHASE_INIT, len(init_cands), len(screened))

    best_eta = -float("inf")
    best_name = "(none)"
    n_scbo = 0
    scbo_props: List[List[float]] = []
    scbo_eta: List[float] = []
    # We track ONLY the fluids that have undergone the expensive cycle simulation (SCBO).
    # This is distinct from `evaluated_mixtures`, which is a massive list of every fluid 
    # that was screened during the cheap targeting phase. Allowed to simulate 
    # a fluid that was already screened in the cheap targeting phase. 
    # If we blocked all cheaply-screened fluids, the main loop would quickly run out of 
    # viable candidates (starvation) and fail to spend its simulation budget.
    scbo_keys: Set[MixtureKey] = set()
    header = format_run_header(config, stage="twostage", mode=mode, seed=seed,
                               n_init=n_init, scbo_budget=scbo_budget)
    with RunWriter(subdir, header=header, cost_offset=cost_offset,
                   process_cost=config.bo.process_cost,
                   lab_cost=config.bo.lab_cost,
                   prop_cols=system.prop_cols, op_cols=system.op_cols) as writer:
        order = 0
        for cand in init_cands:
            if not _affords_simulation(writer, config):
                logger.info("[%s] resource exhausted before the initial design was finished "
                            "(%.1f spent)", PHASE_INIT, writer.cost)
                break
            eta, *op_point = system.inner_optimize(cand, simulator, config.bo)
            order += 1
            n_scbo += 1
            scbo_keys.add(mixture_key_canonical(cand.j1, cand.j2, cand.x1))
            writer.record(PHASE_INIT, order, mode, cand, eta, *op_point)
            scbo_props.append([cand.tc, cand.pc])
            scbo_eta.append(eta)
            logger.info("[%s %d] %s: eta=%.5f", PHASE_INIT, order, cand.name, eta)
            if eta > best_eta:
                best_eta, best_name = eta, cand.name

        # ---- Step 8 (phase OPT): bounded cEI exploitation (EI x reachability x validity) ----
        best_eta, best_name, order = _exploitation_loop(
            writer, order, fluids, onehot, scbo_keys, evaluated_mixtures, metadata, p_real,
            normalizer, asked_targets_real, labels, simulator, config, best_eta, best_name,
            scbo_props, scbo_eta, system_budget=scbo_budget, mode=mode, system=system,
        )
        # Bill any screens performed after the last recorded row -- a proposal that was
        # screened but never simulated because the resource ran out. Spending them and
        # stopping is the honest accounting: the screening was really performed.
        trailing = writer.flush_screens()
        if trailing:
            writer.write_note(
                f"trailing_screens: {trailing} property screens were performed after the "
                "final evaluation and paid for without buying a simulation")
        # True total spend (the cost column cannot show trailing non-SCBO charges).
        writer.write_note(f"total cost spent: {writer.cost:.1f}")
        # The deprecation warning is logged at Step-8 entry, but the benchmark runner discards
        # worker logs, so record it where it survives in the results tree instead.
        if ts.step8_proposal != "inverse":
            writer.write_note(
                f"WARNING step8_proposal={ts.step8_proposal}: DEPRECATED forward-screening "
                "ablation, not the paper's inverse design. Near-equimolar candidate pool; "
                "its property screens are neither counted below nor charged."
            )
        writer.write_note(f"n_lab_screens: {n_lab}")  # Stage-1 screen count, for cost re-pricing
        # PROPERTY screens performed *during* Steps 7-8, i.e. after n_lab was taken. These are
        # the ones the `screens` column attributes per evaluation; the total is written here so
        # a run can be sanity-checked without re-reading the CSV. `step8_proposal=inverse`
        # charges them (they are already in the cost column); the forward-screening strategy
        # (`step8_proposal=screen`) does not, so re-pricing that arm must add them back.
        writer.write_note(f"n_loop_screens: {thermo.screen_count() - n_lab}")
        for note in system.reports(simulator):
            writer.write_note(note)

    result = TwoStageResult(
        best_name=best_name,
        best_eta=(best_eta if best_eta > -float("inf")
                  else system.infeasible_penalty(simulator)),
        n_scbo=n_scbo,
        n_targets_satisfied=num_reached,
        outdir=subdir,
    )
    logger.info("Two-stage complete: best %s eta=%.5f -> %s",
                result.best_name, result.best_eta, subdir)
    for note in system.reports(simulator):
        logger.info("%s", note)
    return result


def _exploitation_loop(
    writer: RunWriter,
    order: int,
    fluids: List[Fluid],
    onehot: torch.Tensor,
    scbo_keys: Set[MixtureKey],
    evaluated_mixtures: Set[MixtureKey],
    metadata: List[MixtureKey],
    p_real: torch.Tensor,
    normalizer: PropNormalizer,
    asked_targets_real: torch.Tensor,
    labels: torch.Tensor,
    simulator,
    config: AppConfig,
    best_eta: float,
    best_name: str,
    scbo_props: List[List[float]],
    scbo_eta: List[float],
    system_budget: int,
    mode: str = "mixture",
    n_screen: int = 64,
    system: Optional[System] = None,
) -> tuple[float, str, int]:
    """Step-8 probability-weighted cEI exploitation loop.

    Scores candidates by ``EI x P_reach x P_valid`` and SCBOs the best:

    * ``P_reach`` (**GPC1**, reachability) - GPC over property coordinates: P(a target here
      is reachable by some realizable mixture). Trained on asked targets plus measured
      property points as positives. Variables: ``gpc1_model``/``gpc1_lik``.
    * ``P_valid`` (**GPC2**, validity) - GPC over SCBO'd mixtures: P(a constraint-feasible
      operating point exists, i.e. eta > 0). Variables: ``gpc2_model``/``gpc2_lik``.
    * ``EI`` (**GPR2**, efficiency) - expected efficiency improvement from a GP of
      (property -> eta), fit on *valid* outcomes only. Variable: ``gpr2``.

    Two proposal strategies (``config.twostage.step8_proposal``; ablation pair):

    * ``"inverse"`` - **the method, and the default.** Inverse design: maximize the cEI over
      property space to get a target ``p*``, realize it via Stage-1 targeting, and SCBO the
      closest realized fluid (:func:`_propose_by_inverse_design`). Extra property screens are
      charged to the cost budget, and each ``p*`` outcome becomes a new reachability label, so
      the GPC is retrained every iteration.
    * ``"screen"``  - **DEPRECATED, ablation only.** Forward screening: Monte-Carlo sample
      chemical space, snap/realize, score the cEI at the candidates' actual properties, take
      the argmax (:func:`_propose_by_cei`). Retained so ``bench/overnight`` stays reproducible.
      As implemented it is not a like-for-like ablation: its candidate pool collapses to
      near-equimolar blends, and its ~2 900 property screens per run are neither counted nor
      charged. See :func:`_propose_by_cei`.

    Stops when the remaining resource no longer covers another process evaluation, or after
    ``failure_allowance`` consecutive invalid (no feasible operating point) evaluations;
    ``failure_allowance <= 0`` disables the latter so the resource is always spent in full.
    ``system_budget`` is only a fallback iteration cap for runs configured without a cost
    budget -- when one is set, the stop is purely a function of what is left in the pot.
    """
    ts = config.twostage
    if system is None:
        system = build_system(config)
    # GPC1 needs both classes present. Judge that on the FULL training set, not on the asked
    # targets alone: `_reachability_training_set` adds every measured property point as a
    # positive, so unreached targets (negatives) plus measured points (positives) is already a
    # well-posed two-class problem. Testing `labels.sum() <= 0` instead would skip Step 8
    # entirely whenever no target happened to be reached -- which is the NORMAL case at small
    # `radius_norm` (at 0.03 only ~4% of property space is within radius of a screened point,
    # so most seeds reach nothing) and would silently reduce two-stage to its initial batch.
    x_gpc, y_gpc = _reachability_training_set(asked_targets_real, labels, p_real, normalizer)
    if float(y_gpc.min()) == float(y_gpc.max()):
        logger.info("[%s] reachability labels are single-class; skipping Step 8", PHASE_OPT)
        return best_eta, best_name, order
    inverse = ts.step8_proposal == "inverse"
    if not inverse:
        # Surface the caveat in the run log, so a results tree carries it even when the
        # config header alone is read. See _propose_by_cei for the two handicaps.
        logger.warning(
            "[%s] step8_proposal=%r is the DEPRECATED forward-screening ablation, not the "
            "paper's inverse design. Its candidate pool is near-equimolar only, and its "
            "property screens are neither counted in n_lab_screens nor charged.",
            PHASE_OPT, ts.step8_proposal,
        )

    # GPC1 (reachability, P_reach): asked targets + measured positives. The training set was
    # already built above for the single-class check, so reuse it rather than rebuilding.
    gpc1_model, gpc1_lik = train_gpc(x_gpc, y_gpc, steps=ts.gpc_steps, lr=ts.gpc_lr)

    budget = system_budget
    failures = 0
    while ts.failure_allowance <= 0 or failures < ts.failure_allowance:
        # Resource-driven stop: screens charged mid-loop shrink what is left, so the number of
        # affordable simulations is only knowable now, not up front. ``system_budget`` is the
        # fallback iteration cap for runs with no cost budget at all.
        if config.bo.cost_budget is not None:
            if not _affords_simulation(writer, config):
                logger.info("[%s] resource exhausted (%.2f of %.1f spent); stopping",
                            PHASE_OPT, writer.cost, _resource_pot(config))
                break
        elif budget <= 0:
            break
        # (Re)train GPC2 (validity, P_valid) and GPR2 (efficiency) from accumulated outcomes.
        gpc2_model = gpc2_lik = gpr2 = None
        if scbo_props:
            props_t = normalizer.to_norm(torch.tensor(scbo_props, **TKWARGS), clip=True)
            # validity: a feasible operating point exists. The predicate is the system's
            # (ORC: eta > 0; membrane: eta above its infeasibility sentinel, since feasible
            # objectives there can be negative).
            valid = [system.is_valid(e) for e in scbo_eta]
            # GPC2 (validity) is applied whenever trainable — it needs both a valid and an
            # invalid example present (a one-class classifier is undefined).
            if any(valid) and not all(valid):
                y_valid = torch.tensor([[1.0 if v else 0.0] for v in valid], **TKWARGS)
                gpc2_model, gpc2_lik = train_gpc(props_t, y_valid, steps=ts.gpc_steps,
                                             lr=ts.gpc_lr, prior_mean=ts.validity_prior_mean)
            # GPR2 (efficiency GP) for the EI base — VALID outcomes only. The infeasible
            # penalty is a sentinel, not an efficiency, and would corrupt the fit.
            valid_pts = [(p, e) for p, e in zip(scbo_props, scbo_eta) if system.is_valid(e)]
            if len(valid_pts) >= 3:
                props_valid = normalizer.to_norm(
                    torch.tensor([p for p, _ in valid_pts], **TKWARGS), clip=True)
                y_eta = torch.tensor([e for _, e in valid_pts], **TKWARGS).reshape(-1, 1)
                gpr2 = fit_target_gp(props_valid, y_eta)
        if inverse:
            chosen, asked_targets_real, labels, metadata, p_real = _propose_by_inverse_design(
                gpc1_model, gpc1_lik, gpc2_model, gpc2_lik, gpr2, best_eta, fluids, onehot,
                scbo_keys, evaluated_mixtures, metadata, p_real, asked_targets_real, labels,
                normalizer, config, mode, writer, system=system,
            )
            # Theoretical loop: the new target's outcome is a fresh reachability label, so
            # retrain GPC1 for the next iteration.
            x_gpc, y_gpc = _reachability_training_set(asked_targets_real, labels, p_real, normalizer)
            gpc1_model, gpc1_lik = train_gpc(x_gpc, y_gpc, steps=ts.gpc_steps, lr=ts.gpc_lr)
        else:
            chosen = _propose_by_cei(
                gpc1_model, gpc1_lik, gpc2_model, gpc2_lik, gpr2, best_eta, fluids, onehot,
                scbo_keys, normalizer, config, mode, n_screen, system=system,
            )
        if chosen is None:
            logger.info("[%s] no novel candidate could be realized; stopping", PHASE_OPT)
            break

        # Proposing may itself have screened new chemicals. If paying for them leaves too
        # little for the simulation they were meant to enable, bill them and stop -- the
        # screening really happened, so it is charged rather than quietly forgiven.
        if not _affords_simulation(writer, config):
            spent = writer.flush_screens()
            logger.info("[%s] proposal screened %d chemical(s) but no resource remains for a "
                        "simulation (%.2f spent); stopping", PHASE_OPT, spent, writer.cost)
            break

        eta, *op_point = system.inner_optimize(chosen, simulator, config.bo)
        order += 1
        budget -= 1
        writer.record(PHASE_OPT, order, mode, chosen, eta, *op_point)
        scbo_props.append([chosen.tc, chosen.pc]) # outcome goes back into next iteration
        scbo_eta.append(eta)
        logger.info("[%s %d] %s: eta=%.5f", PHASE_OPT, order, chosen.name, eta)
        if system.is_valid(eta):
            failures = 0
            if eta > best_eta:
                best_eta, best_name = eta, chosen.name
        else:
            failures += 1

    return best_eta, best_name, order


def _propose_by_inverse_design(
    gpc1_model,
    gpc1_lik,
    gpc2_model,
    gpc2_lik,
    gpr2,
    best_eta: float,
    fluids: List[Fluid],
    onehot: torch.Tensor,
    scbo_keys: Set[MixtureKey],
    evaluated_mixtures: Set[MixtureKey],
    metadata: List[MixtureKey],
    p_real: torch.Tensor,
    asked_targets_real: torch.Tensor,
    labels: torch.Tensor,
    normalizer: PropNormalizer,
    config: AppConfig,
    mode: str,
    writer: RunWriter,
    n_grid: int = 8192,
    system: Optional[System] = None,
) -> tuple[Optional[Candidate], torch.Tensor, torch.Tensor, List[MixtureKey], torch.Tensor]:
    """Theoretical inverse design: maximize the cEI over property space, then realize.

    Implements the constrained acquisition literally: ``p* = argmax_p P_reach(p) x
    P_valid(p) x EI(p)`` (GPC1 x GPC2 x GPR2) over the normalized property box, evaluated on
    a dense Sobol grid (the space is 2-D, so a dense screen is effectively exact). The
    Stage-1 targeting machinery then
    drives fluids toward ``p*``, and the SCBO candidate is the realized fluid closest to
    ``p*`` that has not been SCBO'd yet. The extra property screens are billed by
    :class:`RunWriter` (once per newly screened chemical, at the next recorded row or the
    end-of-run flush), and the realization outcome (reached within radius or not) is appended
    as a new reachability label.

    Returns ``(candidate_or_None, asked_targets_real, labels, metadata, p_real)`` with the
    target/label/measurement sets grown by this proposal.
    """
    ts = config.twostage
    if system is None:
        system = build_system(config)

    # p* = argmax of the property-space cEI on a dense Sobol grid over [0, 1]^2.
    grid = SobolEngine(dimension=2, scramble=True, seed=derive_seed(8001)).draw(n_grid).to(**TKWARGS)
    score = gpc_predict_proba(gpc1_model, gpc1_lik, grid)  # GPC1: P_reach
    if gpc2_model is not None:
        score = score * gpc_predict_proba(gpc2_model, gpc2_lik, grid)  # GPC2: P_valid
    if gpr2 is not None and system.is_valid(best_eta):  # GPR2: EI
        try:
            ei = LogExpectedImprovement(gpr2, best_f=best_eta)
            with torch.no_grad():
                score = score * ei(grid.unsqueeze(1)).exp()
        except Exception as exc:  # analytic EI can fail on degenerate posteriors
            logger.debug("EI term skipped in inverse design: %s", exc)
    p_star_real = normalizer.to_real(grid[int(torch.argmax(score).item())].unsqueeze(0))

    # Realize p* with the targeting machinery. The property screens it performs are NOT
    # charged here: RunWriter bills every newly screened chemical exactly once, through the
    # per-row `screens` delta (or the end-of-run flush if the run stops first). Charging here
    # as well would bill the same chemical twice.
    metadata, p_real, evaluated_mixtures, results = run_targeting(
        p_star_real, metadata, p_real, normalizer, onehot, evaluated_mixtures,
        fluids, config, radius=ts.radius_norm, budget_per_target=ts.target_budget, mode=mode,
        measure=lambda sel: system.measure(sel, fluids, config),
    )

    # The realization outcome is a new reachability label for GPC1.
    reached = bool(results and results[0]["success"])
    asked_targets_real = torch.cat([asked_targets_real, p_star_real], dim=0)
    labels = torch.cat(
        [labels, torch.tensor([[1.0 if reached else 0.0]], **TKWARGS)], dim=0
    )
    logger.info("[%s] inverse-design target (%s=%.4g, %s=%.4g) %s",
                PHASE_OPT, system.prop_names[0], float(p_star_real[0, 0]),
                system.prop_names[1], float(p_star_real[0, 1]),
                "reached" if reached else "missed")

    # Candidate: nearest realized fluid to p* (normalized) not yet SCBO'd.
    p_norm_all = normalizer.to_norm(p_real, clip=False)
    p_star_norm = normalizer.to_norm(p_star_real, clip=False)
    dists = torch.norm(p_norm_all - p_star_norm, dim=-1)
    for row in torch.argsort(dists).tolist():
        key = mixture_key_canonical(*metadata[row])
        if key in scbo_keys:
            continue
        cand = system.realize(mode, *metadata[row], fluids, onehot, config)
        if cand is not None:
            scbo_keys.add(key)
            return cand, asked_targets_real, labels, metadata, p_real
    return None, asked_targets_real, labels, metadata, p_real


def _propose_by_cei(
    gpc1_model,
    gpc1_lik,
    gpc2_model,
    gpc2_lik,
    gpr2,
    best_eta: float,
    fluids: List[Fluid],
    onehot: torch.Tensor,
    scbo_keys: Set[MixtureKey],
    normalizer: PropNormalizer,
    config: AppConfig,
    mode: str,
    n_screen: int,
    system: Optional[System] = None,
) -> Optional[Candidate]:
    """**DEPRECATED (ablation only)** -- the method is :func:`_propose_by_inverse_design`.

    Forward screening: screen candidates not yet SCBO-evaluated; pick max of
    ``EI x P_reach x P_valid`` (GPR2 x GPC1 x GPC2).

    Novelty is judged against ``scbo_keys`` (fluids already SCBO'd), not the full targeting
    set, so a fluid screened cheaply in Stage 1 but never run is still a valid proposal.

    Two known handicaps make this arm *not* a like-for-like ablation as written:

    1. ``torch.rand(n_screen, n_c)`` + snapping collapses every candidate to a near-equimolar
       blend (the top two of ``n_c`` uniform draws are nearly equal), so an 80/20 mixture can
       never enter the pool -- while eta varies by a median 2.16 pp across the compositions of
       a single fluid pair.
    2. Every realized candidate costs a property screen (~64 per proposal, ~2 900 per run);
       none is counted in ``n_lab_screens`` or charged, whereas inverse design pays for its ~3.

    Retained so ``bench/overnight`` remains reproducible. Fix (1) before using it as evidence.
    """
    if system is None:
        system = build_system(config)
    realized: List[Candidate] = []
    seen: Set[MixtureKey] = set()
    # Suggestions live in FEATURE space: onehot.shape[1] is the feature dimension (t_dim for
    # one-hot, d for descriptors), not the fluid count.
    suggestions = torch.rand(n_screen, onehot.shape[1], **TKWARGS)
    for i in range(n_screen):
        j1, j2, x1 = snap_selection(
            mode, suggestions[i], onehot, scbo_keys,
            config.mixture.composition_threshold, config.mixture.min_mole_frac,
            representation=config.bo.chem_representation,
        )
        key = mixture_key_canonical(j1, j2, x1)
        if key in scbo_keys or key in seen:
            continue
        seen.add(key)
        cand = system.realize(mode, j1, j2, x1, fluids, onehot, config)
        if cand is not None:
            realized.append(cand)

    if not realized:
        return None

    props_norm = normalizer.to_norm(
        torch.tensor([[c.tc, c.pc] for c in realized], **TKWARGS), clip=True
    )

    # GPC1 (reachability, P_reach): target reachable by some realizable mixture.
    score = gpc_predict_proba(gpc1_model, gpc1_lik, props_norm)
    # GPC2 (validity, P_valid): a constraint-feasible ORC operating point exists.
    if gpc2_model is not None:
        score = score * gpc_predict_proba(gpc2_model, gpc2_lik, props_norm)
    # GPR2 (efficiency) EI: expected improvement — only with a valid incumbent.
    if gpr2 is not None and system.is_valid(best_eta):
        try:
            ei = LogExpectedImprovement(gpr2, best_f=best_eta)
            with torch.no_grad():
                score = score * ei(props_norm.unsqueeze(1)).exp()
        except Exception as exc:  # analytic EI can fail on degenerate posteriors
            logger.debug("EI term skipped: %s", exc)

    best = realized[int(torch.argmax(score).item())]
    scbo_keys.add(mixture_key_canonical(best.j1, best.j2, best.x1))
    return best
