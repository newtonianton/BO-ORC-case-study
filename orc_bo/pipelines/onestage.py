"""One-stage Bayesian optimization pipeline.

The pipeline optimizes directly in the relaxed one-hot fluid space:

1. Latin-hypercube initial selections, each snapped to a fluid (pure) or mixture edge.
2. For each realization, SCBO optimizes the operating pressures and records efficiency.
3. A qEI BO loop proposes new one-hot points; each is snapped, realized, and evaluated.

It supports ``mode="pure"`` (snap to vertices) and ``mode="mixture"`` (snap to edges).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

import torch

from botorch.acquisition import qLogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood

from ..config import AppConfig
from ..geometry import (
    MixtureKey,
    mixture_key_canonical,
    snap_selection,
)
from ..logging_setup import get_logger
from ..seeding import base_seed
from ..systems import System, build_system
from .. import thermo
from .common import (
    PHASE_INIT,
    PHASE_OPT,
    Candidate,
    RunWriter,
    TKWARGS,
    affords_simulation,
    format_run_header,
    initial_design,
)

logger = get_logger(__name__)


@dataclass
class OneStageResult:
    """Summary of a one-stage run."""

    mode: str
    best_name: str
    best_eta: float
    n_evaluations: int
    outdir: Path
    sequence: List[str]


def _select(
    mode: str,
    x_suggest: torch.Tensor,
    feat: torch.Tensor,
    evaluated_mixtures: Set[MixtureKey],
    composition_threshold: float,
    min_frac: float,
    config: AppConfig,
) -> tuple[int, Optional[int], float]:
    """Snap a continuous suggestion to a (j1, j2, x1) selection for the given mode.

    Delegates to :func:`orc_bo.geometry.snap_selection`, threading the chemical representation
    so mixture snapping uses the edge heuristic for one-hot and nearest-blend enumeration for
    descriptors. Pure mode is nearest novel vertex for both (the qLogEI loop is exploitative, so
    the novelty guard stops it re-proposing the incumbent fluid).
    """
    return snap_selection(
        mode, x_suggest, feat, evaluated_mixtures,
        composition_threshold=composition_threshold, min_frac=min_frac,
        representation=config.bo.chem_representation,
    )


def run_onestage(
    csv_path: Path,
    mode: str = "mixture",
    n_init: int = 5,
    scbo_budget: int = 4,
    outdir: Path = Path("runs/onestage"),
    config: Optional[AppConfig] = None,
    system: Optional[System] = None,
) -> OneStageResult:
    """Run the one-stage pipeline and return a result summary.

    Parameters
    ----------
    csv_path:
        Dataset CSV listing candidate fluids.
    mode:
        ``"pure"`` or ``"mixture"``.
    n_init:
        Number of Latin-hypercube initial selections.
    scbo_budget:
        Number of qEI BO-loop iterations after initialization.
    outdir:
        Output directory; a ``seed_XXX`` subdirectory is created within it.
    config:
        Application configuration; defaults to :class:`AppConfig` defaults.

    Returns
    -------
    OneStageResult
        Best fluid/mixture, its efficiency, and the evaluation sequence.
    """
    config = config or AppConfig()
    system = system or build_system(config)   # the case study; ORC by default
    if config.bo.cost_budget is not None:
        # Cost-weighted budget: one-stage spends entirely on process-scale SCBO evaluations.
        # A proposal whose realization FAILS (e.g. a REFPROP-unevaluable mixture pair) produces
        # no SCBO-testable candidate and is skipped FREE OF CHARGE (symmetric with two-stage,
        # where only successful property screens are billed). Initialization refills from an
        # oversized LHS pool so a full n_init points are realized and SCBO'd. The OPT loop runs
        # until another SCBO evaluation no longer fits inside the budget.
        scbo_budget = max(0, int(round(config.bo.cost_budget)) - n_init)
    threshold = config.mixture.composition_threshold
    min_frac = config.mixture.min_mole_frac
    seed = base_seed()
    subdir = Path(outdir) / f"seed_{seed:03d}"

    fluids = system.load_library(Path(csv_path))
    t_dim = len(fluids)
    # The GP feature matrix (row j = fluid j). "onehot" -> identity (t_dim wide); "descriptor"
    # -> the normalised physico-chemical matrix (d wide). Every downstream site derives its
    # dimension from feat.shape[1], so the representation swap is a single line here.
    feat = system.feature_matrix(fluids, config)
    feat_dim = feat.shape[1]
    simulator = system.make_simulator(config)
    logger.info("One-stage (%s, %s): %d fluids, %s repr (dim=%d), n_init=%d, budget=%d, seed=%d",
                mode, system.name, t_dim, config.bo.chem_representation, feat_dim, n_init,
                scbo_budget, seed)

    evaluated_mixtures: Set[MixtureKey] = set()
    x_train_rows: List[torch.Tensor] = []
    y_train_vals: List[float] = []
    sequence: List[str] = []

    def evaluate_and_record(writer: RunWriter, phase: str, order: int, cand: Candidate) -> None:
        eta, *op_point = system.inner_optimize(cand, simulator, config.bo)
        logger.info("[%s %d] %s: eta=%.5f", phase, order, cand.name, eta)
        writer.record(phase, order, mode, cand, eta, *op_point)
        x_train_rows.append(cand.x_feat)
        y_train_vals.append(eta)
        sequence.append(cand.name)

    header = format_run_header(config, stage="onestage", mode=mode, seed=seed,
                               n_init=n_init, scbo_budget=scbo_budget)
    # One-stage DOES pay for property screens: determining a chemical's properties is a
    # prerequisite for simulating it, so it buys exactly one screen per chemical it evaluates
    # -- n_init at initialization, then one per proposal. Two-stage buys far more (a broad
    # initial sweep, then `target_budget` per proposal); that difference in information
    # purchased, at the same resource pot, is the whole experiment.
    thermo.reset_screen_count()
    with RunWriter(subdir, header=header, process_cost=config.bo.process_cost,
                   lab_cost=config.bo.lab_cost,
                   prop_cols=system.prop_cols, op_cols=system.op_cols) as writer:
        # ---- Initialization: the first n_init chemicals of the shared LHS pool ----
        # Two-stage screens the WHOLE pool; one-stage takes the leading slice that realizes, so
        # its chemicals are a strict subset of two-stage's. Same pool, drawn once.
        order = 0
        for cand in initial_design(mode, fluids, feat, config, seed, n_init,
                                   evaluated_mixtures, realize=system.realize):
            order += 1
            evaluate_and_record(writer, PHASE_INIT, order, cand)

        if not y_train_vals:
            raise RuntimeError("No initial candidates could be realized")

        x_train = torch.stack(x_train_rows, dim=0)
        y_train = torch.tensor(y_train_vals, **TKWARGS).reshape(-1, 1)

        # ---- qEI BO loop in feature space ----
        # The acquisition box is [0,1]^feat_dim. For one-hot that is the fluid simplex's cube;
        # for descriptors it is the normalised feature cube (every column min-max scaled to
        # [0,1], and mixture blends stay inside it), so the same box is valid for both.
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([config.bo.mc_samples]))
        bounds = torch.stack([torch.zeros(feat_dim, **TKWARGS), torch.ones(feat_dim, **TKWARGS)])
        iteration = 0
        attempts = 0
        # Safety valve: bounds the number of failed-realization retries so the loop cannot
        # spin when (almost) nothing realizable remains.
        max_attempts = 4 * max(1, scbo_budget)
        while attempts < max_attempts:
            if config.bo.cost_budget is not None:
                # Resource-based stop: run until another simulation no longer fits, counting
                # screens already performed but not yet billed (a failed proposal still spent
                # its screen).
                if not affords_simulation(writer, config):
                    break
            elif iteration >= max(0, scbo_budget):
                break
            attempts += 1
            gp = SingleTaskGP(x_train, y_train, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
            acqf = qLogExpectedImprovement(model=gp, best_f=y_train.max(), sampler=sampler)
            x_cand, _ = optimize_acqf(
                acq_function=acqf, bounds=bounds, q=1,
                num_restarts=min(config.bo.num_restarts, 2 * feat_dim),
                raw_samples=config.bo.raw_samples,
                options={"batch_limit": 5, "maxiter": 200},
            )
            x_next = x_cand.squeeze(0)
            j1, j2, x1 = _select(mode, x_next, feat, evaluated_mixtures, threshold, min_frac,
                                 config)
            evaluated_mixtures.add(mixture_key_canonical(j1, j2, x1))
            cand = system.realize(mode, j1, j2, x1, fluids, feat, config)
            if cand is None:
                # Unrealizable proposal: nothing to simulate, but the screen attempt was
                # made and is billed (it stays pending until the next recorded row or the
                # end-of-run flush).
                continue
            # The screen for this proposal has now been spent. If paying for it leaves too
            # little for the simulation it was meant to enable, bill it and stop.
            if not affords_simulation(writer, config):
                spent = writer.flush_screens()
                logger.info("[%s] screened %d chemical(s) but no resource remains for a "
                            "simulation (%.2f spent); stopping", PHASE_OPT, spent, writer.cost)
                break
            iteration += 1
            order += 1
            evaluate_and_record(writer, PHASE_OPT, iteration, cand)
            x_train = torch.cat([x_train, cand.x_feat.unsqueeze(0)], dim=0)
            y_train = torch.cat([y_train, torch.tensor([[y_train_vals[-1]]], **TKWARGS)], dim=0)

        # Bill screens performed after the last recorded row (failed proposals, or a screen
        # the resource could not follow with a simulation).
        trailing = writer.flush_screens()
        if trailing:
            writer.write_note(f"trailing_screens: {trailing}")
        writer.write_note(f"n_lab_screens: {thermo.screen_count()}")
        writer.write_note(f"n_failed_screens: {thermo.failed_screen_count()}")
        # True total spend (the cost column cannot show trailing failed-screen charges,
        # which add cost without writing a row).
        writer.write_note(f"total cost spent: {writer.cost:.1f}")
        for note in system.reports(simulator):
            writer.write_note(note)

    best_idx = int(torch.tensor(y_train_vals).argmax().item())
    result = OneStageResult(
        mode=mode,
        best_name=sequence[best_idx],
        best_eta=y_train_vals[best_idx],
        n_evaluations=len(sequence),
        outdir=subdir,
        sequence=sequence,
    )
    logger.info("One-stage complete: best %s eta=%.5f (%d evals) -> %s",
                result.best_name, result.best_eta, result.n_evaluations, subdir)
    for note in system.reports(simulator):
        logger.info("%s", note)
    return result
