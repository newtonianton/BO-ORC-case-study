from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

import torch
from torch.quasirandom import SobolEngine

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
from ..seeding import base_seed, derive_seed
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
    initial_operating_points,
)

logger = get_logger(__name__)


@dataclass
class OneStageResult:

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
    return snap_selection(
        mode, x_suggest, feat, evaluated_mixtures,
        composition_threshold=composition_threshold, min_frac=min_frac,
        representation=config.bo.chem_representation,
    )


def _refine_operating_point(
    acqf,
    bounds: torch.Tensor,
    x_feat: torch.Tensor,
    feat_dim: int,
    op_dim: int,
    config: AppConfig,
    fallback: torch.Tensor,
) -> torch.Tensor:
    if op_dim <= 0 or acqf is None:
        return fallback
    try:
        x_ref, _ = optimize_acqf(
            acq_function=acqf, bounds=bounds, q=1,
            num_restarts=max(2, min(config.bo.num_restarts, 4 * op_dim)),
            raw_samples=config.bo.raw_samples,
            fixed_features={i: float(x_feat[i]) for i in range(feat_dim)},
            options={"batch_limit": 5, "maxiter": 200},
        )
        return x_ref.squeeze(0)[feat_dim:].clamp(0.0, 1.0)
    except Exception as exc:
        logger.debug("Operating-point refinement failed (%s); keeping the proposal's", exc)
        return fallback


def _run_onestage_nested(
    csv_path: Path,
    mode: str,
    n_init: int,
    scbo_budget: int,
    outdir: Path,
    config: AppConfig,
    system: System,
) -> OneStageResult:
    if config.bo.cost_budget is not None:
        scbo_budget = max(0, int(round(config.bo.cost_budget)) - n_init)
    threshold = config.mixture.composition_threshold
    min_frac = config.mixture.min_mole_frac
    seed = base_seed()
    subdir = Path(outdir) / f"seed_{seed:03d}"

    fluids = system.load_library(Path(csv_path))
    t_dim = len(fluids)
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
    thermo.reset_screen_count()
    with RunWriter(subdir, header=header, process_cost=config.bo.process_cost,
                   lab_cost=config.bo.lab_cost,
                   prop_cols=system.prop_cols, op_cols=system.op_cols) as writer:
        order = 0
        for cand in initial_design(mode, fluids, feat, config, seed, n_init,
                                   evaluated_mixtures, realize=system.realize):
            if not affords_simulation(writer, config):
                logger.info("[%s] resource exhausted before the initial design was finished "
                            "(%.1f spent)", PHASE_INIT, writer.cost)
                break
            order += 1
            evaluate_and_record(writer, PHASE_INIT, order, cand)

        if not y_train_vals:
            raise RuntimeError("No initial candidates could be realized")

        x_train = torch.stack(x_train_rows, dim=0)
        y_train = torch.tensor(y_train_vals, **TKWARGS).reshape(-1, 1)

        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([config.bo.mc_samples]))
        bounds = torch.stack([torch.zeros(feat_dim, **TKWARGS), torch.ones(feat_dim, **TKWARGS)])
        iteration = 0
        attempts = 0
        max_attempts = 4 * max(1, scbo_budget)
        while attempts < max_attempts:
            if config.bo.cost_budget is not None:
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
                continue
            if not affords_simulation(writer, config):
                spent = writer.flush_screens()
                logger.info("[%s] screened %d chemical(s) but no resource remains for a "
                            "simulation (%.2f spent); stopping", PHASE_OPT, spent, writer.cost)
                break
            iteration += 1
            order += 1
            evaluate_and_record(writer, PHASE_OPT, order, cand)
            x_train = torch.cat([x_train, cand.x_feat.unsqueeze(0)], dim=0)
            y_train = torch.cat([y_train, torch.tensor([[y_train_vals[-1]]], **TKWARGS)], dim=0)

        trailing = writer.flush_screens()
        if trailing:
            writer.write_note(f"trailing_screens: {trailing}")
        writer.write_note(f"n_lab_screens: {thermo.screen_count()}")
        writer.write_note(f"n_failed_screens: {thermo.failed_screen_count()}")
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


def _run_onestage_joint(
    csv_path: Path,
    mode: str,
    n_init: int,
    scbo_budget: int,
    outdir: Path,
    config: AppConfig,
    system: System,
) -> OneStageResult:
    if config.bo.cost_budget is not None:
        scbo_budget = max(0, int(round(config.bo.cost_budget)) - n_init)
    threshold = config.mixture.composition_threshold
    min_frac = config.mixture.min_mole_frac
    seed = base_seed()
    subdir = Path(outdir) / f"seed_{seed:03d}"

    fluids = system.load_library(Path(csv_path))
    t_dim = len(fluids)
    feat = system.feature_matrix(fluids, config)
    feat_dim = feat.shape[1]
    op_dim = system.op_dim
    dim = feat_dim + op_dim
    simulator = system.make_simulator(config)
    logger.info("One-stage joint (%s, %s): %d fluids, %s repr (chem dim=%d + op dim=%d = %d), "
                "n_init=%d, budget=%d, seed=%d",
                mode, system.name, t_dim, config.bo.chem_representation, feat_dim, op_dim, dim,
                n_init, scbo_budget, seed)

    evaluated_mixtures: Set[MixtureKey] = set()
    unrealizable: Set[MixtureKey] = set()
    x_train_rows: List[torch.Tensor] = []
    y_train_vals: List[float] = []
    sequence: List[str] = []

    def evaluate_and_record(writer: RunWriter, phase: str, order: int, cand: Candidate,
                            u: torch.Tensor) -> None:
        evaluated_mixtures.add(mixture_key_canonical(cand.j1, cand.j2, cand.x1))
        eta, op_point = system.evaluate(cand, u, simulator, config.bo)
        logger.info("[%s %d] %s at %s: eta=%.5f", phase, order, cand.name,
                    tuple(round(float(v), 4) for v in op_point), eta)
        writer.record(phase, order, mode, cand, eta, *op_point)
        x_train_rows.append(torch.cat([cand.x_feat, u]))
        y_train_vals.append(eta)
        sequence.append(cand.name)

    header = format_run_header(config, stage="onestage", mode=mode, seed=seed,
                               n_init=n_init, scbo_budget=scbo_budget)
    thermo.reset_screen_count()
    with RunWriter(subdir, header=header, process_cost=config.bo.process_cost,
                   lab_cost=config.bo.lab_cost,
                   prop_cols=system.prop_cols, op_cols=system.op_cols) as writer:
        order = 0
        u_init = initial_operating_points(op_dim, 2 * n_init)
        init_seen: Set[MixtureKey] = set()
        design = initial_design(mode, fluids, feat, config, seed, n_init,
                                init_seen, realize=system.realize)
        realized_init = {mixture_key_canonical(c.j1, c.j2, c.x1) for c in design}
        unrealizable.update(init_seen - realized_init)
        for i, cand in enumerate(design):
            if not affords_simulation(writer, config):
                logger.info("[%s] resource exhausted before the initial design was finished "
                            "(%.1f spent)", PHASE_INIT, writer.cost)
                break
            order += 1
            evaluate_and_record(writer, PHASE_INIT, order, cand, u_init[i])

        if design and not any(system.is_valid(e) for e in y_train_vals):
            logger.info("[%s] no feasible evaluation in the first %d; drawing on a reserve "
                        "rather than entering the loop with no signal", PHASE_INIT, len(design))
            reserve_seen: Set[MixtureKey] = set()
            extended = initial_design(mode, fluids, feat, config, seed, 2 * n_init, reserve_seen,
                                      realize=system.realize)
            realized_ext = {mixture_key_canonical(c.j1, c.j2, c.x1) for c in extended}
            unrealizable.update(reserve_seen - realized_ext)
            for i in range(len(design), len(extended)):
                if any(system.is_valid(e) for e in y_train_vals):
                    break
                if not affords_simulation(writer, config):
                    break
                order += 1
                evaluate_and_record(writer, PHASE_INIT, order, extended[i], u_init[i])

        if not y_train_vals:
            raise RuntimeError("No initial candidates could be realized")

        x_train = torch.stack(x_train_rows, dim=0)
        y_train = torch.tensor(y_train_vals, **TKWARGS).reshape(-1, 1)

        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([config.bo.mc_samples]))
        bounds = torch.stack([torch.zeros(dim, **TKWARGS), torch.ones(dim, **TKWARGS)])
        blind = SobolEngine(dimension=dim, scramble=True, seed=derive_seed(9201))
        iteration = 0
        attempts = 0
        max_attempts = 4 * max(1, scbo_budget)
        while attempts < max_attempts:
            if config.bo.cost_budget is not None:
                if not affords_simulation(writer, config):
                    break
            elif iteration >= max(0, scbo_budget):
                break
            attempts += 1
            informative = float(y_train.max() - y_train.min()) > 0.0
            if informative:
                gp = SingleTaskGP(x_train, y_train, outcome_transform=Standardize(m=1))
                fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
                acqf = qLogExpectedImprovement(model=gp, best_f=y_train.max(), sampler=sampler)
                x_cand, _ = optimize_acqf(
                    acq_function=acqf, bounds=bounds, q=1,
                    num_restarts=min(config.bo.num_restarts, 2 * dim),
                    raw_samples=config.bo.raw_samples,
                    options={"batch_limit": 5, "maxiter": 200},
                )
                x_next = x_cand.squeeze(0)
            else:
                acqf = None
                x_next = blind.draw(1).to(**TKWARGS).squeeze(0)
                logger.info("[%s] every evaluation so far returned the same value; the GP has "
                            "no variance to fit, so drawing a Sobol point instead of "
                            "optimising a flat acquisition", PHASE_OPT)
            j1, j2, x1 = _select(mode, x_next[:feat_dim], feat, unrealizable, threshold,
                                 min_frac, config)
            key = mixture_key_canonical(j1, j2, x1)
            cand = system.realize(mode, j1, j2, x1, fluids, feat, config)
            if cand is None:
                unrealizable.add(key)
                continue
            if not affords_simulation(writer, config):
                spent = writer.flush_screens()
                logger.info("[%s] screened %d chemical(s) but no resource remains for a "
                            "simulation (%.2f spent); stopping", PHASE_OPT, spent, writer.cost)
                break
            u = _refine_operating_point(acqf, bounds, cand.x_feat, feat_dim, op_dim, config,
                                        x_next[feat_dim:].clamp(0.0, 1.0))
            iteration += 1
            order += 1
            evaluate_and_record(writer, PHASE_OPT, order, cand, u)
            x_train = torch.cat([x_train, x_train_rows[-1].unsqueeze(0)], dim=0)
            y_train = torch.cat([y_train, torch.tensor([[y_train_vals[-1]]], **TKWARGS)], dim=0)

        trailing = writer.flush_screens()
        if trailing:
            writer.write_note(f"trailing_screens: {trailing}")
        writer.write_note(f"n_lab_screens: {thermo.screen_count()}")
        writer.write_note(f"n_failed_screens: {thermo.failed_screen_count()}")
        writer.write_note(f"n_distinct_chemicals: {len(evaluated_mixtures)}")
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
    logger.info("One-stage joint complete: best %s eta=%.5f (%d evals, %d distinct chemicals) "
                "-> %s", result.best_name, result.best_eta, result.n_evaluations,
                len(evaluated_mixtures), subdir)
    for note in system.reports(simulator):
        logger.info("%s", note)
    return result


def run_onestage(
    csv_path: Path,
    mode: str = "mixture",
    n_init: int = 5,
    scbo_budget: int = 4,
    outdir: Path = Path("runs/onestage"),
    config: Optional[AppConfig] = None,
    system: Optional[System] = None,
) -> OneStageResult:
    config = config or AppConfig()
    system = system or build_system(config)
    if config.bo.architecture == "joint":
        return _run_onestage_joint(csv_path, mode, n_init, scbo_budget, outdir, config, system)
    return _run_onestage_nested(csv_path, mode, n_init, scbo_budget, outdir, config, system)
