from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

import torch
from scipy.stats import qmc
from torch.quasirandom import SobolEngine

from botorch.acquisition.analytic import LogExpectedImprovement

from ..config import AppConfig
from ..geometry import MixtureKey, mixture_key_canonical, snap_selection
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
    affords_simulation,
    format_run_header,
    initial_design,
    initial_operating_points,
    resource_pot,
)

logger = get_logger(__name__)

PROP_NAMES = ("Tc", "Pc")


def effective_radius(ts, n_screened: int) -> float:
    if ts.radius_mode != "adaptive" or n_screened <= 0:
        return ts.radius_norm
    return math.sqrt(max(ts.radius_coverage, 1e-6) / (math.pi * n_screened))


def _refine_operating_point(
    gpc2_model,
    gpc2_lik,
    gpr2,
    best_eta: float,
    y_norm: torch.Tensor,
    op_dim: int,
    system: System,
    fallback: torch.Tensor,
    iteration: int = 0,
    n_grid: int = 2048,
) -> torch.Tensor:
    use_ei = gpr2 is not None and system.is_valid(best_eta)
    if op_dim <= 0 or (gpc2_model is None and not use_ei):
        return fallback
    grid = SobolEngine(dimension=op_dim, scramble=True,
                       seed=derive_seed(8101) + iteration).draw(n_grid).to(**TKWARGS)
    pts = torch.cat([y_norm.reshape(1, -1).expand(n_grid, -1), grid], dim=1)
    score = torch.ones(n_grid, **TKWARGS)
    if gpc2_model is not None:
        score = score * gpc_predict_proba(gpc2_model, gpc2_lik, pts)
    if use_ei:
        try:
            ei = LogExpectedImprovement(gpr2, best_f=best_eta)
            with torch.no_grad():
                score = score * ei(pts.unsqueeze(1)).exp()
        except Exception as exc:
            logger.debug("EI term skipped in operating-point refinement: %s", exc)
            if gpc2_model is None:
                return fallback
    if not torch.isfinite(score).any():
        return fallback
    return grid[int(torch.argmax(score).item())]


@dataclass
class TwoStageResult:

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
    x = torch.cat([
        normalizer.to_norm(asked_targets_real, clip=False),
        normalizer.to_norm(p_real, clip=False),
    ])
    y = torch.cat([labels, torch.ones(p_real.shape[0], 1, **TKWARGS)])
    return x, y


def _select_init_candidates(
    screened: List[Candidate],
    p_real: torch.Tensor,
    normalizer: PropNormalizer,
    k: int,
    init_selection: str,
) -> List[Candidate]:
    if init_selection == "nested":
        return list(screened[:k])
    p_norm_screened = normalizer.to_norm(p_real, clip=False)
    chosen_pts = greedy_maximin(None, p_norm_screened, k=k)
    init_cands: List[Candidate] = []
    taken: Set[int] = set()
    for pt in chosen_pts:
        d = torch.norm(p_norm_screened - pt.unsqueeze(0), dim=-1)
        for idx in torch.argsort(d).tolist():
            if idx not in taken:
                taken.add(idx)
                init_cands.append(screened[idx])
                break
    return init_cands


def run_twostage(
    csv_path: Path,
    mode: str = "mixture",
    n_init: int = 5,
    scbo_budget: Optional[int] = None,
    outdir: Path = Path("runs/twostage"),
    config: Optional[AppConfig] = None,
    system: Optional[System] = None,
) -> TwoStageResult:
    config = config or AppConfig()
    system = system or build_system(config)
    if config.bo.architecture == "joint":
        return _run_twostage_joint(csv_path, mode, n_init, scbo_budget, outdir, config, system)
    return _run_twostage_nested(csv_path, mode, n_init, scbo_budget, outdir, config, system)


def _run_twostage_nested(
    csv_path: Path,
    mode: str,
    n_init: int,
    scbo_budget: Optional[int],
    outdir: Path,
    config: AppConfig,
    system: System,
) -> TwoStageResult:
    ts = config.twostage
    if scbo_budget is None:
        scbo_budget = ts.system_budget
    seed = base_seed()
    subdir = Path(outdir) / f"seed_{seed:03d}"

    fluids = system.load_library(Path(csv_path))
    t_dim = len(fluids)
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
    screened: List[Candidate] = []

    thermo.reset_screen_count()
    init_design = initial_design(mode, fluids, onehot, config, seed, None, evaluated_mixtures,
                                 realize=system.realize)
    for cand in init_design:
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

    tc_band, pc_bounds = system.target_band(normalizer, config)

    asked_targets_real = _sample_band(ts.n_property_targets, tc_band, pc_bounds, lhs=True, seed=seed)
    flags, _, _ = success_mask(
        normalizer.to_norm(p_real, clip=False),
        normalizer.to_norm(asked_targets_real, clip=False), ts.radius_norm,
    )
    labels = torch.tensor([[1.0 if f else 0.0] for f in flags], **TKWARGS)
    num_reached = int(sum(flags))
    logger.info("[%s] %d of %d property targets reached by the %d screened chemicals",
                PHASE_TARGET, num_reached, len(asked_targets_real), len(screened))

    n_lab = thermo.screen_count()
    cost_offset = config.bo.lab_cost * n_lab if config.bo.cost_budget is not None else 0.0
    if config.bo.cost_budget is not None:
        logger.info("Resource pot %.1f units (%.1f evals x %.0f); Stage-1 L=%d screens "
                    "already spent (%.1f units)",
                    resource_pot(config), config.bo.cost_budget, config.bo.process_cost,
                    n_lab, cost_offset)

    n_sim_init = min(ts.required_valid_init, len(screened))
    init_cands = _select_init_candidates(screened, p_real, normalizer, n_sim_init, ts.init_selection)
    if ts.init_selection == "nested":
        logger.info("[%s] simulating the first %d of %d screened chemicals (nested / "
                    "equal-start)", PHASE_INIT, len(init_cands), len(screened))
    else:
        logger.info("[%s] simulating %d of %d screened chemicals (maximin spread in "
                    "property space)", PHASE_INIT, len(init_cands), len(screened))

    best_eta = -float("inf")
    best_name = "(none)"
    scbo_props: List[List[float]] = []
    scbo_eta: List[float] = []
    scbo_keys: Set[MixtureKey] = set()
    header = format_run_header(config, stage="twostage", mode=mode, seed=seed,
                               n_init=n_init, scbo_budget=scbo_budget)
    with RunWriter(subdir, header=header, cost_offset=cost_offset,
                   process_cost=config.bo.process_cost,
                   lab_cost=config.bo.lab_cost,
                   prop_cols=system.prop_cols, op_cols=system.op_cols) as writer:
        order = 0
        for cand in init_cands:
            if not affords_simulation(writer, config):
                logger.info("[%s] resource exhausted before the initial design was finished "
                            "(%.1f spent)", PHASE_INIT, writer.cost)
                break
            eta, *op_point = system.inner_optimize(cand, simulator, config.bo)
            order += 1
            scbo_keys.add(mixture_key_canonical(cand.j1, cand.j2, cand.x1))
            writer.record(PHASE_INIT, order, mode, cand, eta, *op_point)
            scbo_props.append([cand.tc, cand.pc])
            scbo_eta.append(eta)
            logger.info("[%s %d] %s: eta=%.5f", PHASE_INIT, order, cand.name, eta)
            if eta > best_eta:
                best_eta, best_name = eta, cand.name

        best_eta, best_name, order = _exploitation_loop_nested(
            writer, order, fluids, onehot, scbo_keys, evaluated_mixtures, metadata, p_real,
            normalizer, asked_targets_real, labels, simulator, config, best_eta, best_name,
            scbo_props, scbo_eta, system_budget=scbo_budget, mode=mode, system=system,
        )
        trailing = writer.flush_screens()
        if trailing:
            writer.write_note(
                f"trailing_screens: {trailing} property screens were performed after the "
                "final evaluation and paid for without buying a simulation")
        writer.write_note(f"total cost spent: {writer.cost:.1f}")
        if ts.step8_proposal != "inverse":
            writer.write_note(
                f"WARNING step8_proposal={ts.step8_proposal}: DEPRECATED forward-screening "
                "ablation, not the paper's inverse design. Near-equimolar candidate pool; "
                "its Monte-Carlo screens are billed through RunWriter and exhaust non-zero "
                "lab budgets quickly."
            )
        writer.write_note(f"n_lab_screens: {n_lab}")
        writer.write_note(f"n_loop_screens: {thermo.screen_count() - n_lab}")
        for note in system.reports(simulator):
            writer.write_note(note)

    result = TwoStageResult(
        best_name=best_name,
        best_eta=(best_eta if best_eta > -float("inf")
                  else system.infeasible_penalty(simulator)),
        n_scbo=order,
        n_targets_satisfied=num_reached,
        outdir=subdir,
    )
    logger.info("Two-stage complete: best %s eta=%.5f -> %s",
                result.best_name, result.best_eta, subdir)
    for note in system.reports(simulator):
        logger.info("%s", note)
    return result


def _run_twostage_joint(
    csv_path: Path,
    mode: str,
    n_init: int,
    scbo_budget: Optional[int],
    outdir: Path,
    config: AppConfig,
    system: System,
) -> TwoStageResult:
    ts = config.twostage
    if scbo_budget is None:
        scbo_budget = ts.system_budget
    seed = base_seed()
    subdir = Path(outdir) / f"seed_{seed:03d}"

    fluids = system.load_library(Path(csv_path))
    t_dim = len(fluids)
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
    screened: List[Candidate] = []

    thermo.reset_screen_count()
    init_design = initial_design(mode, fluids, onehot, config, seed, None, evaluated_mixtures,
                                 realize=system.realize)
    for cand in init_design:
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

    tc_band, pc_bounds = system.target_band(normalizer, config)

    radius = effective_radius(ts, len(screened))
    logger.info("[%s] reach radius %.4f (%s, %d screened chemicals, coverage target %.2f)",
                PHASE_TARGET, radius, ts.radius_mode, len(screened), ts.radius_coverage)

    asked_targets_real = _sample_band(ts.n_property_targets, tc_band, pc_bounds, lhs=True, seed=seed)
    flags, _, _ = success_mask(
        normalizer.to_norm(p_real, clip=False),
        normalizer.to_norm(asked_targets_real, clip=False), radius,
    )
    labels = torch.tensor([[1.0 if f else 0.0] for f in flags], **TKWARGS)
    num_reached = int(sum(flags))
    logger.info("[%s] %d of %d property targets reached by the %d screened chemicals",
                PHASE_TARGET, num_reached, len(asked_targets_real), len(screened))

    n_lab = thermo.screen_count()
    cost_offset = config.bo.lab_cost * n_lab if config.bo.cost_budget is not None else 0.0
    if config.bo.cost_budget is not None:
        logger.info("Resource pot %.1f units (%.1f evals x %.0f); Stage-1 L=%d screens "
                    "already spent (%.1f units)",
                    resource_pot(config), config.bo.cost_budget, config.bo.process_cost,
                    n_lab, cost_offset)

    n_sim_init = min(ts.required_valid_init, len(screened))
    n_reserve = min(2 * n_sim_init, len(screened))
    init_cands = _select_init_candidates(screened, p_real, normalizer, n_reserve, ts.init_selection)
    if ts.init_selection == "nested":
        logger.info("[%s] simulating the first %d of %d screened chemicals (nested / "
                    "equal-start), reserve to %d", PHASE_INIT, n_sim_init, len(screened),
                    n_reserve)
    else:
        logger.info("[%s] simulating %d of %d screened chemicals (maximin spread in "
                    "property space), reserve to %d", PHASE_INIT, n_sim_init, len(screened),
                    n_reserve)

    best_eta = -float("inf")
    best_name = "(none)"
    scbo_props: List[List[float]] = []
    scbo_u: List[List[float]] = []
    scbo_eta: List[float] = []
    scbo_keys: Set[MixtureKey] = set()
    header = format_run_header(config, stage="twostage", mode=mode, seed=seed,
                               n_init=n_init, scbo_budget=scbo_budget)
    with RunWriter(subdir, header=header, cost_offset=cost_offset,
                   process_cost=config.bo.process_cost,
                   lab_cost=config.bo.lab_cost,
                   prop_cols=system.prop_cols, op_cols=system.op_cols) as writer:
        order = 0
        u_init = initial_operating_points(system.op_dim, len(init_cands))
        for i, (cand, u) in enumerate(zip(init_cands, u_init)):
            if i >= n_sim_init and any(system.is_valid(e) for e in scbo_eta):
                break
            if not affords_simulation(writer, config):
                logger.info("[%s] resource exhausted before the initial design was finished "
                            "(%.1f spent)", PHASE_INIT, writer.cost)
                break
            if i == n_sim_init:
                logger.info("[%s] no feasible evaluation in the first %d; drawing on the "
                            "reserve rather than entering the loop with no signal",
                            PHASE_INIT, n_sim_init)
            eta, op_point = system.evaluate(cand, u, simulator, config.bo)
            order += 1
            scbo_keys.add(mixture_key_canonical(cand.j1, cand.j2, cand.x1))
            writer.record(PHASE_INIT, order, mode, cand, eta, *op_point)
            scbo_props.append([cand.tc, cand.pc])
            scbo_u.append([float(v) for v in u])
            scbo_eta.append(eta)
            logger.info("[%s %d] %s at %s: eta=%.5f", PHASE_INIT, order, cand.name,
                        tuple(round(float(v), 4) for v in op_point), eta)
            if eta > best_eta:
                best_eta, best_name = eta, cand.name

        best_eta, best_name, order = _exploitation_loop_joint(
            writer, order, fluids, onehot, scbo_keys, evaluated_mixtures, metadata, p_real,
            normalizer, asked_targets_real, labels, simulator, config, best_eta, best_name,
            scbo_props, scbo_u, scbo_eta, system_budget=scbo_budget, mode=mode, system=system,
            radius=radius,
        )
        trailing = writer.flush_screens()
        if trailing:
            writer.write_note(
                f"trailing_screens: {trailing} property screens were performed after the "
                "final evaluation and paid for without buying a simulation")
        writer.write_note(f"total cost spent: {writer.cost:.1f}")
        if ts.step8_proposal != "inverse":
            writer.write_note(
                f"WARNING step8_proposal={ts.step8_proposal}: DEPRECATED forward-screening "
                "ablation, not the paper's inverse design. Near-equimolar candidate pool; "
                "its Monte-Carlo screens are billed through RunWriter and exhaust non-zero "
                "lab budgets quickly."
            )
        writer.write_note(f"n_lab_screens: {n_lab}")
        writer.write_note(f"n_loop_screens: {thermo.screen_count() - n_lab}")
        for note in system.reports(simulator):
            writer.write_note(note)

    result = TwoStageResult(
        best_name=best_name,
        best_eta=(best_eta if best_eta > -float("inf")
                  else system.infeasible_penalty(simulator)),
        n_scbo=order,
        n_targets_satisfied=num_reached,
        outdir=subdir,
    )
    logger.info("Two-stage complete: best %s eta=%.5f -> %s",
                result.best_name, result.best_eta, subdir)
    for note in system.reports(simulator):
        logger.info("%s", note)
    return result


def _exploitation_loop_nested(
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
    ts = config.twostage
    if system is None:
        system = build_system(config)
    x_gpc, y_gpc = _reachability_training_set(asked_targets_real, labels, p_real, normalizer)
    if float(y_gpc.min()) == float(y_gpc.max()):
        logger.info("[%s] reachability labels are single-class; skipping Step 8", PHASE_OPT)
        return best_eta, best_name, order
    inverse = ts.step8_proposal == "inverse"
    if not inverse:
        logger.warning(
            "[%s] step8_proposal=%r is the DEPRECATED forward-screening ablation, not the "
            "paper's inverse design. Its candidate pool is near-equimolar only, and its "
            "Monte-Carlo screens are billed through RunWriter.",
            PHASE_OPT, ts.step8_proposal,
        )

    gpc1_model, gpc1_lik = train_gpc(x_gpc, y_gpc, steps=ts.gpc_steps, lr=ts.gpc_lr)

    budget = system_budget
    failures = 0
    while ts.failure_allowance <= 0 or failures < ts.failure_allowance:
        if config.bo.cost_budget is not None:
            if not affords_simulation(writer, config):
                logger.info("[%s] resource exhausted (%.2f of %.1f spent); stopping",
                            PHASE_OPT, writer.cost, resource_pot(config))
                break
        elif budget <= 0:
            break
        gpc2_model = gpc2_lik = gpr2 = None
        if scbo_props:
            props_t = normalizer.to_norm(torch.tensor(scbo_props, **TKWARGS), clip=True)
            valid = [system.is_valid(e) for e in scbo_eta]
            if any(valid) and not all(valid):
                y_valid = torch.tensor([[1.0 if v else 0.0] for v in valid], **TKWARGS)
                gpc2_model, gpc2_lik = train_gpc(props_t, y_valid, steps=ts.gpc_steps,
                                                 lr=ts.gpc_lr, prior_mean=ts.validity_prior_mean)
            valid_pts = [(p, e) for p, e in zip(scbo_props, scbo_eta) if system.is_valid(e)]
            if len(valid_pts) >= 3:
                props_valid = normalizer.to_norm(
                    torch.tensor([p for p, _ in valid_pts], **TKWARGS), clip=True)
                y_eta = torch.tensor([e for _, e in valid_pts], **TKWARGS).reshape(-1, 1)
                gpr2 = fit_target_gp(props_valid, y_eta)
        if inverse:
            chosen, asked_targets_real, labels, metadata, p_real = _propose_by_inverse_design_nested(
                gpc1_model, gpc1_lik, gpc2_model, gpc2_lik, gpr2, best_eta, fluids, onehot,
                scbo_keys, evaluated_mixtures, metadata, p_real, asked_targets_real, labels,
                normalizer, config, mode, writer, system=system,
            )
            x_gpc, y_gpc = _reachability_training_set(asked_targets_real, labels, p_real, normalizer)
            gpc1_model, gpc1_lik = train_gpc(x_gpc, y_gpc, steps=ts.gpc_steps, lr=ts.gpc_lr)
        else:
            chosen = _propose_by_cei_nested(
                gpc1_model, gpc1_lik, gpc2_model, gpc2_lik, gpr2, best_eta, fluids, onehot,
                scbo_keys, normalizer, config, mode, n_screen, system=system,
            )
        if chosen is None:
            logger.info("[%s] no novel candidate could be realized; stopping", PHASE_OPT)
            break

        if not affords_simulation(writer, config):
            spent = writer.flush_screens()
            logger.info("[%s] proposal screened %d chemical(s) but no resource remains for a "
                        "simulation (%.2f spent); stopping", PHASE_OPT, spent, writer.cost)
            break

        eta, *op_point = system.inner_optimize(chosen, simulator, config.bo)
        order += 1
        budget -= 1
        writer.record(PHASE_OPT, order, mode, chosen, eta, *op_point)
        scbo_props.append([chosen.tc, chosen.pc])
        scbo_eta.append(eta)
        logger.info("[%s %d] %s: eta=%.5f", PHASE_OPT, order, chosen.name, eta)
        if system.is_valid(eta):
            failures = 0
            if eta > best_eta:
                best_eta, best_name = eta, chosen.name
        else:
            failures += 1

    return best_eta, best_name, order


def _propose_by_inverse_design_nested(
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
    ts = config.twostage
    if system is None:
        system = build_system(config)

    grid = SobolEngine(dimension=2, scramble=True, seed=derive_seed(8001)).draw(n_grid).to(**TKWARGS)
    score = gpc_predict_proba(gpc1_model, gpc1_lik, grid)
    if gpc2_model is not None:
        score = score * gpc_predict_proba(gpc2_model, gpc2_lik, grid)
    if gpr2 is not None and system.is_valid(best_eta):
        try:
            ei = LogExpectedImprovement(gpr2, best_f=best_eta)
            with torch.no_grad():
                score = score * ei(grid.unsqueeze(1)).exp()
        except Exception as exc:
            logger.debug("EI term skipped in inverse design: %s", exc)
    p_star_real = normalizer.to_real(grid[int(torch.argmax(score).item())].unsqueeze(0))

    metadata, p_real, evaluated_mixtures, results = run_targeting(
        p_star_real, metadata, p_real, normalizer, onehot, evaluated_mixtures,
        fluids, config, radius=ts.radius_norm, budget_per_target=ts.target_budget, mode=mode,
        measure=lambda sel: system.measure(sel, fluids, config),
    )

    reached = bool(results and results[0]["success"])
    asked_targets_real = torch.cat([asked_targets_real, p_star_real], dim=0)
    labels = torch.cat(
        [labels, torch.tensor([[1.0 if reached else 0.0]], **TKWARGS)], dim=0
    )
    logger.info("[%s] inverse-design target (%s=%.4g, %s=%.4g) %s",
                PHASE_OPT, system.prop_names[0], float(p_star_real[0, 0]),
                system.prop_names[1], float(p_star_real[0, 1]),
                "reached" if reached else "missed")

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


def _propose_by_cei_nested(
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
    if system is None:
        system = build_system(config)
    realized: List[Candidate] = []
    seen: Set[MixtureKey] = set()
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

    score = gpc_predict_proba(gpc1_model, gpc1_lik, props_norm)
    if gpc2_model is not None:
        score = score * gpc_predict_proba(gpc2_model, gpc2_lik, props_norm)
    if gpr2 is not None and system.is_valid(best_eta):
        try:
            ei = LogExpectedImprovement(gpr2, best_f=best_eta)
            with torch.no_grad():
                score = score * ei(props_norm.unsqueeze(1)).exp()
        except Exception as exc:
            logger.debug("EI term skipped: %s", exc)

    best = realized[int(torch.argmax(score).item())]
    scbo_keys.add(mixture_key_canonical(best.j1, best.j2, best.x1))
    return best


def _exploitation_loop_joint(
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
    scbo_u: List[List[float]],
    scbo_eta: List[float],
    system_budget: int,
    mode: str = "mixture",
    n_screen: int = 64,
    system: Optional[System] = None,
    radius: float = 0.05,
) -> tuple[float, str, int]:
    ts = config.twostage
    if system is None:
        system = build_system(config)
    x_gpc, y_gpc = _reachability_training_set(asked_targets_real, labels, p_real, normalizer)
    if float(y_gpc.min()) == float(y_gpc.max()):
        logger.info("[%s] reachability labels are single-class; skipping Step 8", PHASE_OPT)
        return best_eta, best_name, order
    inverse = ts.step8_proposal == "inverse"
    if not inverse:
        logger.warning(
            "[%s] step8_proposal=%r is the DEPRECATED forward-screening ablation, not the "
            "paper's inverse design. Its candidate pool is near-equimolar only, and its "
            "Monte-Carlo screens are billed through RunWriter.",
            PHASE_OPT, ts.step8_proposal,
        )

    gpc1_model, gpc1_lik = train_gpc(x_gpc, y_gpc, steps=ts.gpc_steps, lr=ts.gpc_lr)

    budget = system_budget
    failures = 0
    iteration = 0
    while ts.failure_allowance <= 0 or failures < ts.failure_allowance:
        if config.bo.cost_budget is not None:
            if not affords_simulation(writer, config):
                logger.info("[%s] resource exhausted (%.2f of %.1f spent); stopping",
                            PHASE_OPT, writer.cost, resource_pot(config))
                break
        elif budget <= 0:
            break
        iteration += 1
        op_dim = system.op_dim
        gpc2_model = gpc2_lik = gpr2 = None
        if scbo_props:
            props_t = normalizer.to_norm(torch.tensor(scbo_props, **TKWARGS), clip=True)
            u_t = torch.tensor(scbo_u, **TKWARGS).reshape(len(scbo_u), op_dim)
            x_all = torch.cat([props_t, u_t], dim=1)
            valid = [system.is_valid(e) for e in scbo_eta]
            if any(valid) and not all(valid):
                y_valid = torch.tensor([[1.0 if v else 0.0] for v in valid], **TKWARGS)
                gpc2_model, gpc2_lik = train_gpc(x_all, y_valid, steps=ts.gpc_steps,
                                                 lr=ts.gpc_lr, prior_mean=ts.validity_prior_mean)
            if len(scbo_eta) >= 3 and max(scbo_eta) > min(scbo_eta):
                y_eta = torch.tensor([[e] for e in scbo_eta], **TKWARGS)
                gpr2 = fit_target_gp(x_all, y_eta)
        if inverse:
            cur_radius = effective_radius(ts, p_real.shape[0])
            (chosen, u_star, asked_targets_real, labels, metadata,
             p_real) = _propose_by_inverse_design_joint(
                gpc1_model, gpc1_lik, gpc2_model, gpc2_lik, gpr2, best_eta, fluids, onehot,
                scbo_keys, evaluated_mixtures, metadata, p_real, asked_targets_real, labels,
                normalizer, config, mode, writer, system=system, radius=cur_radius,
                iteration=iteration,
            )
            x_gpc, y_gpc = _reachability_training_set(asked_targets_real, labels, p_real, normalizer)
            gpc1_model, gpc1_lik = train_gpc(x_gpc, y_gpc, steps=ts.gpc_steps, lr=ts.gpc_lr)
        else:
            chosen, u_star = _propose_by_cei_joint(
                gpc1_model, gpc1_lik, gpc2_model, gpc2_lik, gpr2, best_eta, fluids, onehot,
                scbo_keys, normalizer, config, mode, n_screen, system=system,
            )
        if chosen is None:
            logger.info("[%s] no novel candidate could be realized; stopping", PHASE_OPT)
            break

        if not affords_simulation(writer, config):
            spent = writer.flush_screens()
            logger.info("[%s] proposal screened %d chemical(s) but no resource remains for a "
                        "simulation (%.2f spent); stopping", PHASE_OPT, spent, writer.cost)
            break

        y_chosen = normalizer.to_norm(
            torch.tensor([[chosen.tc, chosen.pc]], **TKWARGS), clip=True).reshape(-1)
        u = _refine_operating_point(gpc2_model, gpc2_lik, gpr2, best_eta, y_chosen,
                                    op_dim, system, u_star, iteration=iteration)

        eta, op_point = system.evaluate(chosen, u, simulator, config.bo)
        order += 1
        budget -= 1
        writer.record(PHASE_OPT, order, mode, chosen, eta, *op_point)
        scbo_props.append([chosen.tc, chosen.pc])
        scbo_u.append([float(v) for v in u])
        scbo_eta.append(eta)
        logger.info("[%s %d] %s at %s: eta=%.5f", PHASE_OPT, order, chosen.name,
                    tuple(round(float(v), 4) for v in op_point), eta)
        if system.is_valid(eta):
            failures = 0
            if eta > best_eta:
                best_eta, best_name = eta, chosen.name
        else:
            failures += 1

    return best_eta, best_name, order


def _propose_by_inverse_design_joint(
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
    radius: float = 0.05,
    iteration: int = 0,
) -> tuple[Optional[Candidate], torch.Tensor, torch.Tensor, torch.Tensor, List[MixtureKey],
           torch.Tensor]:
    ts = config.twostage
    if system is None:
        system = build_system(config)
    op_dim = system.op_dim

    grid = SobolEngine(dimension=2 + op_dim, scramble=True,
                       seed=derive_seed(8001) + iteration).draw(n_grid).to(**TKWARGS)
    grid_p, grid_u = grid[:, :2], grid[:, 2:]
    score = gpc_predict_proba(gpc1_model, gpc1_lik, grid_p)
    if gpc2_model is not None:
        score = score * gpc_predict_proba(gpc2_model, gpc2_lik, grid)
    if gpr2 is not None and system.is_valid(best_eta):
        try:
            ei = LogExpectedImprovement(gpr2, best_f=best_eta)
            with torch.no_grad():
                score = score * ei(grid.unsqueeze(1)).exp()
        except Exception as exc:
            logger.debug("EI term skipped in inverse design: %s", exc)
    best_row = int(torch.argmax(score).item())
    p_star_real = normalizer.to_real(grid_p[best_row].unsqueeze(0))
    u_star = grid_u[best_row]

    metadata, p_real, evaluated_mixtures, results = run_targeting(
        p_star_real, metadata, p_real, normalizer, onehot, evaluated_mixtures,
        fluids, config, radius=radius, budget_per_target=ts.target_budget, mode=mode,
        measure=lambda sel: system.measure(sel, fluids, config),
    )

    reached = bool(results and results[0]["success"])
    asked_targets_real = torch.cat([asked_targets_real, p_star_real], dim=0)
    labels = torch.cat(
        [labels, torch.tensor([[1.0 if reached else 0.0]], **TKWARGS)], dim=0
    )
    logger.info("[%s] inverse-design target (%s=%.4g, %s=%.4g) %s",
                PHASE_OPT, system.prop_names[0], float(p_star_real[0, 0]),
                system.prop_names[1], float(p_star_real[0, 1]),
                "reached" if reached else "missed")

    p_norm_all = normalizer.to_norm(p_real, clip=False)
    p_star_norm = normalizer.to_norm(p_star_real, clip=False)
    dists = torch.norm(p_norm_all - p_star_norm, dim=-1)
    for row in torch.argsort(dists).tolist():
        cand = system.realize(mode, *metadata[row], fluids, onehot, config)
        if cand is not None:
            scbo_keys.add(mixture_key_canonical(*metadata[row]))
            return cand, u_star, asked_targets_real, labels, metadata, p_real
    return None, u_star, asked_targets_real, labels, metadata, p_real


def _propose_by_cei_joint(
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
) -> tuple[Optional[Candidate], torch.Tensor]:
    if system is None:
        system = build_system(config)
    op_dim = system.op_dim
    realized: List[Candidate] = []
    seen: Set[MixtureKey] = set()
    suggestions = torch.rand(n_screen, onehot.shape[1], **TKWARGS)
    for i in range(n_screen):
        j1, j2, x1 = snap_selection(
            mode, suggestions[i], onehot, set(),
            config.mixture.composition_threshold, config.mixture.min_mole_frac,
            representation=config.bo.chem_representation,
        )
        key = mixture_key_canonical(j1, j2, x1)
        if key in seen:
            continue
        seen.add(key)
        cand = system.realize(mode, j1, j2, x1, fluids, onehot, config)
        if cand is not None:
            realized.append(cand)

    u_zero = torch.zeros(op_dim, **TKWARGS)
    if not realized:
        return None, u_zero

    props_norm = normalizer.to_norm(
        torch.tensor([[c.tc, c.pc] for c in realized], **TKWARGS), clip=True
    )
    n_u = 64 if op_dim > 0 else 1
    u_grid = (SobolEngine(dimension=op_dim, scramble=True, seed=derive_seed(8002))
              .draw(n_u).to(**TKWARGS) if op_dim > 0 else torch.zeros(1, 0, **TKWARGS))
    p_rep = props_norm.repeat_interleave(n_u, dim=0)
    u_rep = u_grid.repeat(props_norm.shape[0], 1)
    pts = torch.cat([p_rep, u_rep], dim=1)

    score = gpc_predict_proba(gpc1_model, gpc1_lik, p_rep)
    if gpc2_model is not None:
        score = score * gpc_predict_proba(gpc2_model, gpc2_lik, pts)
    if gpr2 is not None and system.is_valid(best_eta):
        try:
            ei = LogExpectedImprovement(gpr2, best_f=best_eta)
            with torch.no_grad():
                score = score * ei(pts.unsqueeze(1)).exp()
        except Exception as exc:
            logger.debug("EI term skipped: %s", exc)

    flat = int(torch.argmax(score).item())
    best = realized[flat // n_u]
    scbo_keys.add(mixture_key_canonical(best.j1, best.j2, best.x1))
    return best, u_rep[flat]
