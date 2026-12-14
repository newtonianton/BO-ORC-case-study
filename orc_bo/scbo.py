from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from torch import Tensor
from torch.quasirandom import SobolEngine

from botorch.exceptions import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.generation.sampling import ConstrainedMaxPosteriorSampling
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.utils.transforms import unnormalize
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood

from .config import BOConfig
from .logging_setup import get_logger
from .orc_model import ORCSimulator
from .pipelines.common import TKWARGS
from .seeding import derive_seed
from . import thermo

logger = get_logger(__name__)

OperatingPoint = Tuple[float, float, float]


@dataclass
class ScboState:

    dim: int
    batch_size: int
    length: float = 0.8
    length_min: float = 0.5 ** 6
    length_max: float = 1.6
    failure_counter: int = 0
    failure_tolerance: int = field(default=0)
    success_counter: int = 0
    success_tolerance: int = 3
    n_constraints: int = 3
    best_value: float = -float("inf")
    best_constraint_values: Tensor | None = None
    restart_triggered: bool = False

    def __post_init__(self) -> None:
        self.failure_tolerance = math.ceil(
            max(4.0 / self.batch_size, self.dim / self.batch_size)
        )
        if self.best_constraint_values is None:
            self.best_constraint_values = torch.ones(self.n_constraints, **TKWARGS) * torch.inf


def _update_trust_region(state: ScboState) -> ScboState:
    if state.success_counter == state.success_tolerance:
        state.length = min(2.0 * state.length, state.length_max)
        state.success_counter = 0
    elif state.failure_counter == state.failure_tolerance:
        state.length /= 2.0
        state.failure_counter = 0
    if state.length < state.length_min:
        state.restart_triggered = True
    return state


def best_feasible_index(y: Tensor, c: Tensor) -> Tensor:
    feasible = (c <= 0).all(dim=-1)
    if feasible.any():
        scored = y.clone()
        scored[~feasible] = -float("inf")
        return scored.argmax()
    return c.clamp(min=0).sum(dim=-1).argmin()


def _seed_state(state: ScboState, y_init: Tensor, c_init: Tensor) -> ScboState:
    y_flat = y_init.squeeze(-1)
    idx = best_feasible_index(y_flat, c_init)
    state.best_value = float(y_flat[idx].item())
    state.best_constraint_values = c_init[idx].clone()
    return state


def _update_state(state: ScboState, y_new: Tensor, c_new: Tensor) -> ScboState:
    y_flat = y_new.squeeze(-1)
    idx = best_feasible_index(y_flat, c_new)
    y, c = y_flat[idx], c_new[idx]
    if (c <= 0).all():
        threshold = state.best_value + 1e-3 * abs(state.best_value)
        improved = bool(y > threshold) or bool((state.best_constraint_values > 0).any())
    else:
        v_next = c.clamp(min=0).sum(dim=-1)
        v_incumbent = state.best_constraint_values.clamp(min=0).sum(dim=-1)
        improved = bool(v_next < v_incumbent)

    if improved:
        state.success_counter += 1
        state.failure_counter = 0
        state.best_value = float(y.item())
        state.best_constraint_values = c.clone()
    else:
        state.success_counter = 0
        state.failure_counter += 1
    return _update_trust_region(state)


def _fit_gp(
    x: Tensor, y: Tensor, dim: int, noise: float, max_noise: float, standardize: bool
) -> SingleTaskGP:
    covar = ScaleKernel(
        MaternKernel(nu=2.5, ard_num_dims=dim, lengthscale_constraint=Interval(0.005, 4.0))
    )
    try:
        outcome_transform = Standardize(m=1) if standardize else None
        model = SingleTaskGP(
            x, y, torch.full_like(y, noise), covar_module=covar, outcome_transform=outcome_transform
        )
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
    except ModelFittingError:
        if noise >= max_noise:
            raise
        logger.debug("GP fit failed at noise=%g; retrying at %g", noise, noise * 10)
        return _fit_gp(x, y, dim, noise * 10, max_noise, standardize)
    return model


def _derive_pressure_bounds(
    wf: str, simulator: ORCSimulator, bo: BOConfig, ptr_bar: float, pcrit_bar: float,
) -> Tuple[float, float, float, float]:
    o = simulator.orc
    buf = bo.bounds_temp_buffer_k

    def p_bar_at(t_c: float, quality: float, fallback: float) -> float:
        try:
            p_bar = thermo.saturation_pressure_at_temperature(
                wf, t_c + 273.15, simulator.backend, quality=quality
            ) / 1e5
        except thermo.ThermoError:
            return fallback
        if not math.isfinite(p_bar) or not (ptr_bar <= p_bar <= pcrit_bar):
            return fallback
        return p_bar

    p_evap_lo = p_bar_at(o.t_in_sink_c - buf, 1.0, ptr_bar)
    p_evap_hi = p_bar_at(o.t_in_source_c - o.pinch_evap_k + buf, 1.0, pcrit_bar)
    if p_evap_lo >= p_evap_hi:
        p_evap_lo, p_evap_hi = ptr_bar, pcrit_bar

    p_cond_lo = p_bar_at(o.t_in_sink_c + o.pinch_cond_k - buf, 0.0, ptr_bar)
    p_cond_hi = p_bar_at(o.t_in_sink_c + o.pinch_cond_k + 3.0 * buf, 0.0, pcrit_bar)
    if p_cond_lo >= p_cond_hi:
        p_cond_lo, p_cond_hi = ptr_bar, pcrit_bar

    return p_evap_lo, p_evap_hi, p_cond_lo, p_cond_hi


def _grid_polish(
    wf: str,
    simulator: ORCSimulator,
    bo: BOConfig,
    p_evap_lo: float,
    p_evap_hi: float,
    p_cond_lo: float,
    p_cond_hi: float,
) -> Optional[OperatingPoint]:

    def best_on(pe_lo: float, pe_hi: float, pc_lo: float, pc_hi: float,
                n: int) -> Optional[OperatingPoint]:
        best: Optional[OperatingPoint] = None
        for i in range(n):
            pe = pe_lo * (pe_hi / pe_lo) ** (i / (n - 1))
            for j in range(n):
                pc = pc_lo * (pc_hi / pc_lo) ** (j / (n - 1))
                if pc >= pe:
                    continue
                r = simulator.simulate(wf, pe, pc)
                if (r.eta > 0 and r.sink_pinch <= 0 and r.source_pinch <= 0
                        and (best is None or r.eta > best[0])):
                    best = (r.eta, pe, pc)
        return best

    best = best_on(p_evap_lo, p_evap_hi, p_cond_lo, p_cond_hi, bo.grid_polish_coarse)
    if best is None:
        return None
    for denom in (bo.grid_polish_coarse - 1, (bo.grid_polish_coarse - 1) * 5):
        _, pe0, pc0 = best
        half_e = (p_evap_hi / p_evap_lo) ** (1.5 / denom)
        half_c = (p_cond_hi / p_cond_lo) ** (1.5 / denom)
        cand = best_on(max(p_evap_lo, pe0 / half_e), min(p_evap_hi, pe0 * half_e),
                       max(p_cond_lo, pc0 / half_c), min(p_cond_hi, pc0 * half_c),
                       bo.grid_polish_fine)
        if cand is not None and cand[0] > best[0]:
            best = cand
    return best


def run_scbo(
    dim: int,
    observe,
    bo: BOConfig,
    seed_offset: int = 0,
    n_constraints: int = 3,
) -> Tuple[Tensor, Tensor, Tensor, ScboState]:
    n_cand = min(bo.n_candidates, max(2000, 200 * dim))
    sobol_init = SobolEngine(dim, scramble=True, seed=derive_seed(7001) + seed_offset)
    x = sobol_init.draw(bo.scbo_n_init).to(**TKWARGS)
    y, c = observe(x)

    state = ScboState(dim, batch_size=bo.batch_size, length=bo.tr_length_init,
                      length_min=bo.tr_length_min, length_max=bo.tr_length_max,
                      success_tolerance=bo.success_tolerance, n_constraints=n_constraints)
    state = _seed_state(state, y, c)
    sobol_batch = SobolEngine(dim, scramble=True, seed=derive_seed(7002) + seed_offset)

    while not state.restart_triggered:
        model = _fit_gp(x, y, dim, bo.gp_noise, bo.gp_max_noise, standardize=True)
        constraint_models = [
            _fit_gp(x, c[:, j:j + 1], dim, bo.gp_noise, bo.gp_max_noise, standardize=False)
            for j in range(c.shape[-1])
        ]

        idx = best_feasible_index(y, c)
        x0 = x[idx].clone()
        half = state.length / 2
        lb = torch.clamp(x0 - half, 0, 1)
        ub = torch.clamp(x0 + half, 0, 1)
        candidates = lb + (ub - lb) * sobol_batch.draw(n_cand).to(**TKWARGS)

        sampler = ConstrainedMaxPosteriorSampling(
            model=model, constraint_model=ModelListGP(*constraint_models), replacement=False
        )
        with torch.no_grad():
            x_next = sampler(candidates, num_samples=bo.batch_size)

        y_next, c_next = observe(x_next)
        state = _update_state(state, y_next, c_next)
        x = torch.cat([x, x_next], dim=0)
        y = torch.cat([y, y_next], dim=0)
        c = torch.cat([c, c_next], dim=0)

    return x, y, c, state


def optimize_operating_conditions(
    wf: str,
    pcrit: float,
    ptriple: float,
    simulator: ORCSimulator,
    bo: BOConfig | None = None,
    seed_offset: int = 0,
) -> OperatingPoint:
    bo = bo or BOConfig()
    dim = bo.scbo_dim
    penalty = simulator.orc.infeasible_penalty

    pcrit_bar = 0.99 * pcrit / 1e5
    ptr_bar = 1.01 * ptriple / 1e5
    if bo.physical_bounds:
        p_evap_lo, p_evap_hi, p_cond_lo, p_cond_hi = _derive_pressure_bounds(
            wf, simulator, bo, ptr_bar, pcrit_bar
        )
    else:
        p_evap_lo, p_evap_hi = ptr_bar, pcrit_bar
        p_cond_lo, p_cond_hi = ptr_bar, pcrit_bar

    if bo.log_pressure_scale:
        bounds = torch.tensor(
            [[math.log(p_evap_lo), math.log(p_cond_lo)],
             [math.log(p_evap_hi), math.log(p_cond_hi)]], **TKWARGS,
        )

        def _to_pressure(real: Tensor) -> Tensor:
            return torch.exp(real)
    else:
        bounds = torch.tensor([[p_evap_lo, p_cond_lo], [p_evap_hi, p_cond_hi]], **TKWARGS)

        def _to_pressure(real: Tensor) -> Tensor:
            return real

    def evaluate(x_unit: Tensor) -> Tuple[float, float, float, float]:
        real = _to_pressure(unnormalize(x_unit, bounds))
        p_evap_bar, p_cond_bar = float(real[0]), float(real[1])
        result = simulator.simulate(wf, p_evap_bar, p_cond_bar)
        return result.eta, result.sink_pinch, result.source_pinch, p_cond_bar - p_evap_bar

    def observe(xs: Tensor) -> Tuple[Tensor, Tensor]:
        objectives, c1, c2, c3 = [], [], [], []
        for x in xs:
            eta, snk, src, dp = evaluate(x)
            objectives.append(eta)
            c1.append(dp)
            c2.append(snk)
            c3.append(src)
        y = torch.tensor(objectives, **TKWARGS).unsqueeze(-1)
        c = torch.tensor(list(zip(c1, c2, c3)), **TKWARGS)
        return y, c

    x, y, c, state = run_scbo(dim, observe, bo, seed_offset=seed_offset, n_constraints=3)

    if (state.best_constraint_values <= 0).all():
        idx = best_feasible_index(y.squeeze(-1), c)
        eta = float(y[idx].item())
        real = _to_pressure(unnormalize(x[idx], bounds))
        result: OperatingPoint = (eta, float(real[0].item()), float(real[1].item()))
    else:
        result = (penalty, -1.0, -1.0)

    if bo.grid_polish:
        polished = _grid_polish(wf, simulator, bo, p_evap_lo, p_evap_hi, p_cond_lo, p_cond_hi)
        if polished is not None and polished[0] > result[0]:
            logger.debug("grid polish improved eta %.5f -> %.5f for %s",
                         result[0], polished[0], wf)
            result = polished
    return result


def optimize_operating_conditions_robust(
    wf: str,
    pcrit: float,
    ptriple: float,
    simulator: ORCSimulator,
    bo: BOConfig | None = None,
    max_retries: int | None = None,
) -> OperatingPoint:
    bo = bo or BOConfig()
    if max_retries is None:
        max_retries = bo.scbo_max_retries

    if not simulator.can_evaluate(wf):
        logger.debug("Backend cannot build %s; skipping SCBO", wf)
        return simulator.orc.infeasible_penalty, -1.0, -1.0

    for attempt in range(max_retries):
        try:
            eta, p_evap, p_cond = optimize_operating_conditions(
                wf, pcrit, ptriple, simulator, bo, seed_offset=attempt
            )
            if eta > 0:
                if attempt > 0:
                    logger.info("SCBO retry %d succeeded (eta=%.5f)", attempt + 1, eta)
                return eta, p_evap, p_cond
            logger.debug("SCBO attempt %d infeasible (eta=%.5f)", attempt + 1, eta)
        except Exception as exc:
            logger.warning("SCBO attempt %d raised %s; retrying", attempt + 1, exc)

    logger.warning("SCBO exhausted %d attempts without a valid point", max_retries)
    penalty = (simulator.orc.infeasible_penalty if simulator else -0.05)
    return penalty, -1.0, -1.0
