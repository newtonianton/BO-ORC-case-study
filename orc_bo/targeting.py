from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

if TYPE_CHECKING:
    from .pipelines.common import Fluid

import gpytorch
from botorch.acquisition import qLogExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.quasirandom import SobolEngine

from .config import AppConfig
from .geometry import (
    MixtureKey, format_mixture_name, mixture_key_canonical, simplex_row, snap_selection,
)
from .logging_setup import get_logger
from .pipelines.common import TKWARGS
from .seeding import base_seed
from . import thermo

logger = get_logger(__name__)


class PropNormalizer:

    def __init__(
        self,
        prop_names: Sequence[str],
        lower_shrink: float = 0.5,
        upper_expand: float = 1.5,
    ) -> None:
        self.prop_names = list(prop_names)
        self.lower_shrink = lower_shrink
        self.upper_expand = upper_expand
        self.bounds: Optional[Dict[str, torch.Tensor]] = None

    def _bounds_from_observed(self, vmin: float, vmax: float) -> Tuple[float, float]:
        if vmin >= 0 and vmax >= 0:
            lb = 0.0 if vmin == 0 else vmin * self.lower_shrink
            ub = vmax * self.upper_expand
        elif vmax <= 0 and vmin <= 0:
            lb = vmin * self.upper_expand
            ub = 0.0 if vmax == 0 else vmax * self.lower_shrink
        else:
            lb, ub = vmin * self.upper_expand, vmax * self.upper_expand
        if not (np.isfinite(lb) and np.isfinite(ub)):
            lb, ub = vmin, vmax
        if lb == ub:
            span = max(1.0, abs(vmax - vmin))
            lb -= 0.01 * span
            ub += 0.01 * span
        if lb > ub:
            lb, ub = min(lb, ub), max(lb, ub)
        return lb, ub

    def fit_from_real_points(self, p_real: torch.Tensor) -> Dict[str, torch.Tensor]:
        obs = p_real.detach().cpu().numpy()
        vmin, vmax = np.nanmin(obs, axis=0), np.nanmax(obs, axis=0)
        lbs, ubs = [], []
        for j in range(obs.shape[1]):
            lb, ub = self._bounds_from_observed(float(vmin[j]), float(vmax[j]))
            lbs.append(lb)
            ubs.append(ub)
        self.bounds = {
            "lower": torch.tensor(lbs, **TKWARGS),
            "upper": torch.tensor(ubs, **TKWARGS),
        }
        return self.bounds

    def maybe_expand(self, p_real: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], bool]:
        old = self.bounds
        new = self.fit_from_real_points(p_real)
        changed = old is None or not (
            torch.allclose(old["lower"], new["lower"]) and torch.allclose(old["upper"], new["upper"])
        )
        return self.bounds, changed

    def to_real(self, z_norm: torch.Tensor) -> torch.Tensor:
        lb, ub = self.bounds["lower"], self.bounds["upper"]
        return lb + z_norm * (ub - lb)

    def to_norm(self, p_real: torch.Tensor, clip: bool = True) -> torch.Tensor:
        lb, ub = self.bounds["lower"], self.bounds["upper"]
        z = (p_real - lb) / (ub - lb)
        return z.clamp(0, 1) if clip else z


def success_mask(
    p_norm: torch.Tensor, targets_norm: torch.Tensor, radius: float
) -> Tuple[List[bool], List[int], List[float]]:
    flags, rows, dists = [], [], []
    for k in range(targets_norm.shape[0]):
        d = torch.norm(p_norm - targets_norm[k].unsqueeze(0), dim=-1)
        dmin, arg = torch.min(d, dim=0)
        ok = float(dmin) <= radius
        flags.append(ok)
        rows.append(int(arg.item()) if ok else -1)
        dists.append(float(dmin.item()))
    return flags, rows, dists


def fit_target_gp(x: torch.Tensor, y: torch.Tensor) -> SingleTaskGP:
    model = SingleTaskGP(x, y, outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def fit_property_gp(
    x: torch.Tensor,
    p_norm: torch.Tensor,
    template: Optional[SingleTaskGP] = None,
) -> SingleTaskGP:
    y = p_norm + 1e-8 * torch.randn_like(p_norm)
    model = SingleTaskGP(x, y, outcome_transform=Standardize(m=y.shape[-1]))
    if template is None:
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    else:
        src = template.state_dict()
        dst = model.state_dict()
        for name, val in src.items():
            if name in dst and not name.startswith("outcome_transform.") and dst[name].shape == val.shape:
                dst[name] = val.clone()
        model.load_state_dict(dst)
        model.eval()
    return model


class ApproxGPClassifier(gpytorch.models.ApproximateGP):

    def __init__(self, inducing_points: torch.Tensor, prior_mean: float = 0.0) -> None:
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        if prior_mean != 0.0:
            self.mean_module.initialize(constant=prior_mean)
            self.mean_module.constant.requires_grad_(False)
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=inducing_points.shape[-1])
        )

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def train_gpc(
    x_cls: torch.Tensor,
    y_cls: torch.Tensor,
    steps: int = 200,
    lr: float = 0.1,
    m_inducing: int = 128,
    prior_mean: float = 0.0,
) -> Tuple[ApproxGPClassifier, gpytorch.likelihoods.BernoulliLikelihood]:
    y_flat = y_cls.reshape(-1)
    n_inducing = min(m_inducing, max(32, x_cls.shape[0] // 2))
    inducing = SobolEngine(dimension=x_cls.shape[-1], scramble=True, seed=base_seed()).draw(
        n_inducing
    ).to(**TKWARGS)

    model = ApproxGPClassifier(inducing_points=inducing, prior_mean=prior_mean).to(**TKWARGS)
    likelihood = gpytorch.likelihoods.BernoulliLikelihood().to(**TKWARGS)
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(
        [{"params": model.parameters()}, {"params": likelihood.parameters()}], lr=lr
    )
    elbo = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=x_cls.shape[0])
    for i in range(steps):
        optimizer.zero_grad()
        loss = -elbo(model(x_cls), y_flat)
        loss.backward()
        optimizer.step()
        if (i + 1) % 100 == 0:
            logger.debug("GPC step %d/%d loss=%.4f", i + 1, steps, float(loss.item()))
    model.eval()
    likelihood.eval()
    return model, likelihood


@torch.no_grad()
def gpc_predict_proba(
    model: ApproxGPClassifier,
    likelihood: gpytorch.likelihoods.BernoulliLikelihood,
    x: torch.Tensor,
) -> torch.Tensor:
    with gpytorch.settings.fast_pred_var():
        return likelihood(model(x)).mean


def greedy_maximin(
    selected: Optional[torch.Tensor], candidates: torch.Tensor, k: int
) -> torch.Tensor:
    if k <= 0 or candidates.numel() == 0:
        return candidates[:0]

    chosen_idx: List[int] = []
    if selected is None or selected.numel() == 0:
        centroid = candidates.mean(dim=0, keepdim=True)
        chosen_idx.append(int(torch.argmax(torch.norm(candidates - centroid, dim=1))))
    else:
        min_d = torch.cdist(candidates, selected).min(dim=1).values
        chosen_idx.append(int(torch.argmax(min_d)))

    while len(chosen_idx) < min(k, candidates.shape[0]):
        sel = candidates[chosen_idx]
        pool = sel if (selected is None or selected.numel() == 0) else torch.cat([selected, sel], dim=0)
        min_d = torch.cdist(candidates, pool).min(dim=1).values
        min_d[chosen_idx] = -1.0
        chosen_idx.append(int(torch.argmax(min_d)))

    return candidates[chosen_idx]


def run_targeting(
    targets_real: torch.Tensor,
    metadata: List[MixtureKey],
    p_real: torch.Tensor,
    normalizer: PropNormalizer,
    onehot: torch.Tensor,
    evaluated_mixtures: set[MixtureKey],
    fluids: List["Fluid"],
    config: AppConfig,
    radius: float = 0.05,
    budget_per_target: int = 2,
    mode: str = "mixture",
    measure=None,
) -> Tuple[List[MixtureKey], torch.Tensor, set[MixtureKey], List[dict]]:
    if measure is None:
        def measure(selection: MixtureKey):
            j1, j2, x1 = selection
            f1 = fluids[j1]
            f2 = fluids[j2] if j2 is not None else None
            try:
                tc, pc = thermo.critical_properties(
                    f1.name, f2.name if f2 else None, x1, config.thermo,
                    refprop1=f1.refprop, refprop2=f2.refprop if f2 else None,
                )
            except thermo.ThermoError as exc:
                logger.warning("Targeting screen failed for %s: %s",
                               format_mixture_name(f1.name, f2.name if f2 else None, x1), exc)
                return None
            if not np.isfinite(tc) or not np.isfinite(pc):
                logger.warning("Targeting: invalid properties for %s",
                               format_mixture_name(f1.name, f2.name if f2 else None, x1))
                return None
            return torch.tensor([tc, pc], **TKWARGS)

    if targets_real.numel() == 0:
        normalizer.maybe_expand(p_real)
        return metadata, p_real, evaluated_mixtures, []

    normalizer.maybe_expand(p_real)
    targets_norm = normalizer.to_norm(targets_real, clip=False)
    pre_flags, pre_rows, pre_dmin = success_mask(
        normalizer.to_norm(p_real, clip=False), targets_norm, radius
    )

    n_targets = targets_norm.shape[0]
    tries_left = [budget_per_target] * n_targets
    done = list(pre_flags)
    hit_row = [r if r >= 0 else None for r in pre_rows]
    hit_dist = list(pre_dmin)

    def _pure_exhausted() -> bool:
        return mode == "pure" and all(
            (i, None, 1.0) in evaluated_mixtures for i in range(len(fluids))
        )

    if _pure_exhausted() or not any((not done[k]) and tries_left[k] > 0 for k in range(n_targets)):
        results = [
            {"success": done[k], "row": hit_row[k] if done[k] else None,
             "dist": hit_dist[k] if done[k] else None}
            for k in range(n_targets)
        ]
        return metadata, p_real, evaluated_mixtures, results

    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([config.bo.mc_samples]))
    t_dim = onehot.shape[1]
    bounds = torch.stack([torch.zeros(t_dim, **TKWARGS), torch.ones(t_dim, **TKWARGS)])

    def x_rows() -> torch.Tensor:
        rows = [simplex_row(onehot, j1, j2, x1) for (j1, j2, x1) in metadata]
        return torch.stack(rows, dim=0)

    x_train = x_rows()
    gpr1: Optional[SingleTaskGP] = None
    bounds_changed = False
    added_any = True
    round_id = 0
    while any((not done[k]) and tries_left[k] > 0 for k in range(n_targets)):
        if _pure_exhausted():
            break
        round_id += 1
        active = [k for k in range(n_targets) if not done[k] and tries_left[k] > 0]
        p_norm = normalizer.to_norm(p_real, clip=False)
        targets_norm = normalizer.to_norm(targets_real, clip=False)

        if gpr1 is None or bounds_changed:
            gpr1 = fit_property_gp(x_train, p_norm)
        elif added_any:
            gpr1 = fit_property_gp(x_train, p_norm, template=gpr1)
        proposed: Dict[int, MixtureKey] = {}
        claimed: set[MixtureKey] = set()
        for k in active:
            target_k = targets_norm[k]
            best_f = -torch.norm(p_norm - target_k.unsqueeze(0), dim=-1).min()
            objective = GenericMCObjective(
                lambda samples, X=None, t=target_k: -torch.norm(samples - t, dim=-1)
            )
            acqf = qLogExpectedImprovement(
                model=gpr1, best_f=best_f, sampler=sampler, objective=objective
            )
            x_cand, _ = optimize_acqf(
                acq_function=acqf, bounds=bounds, q=1,
                num_restarts=min(config.bo.num_restarts, 2 * t_dim),
                raw_samples=config.bo.raw_samples,
                options={"batch_limit": 5, "maxiter": 200},
            )
            selection = snap_selection(
                mode, x_cand.squeeze(0), onehot, evaluated_mixtures,
                composition_threshold=config.mixture.composition_threshold,
                min_frac=config.mixture.min_mole_frac,
                representation=config.bo.chem_representation,
            )
            key = mixture_key_canonical(*selection)
            if key not in evaluated_mixtures and key not in claimed:
                proposed[k] = selection
                claimed.add(key)

        if not proposed:
            for k in active:
                tries_left[k] = 0
            continue

        added_any = False
        for k, (j1, j2, x1) in proposed.items():
            evaluated_mixtures.add(mixture_key_canonical(j1, j2, x1))
            tries_left[k] -= 1
            props = measure((j1, j2, x1))
            if props is None:
                continue
            metadata.append((j1, j2, x1))
            p_real = torch.cat([p_real, props.unsqueeze(0)], dim=0)
            x_train = torch.cat([x_train, simplex_row(onehot, j1, j2, x1).unsqueeze(0)], dim=0)
            added_any = True

        _, bounds_changed = normalizer.maybe_expand(p_real)
        p_norm = normalizer.to_norm(p_real, clip=False)
        targets_norm = normalizer.to_norm(targets_real, clip=False)
        for k in range(n_targets):
            if done[k]:
                continue
            dmin, arg = torch.min(torch.norm(p_norm - targets_norm[k].unsqueeze(0), dim=-1), dim=0)
            if float(dmin) <= radius:
                done[k], hit_row[k], hit_dist[k] = True, int(arg.item()), float(dmin.item())

    results = [
        {"success": done[k], "row": hit_row[k] if done[k] else None,
         "dist": hit_dist[k] if done[k] else None}
        for k in range(n_targets)
    ]
    return metadata, p_real, evaluated_mixtures, results
