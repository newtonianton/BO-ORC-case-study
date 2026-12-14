from __future__ import annotations

from typing import Optional, Set, Tuple, Union

import numpy as np
import torch

from .config import MixtureConfig
from .logging_setup import get_logger

logger = get_logger(__name__)

_MIX_DEFAULTS = MixtureConfig()
MIN_MOLE_FRAC: float = _MIX_DEFAULTS.min_mole_frac
MAX_MOLE_FRAC: float = _MIX_DEFAULTS.max_mole_frac
DEFAULT_COMPOSITION_THRESHOLD: float = _MIX_DEFAULTS.composition_threshold

MixtureKey = Tuple[int, Optional[int], float]


def snap_composition_to_threshold(
    x1: Union[float, torch.Tensor],
    threshold: float = DEFAULT_COMPOSITION_THRESHOLD,
    min_frac: float = MIN_MOLE_FRAC,
    max_frac: float = MAX_MOLE_FRAC,
) -> float:
    x1_val = float(x1.item()) if isinstance(x1, torch.Tensor) else float(x1)
    snapped = round(x1_val / threshold) * threshold
    return float(np.clip(snapped, min_frac, max_frac))


def is_composition_novel(
    j1: int,
    j2: Optional[int],
    x1: float,
    evaluated_mixtures: Set[MixtureKey],
    composition_threshold: float = DEFAULT_COMPOSITION_THRESHOLD,
) -> bool:
    if j2 is None:
        return False

    edge_canonical = tuple(sorted((j1, j2)))
    for e1, e2, x_eval in evaluated_mixtures:
        if e2 is None:
            continue
        if tuple(sorted((e1, e2))) != edge_canonical:
            continue
        if (j1, j2) == (e1, e2):
            x_diff = abs(x1 - x_eval)
        else:
            x_diff = abs(x1 - (1.0 - x_eval))
        if x_diff < composition_threshold - 1e-9:
            return False
    return True


def snap_to_vertex(x_suggestion: torch.Tensor, onehot_tensor: torch.Tensor) -> int:
    distances = torch.norm(onehot_tensor - x_suggestion.unsqueeze(0), dim=1)
    return int(torch.argmin(distances).item())


def snap_to_mixture(
    x_suggestion: torch.Tensor,
    onehot_tensor: torch.Tensor,
    evaluated_mixtures: Set[MixtureKey],
    min_frac: float = MIN_MOLE_FRAC,
    composition_threshold: float = DEFAULT_COMPOSITION_THRESHOLD,
) -> MixtureKey:
    t_dim = onehot_tensor.shape[0]
    max_frac = 1.0 - min_frac

    distances = torch.norm(onehot_tensor - x_suggestion.unsqueeze(0), dim=1)
    j1 = int(torch.argmin(distances).item())

    v1 = onehot_tensor[j1]
    v_suggest = x_suggestion - v1
    v_suggest_norm = torch.norm(v_suggest)
    if v_suggest_norm < 1e-8:
        rand_dir = torch.randn(t_dim, device=x_suggestion.device, dtype=x_suggestion.dtype)
        v_suggest_unit = rand_dir / torch.norm(rand_dir)
    else:
        v_suggest_unit = v_suggest / v_suggest_norm

    candidates = []
    for j2 in range(t_dim):
        if j2 == j1:
            continue
        edge_vec = onehot_tensor[j2] - v1
        edge_norm = torch.norm(edge_vec)
        if edge_norm < 1e-8:
            continue
        edge_unit = edge_vec / edge_norm
        cosine_sim = float(torch.dot(v_suggest_unit, edge_unit).item())
        projection = float(torch.dot(v_suggest, edge_vec).item()) / float(edge_norm ** 2)
        x1 = snap_composition_to_threshold(
            1.0 - projection, composition_threshold, min_frac, max_frac
        )
        candidates.append(
            {
                "j2": j2,
                "cosine_sim": cosine_sim,
                "x1": x1,
                "is_novel": is_composition_novel(j1, j2, x1, evaluated_mixtures, composition_threshold),
            }
        )

    if not candidates:
        raise ValueError("Cannot create binary mixture: need at least 2 components")

    candidates.sort(key=lambda c: (not c["is_novel"], -c["cosine_sim"]))
    best = candidates[0]
    return (j1, best["j2"], best["x1"])


def snap_to_vertex_novel(
    x_suggestion: torch.Tensor,
    onehot_tensor: torch.Tensor,
    evaluated: Set["MixtureKey"],
) -> int:
    distances = torch.norm(onehot_tensor - x_suggestion.unsqueeze(0), dim=1)
    for idx in torch.argsort(distances).tolist():
        if (int(idx), None, 1.0) not in evaluated:
            return int(idx)
    return int(torch.argmin(distances).item())


def snap_to_mixture_descriptor(
    x_suggestion: torch.Tensor,
    feat_matrix: torch.Tensor,
    evaluated: Set["MixtureKey"],
    min_frac: float = MIN_MOLE_FRAC,
    composition_threshold: float = DEFAULT_COMPOSITION_THRESHOLD,
    grid_step: float = 0.05,
) -> "MixtureKey":
    t_dim = feat_matrix.shape[0]
    max_frac = 1.0 - min_frac
    grid = torch.arange(min_frac, max_frac + 1e-9, grid_step,
                        device=feat_matrix.device, dtype=feat_matrix.dtype)
    if grid.numel() == 0:
        grid = torch.tensor([0.5], device=feat_matrix.device, dtype=feat_matrix.dtype)

    iu, ju = torch.triu_indices(t_dim, t_dim, offset=1)
    a = feat_matrix[iu]
    b = feat_matrix[ju]
    g = grid.view(-1, 1, 1)
    blends = g * a.unsqueeze(0) + (1.0 - g) * b.unsqueeze(0)
    dists = torch.norm(blends - x_suggestion.view(1, 1, -1), dim=-1)

    order = torch.argsort(dists.flatten())
    n_pair = a.shape[0]
    fallback = None
    for flat in order.tolist():
        gi, pi = divmod(flat, n_pair)
        j1, j2 = int(iu[pi]), int(ju[pi])
        x1 = snap_composition_to_threshold(
            float(grid[gi]), composition_threshold, min_frac, max_frac
        )
        if fallback is None:
            fallback = (j1, j2, x1)
        if is_composition_novel(j1, j2, x1, evaluated, composition_threshold):
            return (j1, j2, x1)
    return fallback


def snap_selection(
    mode: str,
    x_suggestion: torch.Tensor,
    onehot_tensor: torch.Tensor,
    evaluated: Set["MixtureKey"],
    composition_threshold: float = DEFAULT_COMPOSITION_THRESHOLD,
    min_frac: float = MIN_MOLE_FRAC,
    representation: str = "onehot",
) -> "MixtureKey":
    if mode == "pure":
        return (snap_to_vertex_novel(x_suggestion, onehot_tensor, evaluated), None, 1.0)
    if representation == "descriptor":
        return snap_to_mixture_descriptor(
            x_suggestion, onehot_tensor, evaluated,
            min_frac=min_frac, composition_threshold=composition_threshold,
        )
    return snap_to_mixture(
        x_suggestion, onehot_tensor, evaluated,
        min_frac=min_frac, composition_threshold=composition_threshold,
    )


def simplex_row(onehot_tensor: torch.Tensor, j1: int, j2: Optional[int], x1: float) -> torch.Tensor:
    if j2 is None:
        return onehot_tensor[j1]
    return x1 * onehot_tensor[j1] + (1.0 - x1) * onehot_tensor[j2]


def make_refprop_mixture_string(fluid1: str, fluid2: str, x1: float) -> str:
    x2 = 1.0 - x1
    return f"REFPROP::{fluid1}[{x1:.8f}]&{fluid2}[{x2:.8f}]"


def edge_key_canonical(j1: int, j2: int) -> Optional[Tuple[int, int]]:
    if j1 == j2:
        return None
    return tuple(sorted((j1, j2)))


def mixture_key_canonical(j1: int, j2: Optional[int], x1: float) -> MixtureKey:
    if j2 is None:
        return (j1, None, 1.0)
    if j1 < j2:
        return (j1, j2, x1)
    return (j2, j1, 1.0 - x1)


def format_mixture_name(fluid1: str, fluid2: Optional[str], x1: float) -> str:
    if fluid2 is None:
        return fluid1
    x2 = 1.0 - x1
    return f"{fluid1}[{x1:.2f}]&{fluid2}[{x2:.2f}]"
