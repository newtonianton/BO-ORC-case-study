from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import torch

from ..config import AppConfig


@dataclass
class System:

    name: str
    prop_names: Tuple[str, str]
    prop_cols: Tuple[str, str]
    op_cols: Tuple[str, ...]
    op_dim: int

    load_library: Callable[[Path], List[Any]]
    feature_matrix: Callable[[List[Any], AppConfig], torch.Tensor]

    realize: Callable[..., Optional[Any]]
    measure: Callable[..., Optional[torch.Tensor]]

    make_simulator: Callable[[AppConfig], Any]
    inner_optimize: Callable[..., Tuple[float, ...]]
    op_bounds: Callable[..., Optional[torch.Tensor]]
    evaluate: Callable[..., Tuple[float, Tuple[float, ...]]]
    infeasible_penalty: Callable[[Any], float]
    is_valid: Callable[[float], bool]

    target_band: Callable[..., Tuple[Tuple[float, float], Tuple[float, float]]]

    reports: Callable[[Any], List[str]]
