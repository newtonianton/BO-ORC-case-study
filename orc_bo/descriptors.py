from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import torch

from .config import AppConfig
from .pipelines.common import Fluid, TKWARGS
from .targeting import PropNormalizer

_DESCRIPTOR_CSV = Path(__file__).resolve().parent / "data" / "fluid_descriptors.csv"


@lru_cache(maxsize=1)
def _load_descriptor_table() -> Tuple[Tuple[str, ...], dict]:
    with open(_DESCRIPTOR_CSV, encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        cols = tuple(header[1:])
        table = {row[0]: [float(v) for v in row[1:]] for row in reader if row}
    return cols, table


def descriptor_matrix(fluids: List[Fluid]) -> Tuple[torch.Tensor, PropNormalizer]:
    cols, table = _load_descriptor_table()
    missing = [f.name for f in fluids if f.name not in table]
    if missing:
        raise KeyError(
            f"{len(missing)} fluid(s) absent from {_DESCRIPTOR_CSV.name}: {missing[:5]}... "
            "re-run scripts/compute_descriptors.py after updating fluid_smiles.csv"
        )
    raw = torch.tensor([table[f.name] for f in fluids], **TKWARGS)
    normalizer = PropNormalizer(cols, lower_shrink=1.0, upper_expand=1.0)
    normalizer.fit_from_real_points(raw)
    return normalizer.to_norm(raw, clip=True), normalizer


def feature_matrix(fluids: List[Fluid], config: AppConfig) -> torch.Tensor:
    rep = config.bo.chem_representation
    if rep == "onehot":
        return torch.eye(len(fluids), **TKWARGS)
    if rep == "descriptor":
        return descriptor_matrix(fluids)[0]
    raise ValueError(
        f"unknown chem_representation {rep!r}; expected 'onehot' or 'descriptor'"
    )
