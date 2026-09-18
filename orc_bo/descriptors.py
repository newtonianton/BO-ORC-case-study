"""Chemical feature matrices for the surrogate GP, and the one-hot/descriptor toggle.

The representation the GP sees is a matrix ``M`` whose row ``j`` is fluid ``j``'s feature
vector; a mixture is the composition blend ``x1*M[j1] + (1-x1)*M[j2]`` (the same rule the
one-hot code already uses). Two representations are available, selected by
``config.bo.chem_representation``:

* ``"onehot"`` (default) -- ``M = I`` (identity). Every pair of distinct fluids is exactly
  sqrt(2) apart, so the GP cannot generalise across chemicals: measuring one fluid tells it
  nothing about a similar one. This is the historical behaviour and stays byte-identical.
* ``"descriptor"`` -- ``M`` = the normalised physico-chemical descriptor matrix from
  ``data/fluid_descriptors.csv`` (a small curated set: MW, logP, TPSA, H-bond donors/acceptors,
  rotatable bonds, ring count). Chemically similar fluids sit close together, so the GP can
  transfer information -- the whole point of the ablation.

Descriptors are read from a committed CSV that ``scripts/compute_descriptors.py`` produced with
RDKit **offline**, so RDKit is not a runtime dependency and the cluster environment is unchanged.
"""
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
    """(column names, {fluid_name: [values]}) from the committed descriptor CSV."""
    with open(_DESCRIPTOR_CSV, encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        cols = tuple(header[1:])                       # drop the leading "fluid" column
        table = {row[0]: [float(v) for v in row[1:]] for row in reader if row}
    return cols, table


def descriptor_matrix(fluids: List[Fluid]) -> Tuple[torch.Tensor, PropNormalizer]:
    """Normalised descriptor matrix aligned to ``fluids`` (row j = fluids[j]).

    Each descriptor column is min-max scaled to ``[0, 1]`` across the whole library, so the
    features are on a common scale and any composition blend stays inside ``[0, 1]`` -- which is
    what keeps the acquisition box ``[0, 1]^d`` valid, exactly as for one-hot. ``PropNormalizer``
    with unit margins is a plain min-max (its asymmetric margins are for target sampling, not
    feature scaling), so it is reused here rather than duplicated.
    """
    cols, table = _load_descriptor_table()
    missing = [f.name for f in fluids if f.name not in table]
    if missing:
        raise KeyError(
            f"{len(missing)} fluid(s) absent from {_DESCRIPTOR_CSV.name}: {missing[:5]}... "
            "re-run scripts/compute_descriptors.py after updating fluid_smiles.csv"
        )
    raw = torch.tensor([table[f.name] for f in fluids], **TKWARGS)   # (t_dim, d)
    normalizer = PropNormalizer(cols, lower_shrink=1.0, upper_expand=1.0)  # -> plain min-max
    normalizer.fit_from_real_points(raw)
    return normalizer.to_norm(raw, clip=True), normalizer


def feature_matrix(fluids: List[Fluid], config: AppConfig) -> torch.Tensor:
    """The representation matrix the GP sees, selected by ``config.bo.chem_representation``.

    ``"onehot"`` -> identity (each fluid an orthogonal corner); ``"descriptor"`` -> the
    normalised physico-chemical matrix. Both have one row per fluid, so every downstream call
    site (``simplex_row``, the snap functions, the acquisition bounds derived from
    ``M.shape[1]``) adapts automatically.
    """
    rep = config.bo.chem_representation
    if rep == "onehot":
        return torch.eye(len(fluids), **TKWARGS)
    if rep == "descriptor":
        return descriptor_matrix(fluids)[0]
    raise ValueError(
        f"unknown chem_representation {rep!r}; expected 'onehot' or 'descriptor'"
    )
