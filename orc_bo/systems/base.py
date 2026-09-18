"""The System seam: everything a case study must provide to the BO pipelines.

Both pipelines (one-stage and two-stage) are generic BO machinery over a discrete chemical
library with a 2-D targeted property space and an inner operating-point optimization. What
makes a run an *ORC* run — REFPROP lookups, the cycle simulator, the pressure SCBO — enters
only through a :class:`System` instance. A second case study (e.g. the Hammond A.12 membrane
problem) supplies its own instance; the pipelines do not change.

Conventions the pipelines rely on:

* The library is an ordered list of :class:`~orc_bo.pipelines.common.Fluid` items (a name
  plus a backend alias; non-ORC systems may reuse ``name`` for both).
* ``Candidate.tc`` / ``Candidate.pc`` hold the TWO TARGETED PROPERTIES of the candidate —
  (Tc, Pc) for ORC, (log10 P_A, alpha) for the membrane — whatever ``measure`` returns.
  All property-space machinery (PropNormalizer, GPR1/GPC1/GPR2/GPC2, targeting) reads them
  through this convention, which is what keeps it system-agnostic.
* ``inner_optimize`` returns ``(objective, *operating_point)`` with the objective MAXIMIZED
  and recorded in the ``eta`` results column (so the aggregation layer works unchanged);
  an infeasible candidate returns the system's penalty with sentinel operating values.
* Screens are registered through :func:`orc_bo.thermo.mark_screen` (or performed by
  functions that already do), so the RunWriter cost model bills every system identically.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import torch

from ..config import AppConfig, BOConfig


@dataclass
class System:
    """A case study, as the bundle of capabilities the pipelines consume.

    Implemented as a dataclass of callables rather than an ABC so a system module is just a
    factory function returning one instance — no subclass boilerplate, and the ORC instance
    can delegate to the existing module-level functions unchanged.
    """

    name: str
    # PropNormalizer axis names and the results-CSV column names for (cand.tc, cand.pc).
    prop_names: Tuple[str, str]
    prop_cols: Tuple[str, str]
    # Results-CSV column names for the inner optimizer's operating point.
    op_cols: Tuple[str, ...]

    # library / features -----------------------------------------------------------------
    load_library: Callable[[Path], List[Any]]
    feature_matrix: Callable[[List[Any], AppConfig], torch.Tensor]

    # realization / measurement ----------------------------------------------------------
    # (mode, j1, j2, x1, items, feat, config) -> Candidate | None
    realize: Callable[..., Optional[Any]]
    # ((j1, j2, x1), items, config) -> 1-D property tensor | None (None = failed screen;
    # the attempt is still counted by the screen accounting).
    measure: Callable[..., Optional[torch.Tensor]]

    # inner problem ----------------------------------------------------------------------
    make_simulator: Callable[[AppConfig], Any]
    # (cand, simulator, bo) -> (objective, *operating_point); len == 1 + len(op_cols)
    inner_optimize: Callable[..., Tuple[float, ...]]
    infeasible_penalty: Callable[[Any], float]
    # objective -> did the inner problem find a feasible operating point? ORC's historical
    # convention is ``eta > 0``; systems whose feasible objectives can be negative (the
    # membrane) test against their infeasibility sentinel instead.
    is_valid: Callable[[float], bool]

    # two-stage specifics ----------------------------------------------------------------
    # (normalizer, config) -> ((p1_lo, p1_hi), (p2_lo, p2_hi)) target-sampling box in REAL
    # property units (the ORC implementation carries the Tc-band logic).
    target_band: Callable[..., Tuple[Tuple[float, float], Tuple[float, float]]]

    # diagnostics ------------------------------------------------------------------------
    reports: Callable[[Any], List[str]]
