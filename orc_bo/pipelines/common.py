from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Set

import numpy as np
import torch
from scipy.stats import qmc
from torch.quasirandom import SobolEngine

from ..config import AppConfig, ThermoBackend
from ..geometry import (
    MixtureKey, format_mixture_name, make_refprop_mixture_string, mixture_key_canonical,
    snap_composition_to_threshold, snap_selection,
)
from ..logging_setup import get_logger
from ..seeding import derive_seed
from .. import thermo

logger = get_logger(__name__)

TKWARGS = {"device": "cpu", "dtype": torch.double}

PHASE_INIT = "INIT"
PHASE_OPT = "OPT"
PHASE_TARGET = "TARGET"


@dataclass(frozen=True)
class Fluid:

    name: str
    refprop: str


def _backend_name(fluid: Fluid, backend: ThermoBackend) -> str:
    return fluid.refprop if backend == "REFPROP" else fluid.name


@dataclass
class Candidate:

    j1: int
    j2: Optional[int]
    x1: float
    fluid1: str
    fluid2: Optional[str]
    name: str
    wf: str
    tc: float
    pc: float
    ptriple: float
    x_feat: torch.Tensor


def load_fluids(csv_path: Path) -> List[Fluid]:
    fluids: List[Fluid] = []
    seen = set()
    with open(csv_path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if row and row[0]:
                name = row[0].strip()
                refprop = row[1].strip() if len(row) > 1 and row[1].strip() else name
                if name and name not in seen:
                    seen.add(name)
                    fluids.append(Fluid(name=name, refprop=refprop))
    if not fluids:
        raise RuntimeError(f"No fluid names found in {csv_path}")
    return fluids


def realize_candidate(
    mode: str,
    j1: int,
    j2: Optional[int],
    x1: float,
    fluids: List[Fluid],
    onehot: torch.Tensor,
    config: AppConfig,
) -> Optional[Candidate]:
    f1 = fluids[j1]
    f2 = fluids[j2] if j2 is not None else None
    backend = config.thermo.backend

    try:
        if mode == "pure" or f2 is None:
            thermo.mark_screen(f1.name, None, 1.0)
            tc, pc = thermo.pure_critical_properties(f1.name, "HEOS")
            ptriple = thermo.triple_pressure(f1.name, "HEOS")
            wf = _backend_name(f1, backend)
            x_feat = onehot[j1].clone()
        else:
            tc, pc = thermo.critical_properties(
                f1.name, f2.name, x1, config.thermo,
                refprop1=f1.refprop, refprop2=f2.refprop,
            )
            ptriple = min(
                thermo.triple_pressure(f1.name, "HEOS"),
                thermo.triple_pressure(f2.name, "HEOS"),
            )
            wf = make_refprop_mixture_string(
                _backend_name(f1, backend), _backend_name(f2, backend), x1
            )
            x_feat = x1 * onehot[j1] + (1.0 - x1) * onehot[j2]
    except thermo.ThermoError as exc:
        logger.warning("Property lookup failed for %s/%s x1=%.3f: %s",
                       f1.name, f2.name if f2 else None, x1, exc)
        return None

    if not np.isfinite(tc) or not np.isfinite(pc):
        logger.warning("Non-finite properties for %s/%s x1=%.3f",
                       f1.name, f2.name if f2 else None, x1)
        return None

    name = format_mixture_name(f1.name, f2.name if mode != "pure" and f2 else None, x1)
    return Candidate(j1, j2, x1, f1.name, f2.name if f2 else None,
                     name, wf, tc, pc, ptriple, x_feat)


def init_composition(
    j2: Optional[int], x1: float, rng: "np.random.Generator", config: AppConfig
) -> float:
    if j2 is None or not config.mixture.init_uniform_composition:
        return x1
    lo = config.mixture.min_mole_frac
    return snap_composition_to_threshold(
        float(rng.uniform(lo, 1.0 - lo)), config.mixture.composition_threshold,
        lo, config.mixture.max_mole_frac,
    )


def resource_pot(config: AppConfig) -> float:
    return (config.bo.cost_budget or 0.0) * config.bo.process_cost


def affords_simulation(writer: "RunWriter", config: AppConfig) -> bool:
    if config.bo.cost_budget is None:
        return True
    spent = writer.cost + writer.pending_screen_cost()
    return spent + config.bo.process_cost <= resource_pot(config) + 1e-9


def initial_operating_points(op_dim: int, n: int) -> torch.Tensor:
    if op_dim <= 0 or n <= 0:
        return torch.zeros((max(0, n), max(0, op_dim)), **TKWARGS)
    return SobolEngine(op_dim, scramble=True, seed=derive_seed(9101)).draw(n).to(**TKWARGS)


def initial_design(
    mode: str,
    fluids: List[Fluid],
    feat: torch.Tensor,
    config: AppConfig,
    seed: int,
    n_take: Optional[int] = None,
    evaluated_mixtures: Optional[Set[MixtureKey]] = None,
    realize=None,
) -> List[Candidate]:
    pool_size = config.twostage.n_screen_init
    if realize is None:
        realize = realize_candidate
    if evaluated_mixtures is None:
        evaluated_mixtures = set()
    lhs = torch.tensor(
        qmc.LatinHypercube(d=len(fluids), seed=seed).random(pool_size), **TKWARGS
    )
    eye = torch.eye(len(fluids), **TKWARGS)
    x_rng = np.random.default_rng(derive_seed(9001))
    design: List[Candidate] = []
    for k in range(lhs.shape[0]):
        if n_take is not None and len(design) >= n_take:
            break
        j1, j2, x1 = snap_selection(
            mode, lhs[k], eye, evaluated_mixtures,
            config.mixture.composition_threshold, config.mixture.min_mole_frac,
        )
        x1 = init_composition(j2, x1, x_rng, config)
        key = mixture_key_canonical(j1, j2, x1)
        if key in evaluated_mixtures:
            if mode == "pure":
                break
            continue
        evaluated_mixtures.add(key)
        cand = realize(mode, j1, j2, x1, fluids, feat, config)
        if cand is None:
            continue
        design.append(cand)
    return design


def format_run_header(
    config: AppConfig,
    *,
    stage: str,
    mode: str,
    seed: int,
    n_init: int,
    scbo_budget: int,
) -> str:
    if config.bo.architecture == "joint":
        arch_line = (
            "# architecture: joint -- one BO over (chemicals, process variables). eta is the "
            "objective AT the sampled operating point, NOT a per-chemical optimum, so it is not "
            "comparable with a nested run."
        )
    elif config.bo.grid_polish:
        arch_line = (
            "# architecture: nested_polish -- outer BO over chemistry, inner SCBO + numerical "
            "grid polish over process variables. eta is that chemical's polished objective, so it "
            "is not comparable with a joint run."
        )
    else:
        arch_line = (
            "# architecture: nested -- outer BO over chemistry, raw inner SCBO (grid_polish=False) "
            "over process variables. eta is that chemical's SCBO-optimised objective, so it is not "
            "comparable with a joint run."
        )
    lines = [
        "# ORC-BO run parameters (these must match across seeds before pooling results)",
        arch_line,
        f"# run: stage={stage} mode={mode} backend={config.thermo.backend} "
        f"seed={seed} n_init={n_init} scbo_budget={scbo_budget}",
        f"# dataset: {config.paths.data_csv}",
    ]
    sections = ["orc", "bo", "mixture", "twostage", "thermo"]
    if getattr(config, "system", "orc") != "orc":
        lines.append(f"# system: {config.system}")
        sections.append(config.system)
    for section in sections:
        params = asdict(getattr(config, section))
        kv = " ".join(f"{k}={v}" for k, v in params.items())
        lines.append(f"# [{section}] {kv}")
    lines.append("# ---- evaluated fluids ----")
    return "\n".join(lines) + "\n"


class RunWriter:

    def __init__(self, outdir: Path, header: Optional[str] = None,
                 cost_offset: float = 0.0, process_cost: float = 1.0,
                 log_screens: bool = True, lab_cost: float = 0.0,
                 prop_cols: tuple = ("Tc_K", "Pc_Pa"),
                 op_cols: tuple = ("p_evap_bar", "p_cond_bar")) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        self.outdir = outdir
        self._prop_cols = tuple(prop_cols)
        self._op_cols = tuple(op_cols)
        self._cost = float(cost_offset)
        self._process_cost = float(process_cost)
        self._lab_cost = float(lab_cost)
        self._log_screens = log_screens
        self._screen_mark = thermo.screen_count()
        self._results = open(outdir / "scbo_results.csv", "w", newline="", encoding="utf-8")
        self._sequence = open(outdir / "sequence.csv", "w", newline="", encoding="utf-8")
        self._summary = open(outdir / "summary.txt", "w", encoding="utf-8")
        fields = ["phase", "order", "mixture", "mode", "comp1", "comp2", "x1",
                  *self._prop_cols, "eta", *self._op_cols, "cost", "screens"]
        self._results_writer = csv.DictWriter(self._results, fieldnames=fields)
        self._sequence_writer = csv.writer(self._sequence)
        self._results_writer.writeheader()
        self._sequence_writer.writerow(["order", "mixture"])
        if header:
            self._summary.write(header)
        self._flush()

    @property
    def cost(self) -> float:
        return self._cost

    def add_cost(self, delta: float) -> None:
        self._cost += float(delta)

    def pending_screens(self) -> int:
        if not self._log_screens:
            return 0
        now = thermo.screen_count()
        return int(now - self._screen_mark if now >= self._screen_mark else now)

    def pending_screen_cost(self) -> float:
        return self._lab_cost * self.pending_screens()

    def flush_screens(self) -> int:
        n = self._take_screens()
        self._cost += self._lab_cost * n
        return n

    def _take_screens(self) -> int:
        now = thermo.screen_count()
        delta = now - self._screen_mark if now >= self._screen_mark else now
        self._screen_mark = now
        return int(delta) if self._log_screens else 0

    def write_note(self, text: str) -> None:
        self._summary.write(f"# {text}\n")
        self._summary.flush()

    def record(
        self, phase: str, order: int, mode: str, cand: Candidate,
        eta: float, *op_values: float,
    ) -> None:
        screens = self._take_screens()
        self._cost += self._lab_cost * screens
        self._cost += self._process_cost
        row = {
            "phase": phase, "order": order, "mixture": cand.name, "mode": mode,
            "comp1": cand.fluid1, "comp2": cand.fluid2 or "", "x1": cand.x1,
            self._prop_cols[0]: cand.tc, self._prop_cols[1]: cand.pc, "eta": eta,
            "cost": round(self._cost, 4), "screens": screens,
        }
        row.update(dict(zip(self._op_cols, op_values)))
        self._results_writer.writerow(row)
        self._sequence_writer.writerow([order, cand.name])
        self._summary.write(cand.name + "\n")
        self._flush()

    def _flush(self) -> None:
        for handle in (self._results, self._sequence, self._summary):
            handle.flush()

    def close(self) -> None:
        for handle in (self._results, self._sequence, self._summary):
            handle.close()

    def __enter__(self) -> "RunWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
