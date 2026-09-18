"""Shared helpers for the optimization pipelines.

Provides fluid loading, candidate realization (turning a snapped one-hot/edge selection
into a concrete working fluid with its properties), and incremental result recording.
These were previously duplicated between the init and loop phases of every pipeline.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Set

import numpy as np
import torch
from scipy.stats import qmc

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

# Standardized evaluation-phase labels, shared by both pipelines so the ``phase`` column of
# ``scbo_results.csv`` and the ``[PHASE order]`` log lines mean the same thing everywhere:
#   INIT   - initial batch of ORC-evaluated candidates, before any surrogate-guided search
#            (one-stage: Latin-hypercube init; two-stage: Step 7 SCBO of the reached targets).
#   OPT    - surrogate-guided optimization/exploitation loop
#            (one-stage: qLogEI loop; two-stage: Step 8 cEI loop).
#   TARGET - two-stage property-space targeting progress (Steps 1-6); writes no result rows,
#            appears in logs only.
PHASE_INIT = "INIT"
PHASE_OPT = "OPT"
PHASE_TARGET = "TARGET"


@dataclass(frozen=True)
class Fluid:
    """A dataset fluid carrying both of its backend-specific names.

    ``name`` is the human-readable / CoolProp-HEOS name (column ``fluid`` of the CSV);
    HEOS accepts all of these. ``refprop`` is the REFPROP name (column ``REFPROP_STANDARD``);
    REFPROP mixture strings must use this. The two backends do not share a name space
    (e.g. Dichloroethane is ``R150`` in REFPROP; ``n-Butane`` is ``BUTANE``), so every
    thermo call uses the name matching the backend it targets.
    """

    name: str
    refprop: str


def _backend_name(fluid: Fluid, backend: ThermoBackend) -> str:
    """The fluid name to feed a working-fluid string for the given backend."""
    return fluid.refprop if backend == "REFPROP" else fluid.name

RESULT_FIELDS = [
    "phase", "order", "mixture", "mode", "comp1", "comp2", "x1",
    "Tc_K", "Pc_Pa", "eta", "p_evap_bar", "p_cond_bar", "cost", "screens",
]


@dataclass
class Candidate:
    """A realized working-fluid candidate ready for SCBO."""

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
    x_feat: torch.Tensor   # GP feature vector (one-hot row, or descriptor blend)


def load_fluids(csv_path: Path) -> List[Fluid]:
    """Load the ordered, de-duplicated fluids from the dataset CSV.

    Reads both the display/HEOS name (column ``fluid``) and the REFPROP name (column
    ``REFPROP_STANDARD``). If the REFPROP column is absent or blank for a row, the display
    name is reused as a best-effort fallback (CoolProp resolves most display names to
    REFPROP fluids on its own).
    """
    fluids: List[Fluid] = []
    seen = set()
    with open(csv_path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # header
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
    """Turn a snapped selection into a concrete :class:`Candidate`, or ``None`` if it cannot
    be realized (critical properties unavailable). This is about realizability, not the
    reachability/validity notions used in the two-stage pipeline.

    Pure-fluid critical properties and triple pressures are evaluated with the HEOS
    backend (equation-of-state pure properties that are available on any machine, and which
    use the display name); mixture critical properties go through
    :func:`orc_bo.thermo.critical_properties`, which is REFPROP-only and raises when the
    pair cannot be evaluated (caught here; the candidate is skipped). The working-fluid
    string handed to the simulator uses the backend-appropriate name (REFPROP names for the
    REFPROP backend, display names for HEOS).
    """
    f1 = fluids[j1]
    f2 = fluids[j2] if j2 is not None else None
    backend = config.thermo.backend

    try:
        if mode == "pure" or f2 is None:
            # Register the screen explicitly: the pure path goes through
            # pure_critical_properties (HEOS) rather than critical_properties, so without this
            # pure-mode screening would be silently uncounted and unbilled in BOTH pipelines.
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
    """Mole fraction for one INITIAL-DESIGN mixture.

    Returns ``x1`` unchanged unless ``mixture.init_uniform_composition`` is set, in which case
    the LHS point still chooses the two components but the composition is redrawn uniformly on
    ``[min_mole_frac, 1 - min_mole_frac]``. The snapped default is structurally pinned near
    equimolar (``x1 = (1 + c_2nd - c_max)/2`` over the top two order statistics of the draw),
    so the initial design cannot otherwise sample the composition axis at all.

    Pure selections (``j2 is None``) are returned untouched.
    """
    if j2 is None or not config.mixture.init_uniform_composition:
        return x1
    lo = config.mixture.min_mole_frac
    return snap_composition_to_threshold(
        float(rng.uniform(lo, 1.0 - lo)), config.mixture.composition_threshold,
        lo, config.mixture.max_mole_frac,
    )


def resource_pot(config: AppConfig) -> float:
    """Total resource for one run, in lab-scale units.

    ``cost_budget`` is a count of process-scale evaluations, each costing ``process_cost``, so
    the pot is their product. Both pipelines get the same pot; they differ in how much of it
    they spend on property screens rather than simulations.
    """
    return (config.bo.cost_budget or 0.0) * config.bo.process_cost


def affords_simulation(writer: "RunWriter", config: AppConfig) -> bool:
    """Whether another process evaluation still fits in what is left of the resource.

    Counts screens already performed but not yet billed, so a run can never simulate on
    resource its own screening has consumed. Both pipelines use this -- one-stage screens one
    chemical per proposal, two-stage several, but the stopping rule is identical.
    """
    if config.bo.cost_budget is None:
        return True
    spent = writer.cost + writer.pending_screen_cost()
    return spent + config.bo.process_cost <= resource_pot(config) + 1e-9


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
    """The initial pool of chemicals, drawn ONCE and shared by both pipelines.

    Both arms read the same Latin-hypercube pool of ``twostage.n_screen_init`` points in
    chemical space, so their initial chemicals **nest**: two-stage screens the whole pool,
    one-stage takes the first ``n_take`` that realize. One-stage's chemicals are therefore a
    strict subset of two-stage's, which is the property the comparison rests on -- the arms
    differ in how much information they buy, not in which corner of chemical space they
    happened to land in.

    The single pool is load-bearing, not tidiness: ``LatinHypercube(d, seed).random(n)``
    stratifies over ``n``, so a 20-point request is NOT the first 20 rows of a 150-point
    request. Two independent draws put the arms on disjoint samples, which is exactly what
    made `bench/hpc_campaign`'s cross-arm comparison void.

    ``n_take=None`` returns every pool point that realizes (two-stage). A failed realization
    yields no simulatable candidate -- but note it is NOT free: ``thermo.critical_properties``
    records the attempt, because asking for properties that do not come back still costs.

    ``evaluated_mixtures`` is updated in place with the canonical key of every selection, so
    the caller's novelty guard sees them.
    """
    pool_size = config.twostage.n_screen_init
    if realize is None:
        realize = realize_candidate   # the system's realization map; ORC by default
    if evaluated_mixtures is None:
        evaluated_mixtures = set()
    lhs = torch.tensor(
        qmc.LatinHypercube(d=len(fluids), seed=seed).random(pool_size), **TKWARGS
    )
    # The initial design is deliberately REPRESENTATION-INDEPENDENT: the LHS is drawn and
    # snapped in the fluid-index (one-hot) space, so the one-hot and descriptor arms start from
    # exactly the same fluids. That isolates what the ablation is about -- how the GP
    # *generalises* from its data, not how it *initialises*. Only the feature vector each
    # candidate carries (built from ``feat`` below) differs between representations.
    eye = torch.eye(len(fluids), **TKWARGS)
    # Composition RNG derived from the run seed, so the draw is reproducible and independent
    # of the LHS stream.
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
        evaluated_mixtures.add(mixture_key_canonical(j1, j2, x1))
        cand = realize(mode, j1, j2, x1, fluids, feat, config)
        if cand is None:
            continue  # unrealizable: no simulatable candidate (the screen attempt still counts)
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
    """Build a ``#``-commented parameter block for the top of ``summary.txt``.

    Records the run arguments and the full resolved configuration so multiple seed runs can
    be checked for parameter consistency before their results are pooled (the config
    directory name does not encode most hyperparameters). Every line is comment-prefixed so
    the fluid list written below it stays trivially parseable.
    """
    lines = [
        "# ORC-BO run parameters (these must match across seeds before pooling results)",
        f"# run: stage={stage} mode={mode} backend={config.thermo.backend} "
        f"seed={seed} n_init={n_init} scbo_budget={scbo_budget}",
        f"# dataset: {config.paths.data_csv}",
    ]
    sections = ["orc", "bo", "mixture", "twostage", "thermo"]
    if getattr(config, "system", "orc") != "orc":
        # Non-default case study: record the switch and its section. Kept OUT of the ORC
        # header so historical headers stay byte-identical.
        lines.insert(3, f"# system: {config.system}")
        sections.append(config.system)
    for section in sections:
        params = asdict(getattr(config, section))
        kv = " ".join(f"{k}={v}" for k, v in params.items())
        lines.append(f"# [{section}] {kv}")
    lines.append("# ---- evaluated fluids ----")
    return "\n".join(lines) + "\n"


class RunWriter:
    """Incrementally write per-evaluation results, sequence, and summary files.

    Files are flushed after every row so partial results survive interruption and remain
    safe under parallel multi-seed runs. An optional ``header`` (see
    :func:`format_run_header`) is written to the top of ``summary.txt`` as ``#`` comments.
    """

    def __init__(self, outdir: Path, header: Optional[str] = None,
                 cost_offset: float = 0.0, process_cost: float = 1.0,
                 log_screens: bool = True, lab_cost: float = 0.0,
                 prop_cols: tuple = ("Tc_K", "Pc_Pa"),
                 op_cols: tuple = ("p_evap_bar", "p_cond_bar")) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        self.outdir = outdir
        # System-specific column names: ``prop_cols`` label the two targeted properties
        # (Candidate.tc / Candidate.pc), ``op_cols`` the inner optimizer's operating point.
        # The ORC defaults reproduce RESULT_FIELDS byte-for-byte.
        self._prop_cols = tuple(prop_cols)
        self._op_cols = tuple(op_cols)
        # Cumulative cost in LAB-SCALE UNITS. ``cost_offset`` is the standalone screening cost
        # already incurred before any SCBO row (two-stage's ``lab_cost * L``); each recorded
        # SCBO evaluation then adds ``process_cost`` (default 10 lab-units). The ``cost``
        # column drives the best-eta-vs-cost figure.
        self._cost = float(cost_offset)
        self._process_cost = float(process_cost)
        # Price of one property screen. Every chemical whose properties are newly determined
        # after this writer is built is billed here, exactly once, whether it entered through
        # targeting or straight through a process evaluation -- that single path is what keeps
        # the running resource check honest. Screens performed BEFORE the writer exists
        # (two-stage's Stage 1) are already in ``cost_offset``; the ``_screen_mark`` baseline
        # below is what stops them being billed twice.
        self._lab_cost = float(lab_cost)
        # Baseline for the per-row ``screens`` column: property screens are attributed to the
        # evaluation they produced, as a delta since the previous row. The writer is built
        # AFTER two-stage's Stage 1, so those front-loaded screens stay out of the column --
        # they are already in ``cost_offset`` and in the ``n_lab_screens`` note, and counting
        # them here as well would double-charge any re-costing.
        #
        # ``log_screens=False`` for one-stage, which performs NO property screening: it never
        # inspects a chemical's properties to decide what to try next (its GP is over the
        # one-hot candidate alone). The critical point it does look up is consumed by the
        # process evaluation itself -- it sets the SCBO pressure box -- so it belongs to
        # T(M(c),u), not to a screening phase. Recording it here would invite exactly the
        # misreading that one-stage screens.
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
        """Cumulative cost so far (SCBO-equivalent units)."""
        return self._cost

    def add_cost(self, delta: float) -> None:
        """Charge additional non-SCBO cost (e.g. inverse-design screening in Step 8)."""
        self._cost += float(delta)

    def pending_screens(self) -> int:
        """Screens performed but not yet billed (i.e. since the last row or flush).

        Lets a caller ask "if I bill what I have already spent, can I still afford a
        simulation?" before committing to one, which is how the run avoids overspending its
        resource on a proposal it cannot finish.
        """
        if not self._log_screens:
            return 0
        now = thermo.screen_count()
        return int(now - self._screen_mark if now >= self._screen_mark else now)

    def pending_screen_cost(self) -> float:
        """Lab-unit cost of the screens performed but not yet billed."""
        return self._lab_cost * self.pending_screens()

    def flush_screens(self) -> int:
        """Bill any outstanding screens and return how many there were.

        Called at the end of a run so screens performed after the final recorded row -- a
        proposal that was screened but never simulated because the resource ran out -- are
        still paid for rather than silently absorbed.
        """
        n = self._take_screens()
        self._cost += self._lab_cost * n
        return n

    def _take_screens(self) -> int:
        """Property screens since the previous row, then re-mark.

        A screen is one call of the measurement map on one chemical
        (:func:`orc_bo.thermo.critical_properties`). Logging is deliberately independent of
        charging: this column records what the run *did*, whether or not the pipeline's cost
        model bills for it, so a trajectory can be re-priced at any screen cost afterwards.
        A mid-run ``reset_screen_count()`` would make the raw delta negative; treat the
        post-reset counter as the delta rather than emitting a nonsensical value.
        """
        now = thermo.screen_count()
        delta = now - self._screen_mark if now >= self._screen_mark else now
        self._screen_mark = now
        return int(delta) if self._log_screens else 0

    def write_note(self, text: str) -> None:
        """Append a ``#``-prefixed diagnostic line to ``summary.txt`` (e.g. guard reports)."""
        self._summary.write(f"# {text}\n")
        self._summary.flush()

    def record(
        self, phase: str, order: int, mode: str, cand: Candidate,
        eta: float, *op_values: float,
    ) -> None:
        """Append one evaluation result and flush to disk.

        ``op_values`` is the inner optimizer's operating point, one value per ``op_cols``
        (the ORC call sites pass ``p_evap_bar, p_cond_bar`` positionally, unchanged).
        """
        # Bill the screens that led to this evaluation BEFORE the evaluation itself, so the
        # cost column reads as the true running spend at the moment the row was produced.
        screens = self._take_screens()
        self._cost += self._lab_cost * screens
        self._cost += self._process_cost  # one SCBO (process-scale) evaluation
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
        """Close all output files."""
        for handle in (self._results, self._sequence, self._summary):
            handle.close()

    def __enter__(self) -> "RunWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
