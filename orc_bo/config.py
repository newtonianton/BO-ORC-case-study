"""Centralized configuration for the orc_bo package.

All tunable constants that were previously hard-coded and duplicated across pipeline
scripts (ORC operating conditions, BO/SCBO hyperparameters, mixture composition bounds,
thermodynamic backend) live here as frozen dataclasses. A single :class:`AppConfig`
bundles them and can be loaded from a TOML file and/or environment variables.

Environment overrides (applied on top of file/defaults):
    ORC_BO_BACKEND       -> thermo.backend ("REFPROP" or "HEOS")
    ORC_BO_DATA_CSV      -> paths.data_csv
    ORC_BO_N_TARGETS     -> twostage.n_property_targets (pre-SCBO coverage; for sweeps)
    ORC_BO_STEP8_PROPOSAL-> twostage.step8_proposal ("inverse" = the paper's method, the
                            default; "screen" = the DEPRECATED forward-screening ablation)
    ORC_BO_VALIDITY_PRIOR-> twostage.validity_prior_mean (negative = pessimistic GPC2)
    ORC_BO_RADIUS_NORM   -> twostage.radius_norm (target-reached tolerance in normalized
                            property space; smaller => fewer pre-reached targets => the
                            targeting loop actually performs property screens)
    ORC_BO_N_SCREEN_INIT -> twostage.n_screen_init (chemicals two-stage screens at init)
    ORC_BO_N_SIM_INIT    -> twostage.required_valid_init (how many of those it simulates)
    ORC_BO_INIT_SELECTION-> twostage.init_selection ("maximin" default, or "nested" = simulate
                            the first N pool chemicals -- the same set one-stage does -- for
                            the equal-start ablation)
    ORC_BO_CHEM_REPR     -> bo.chem_representation ("onehot" default, or "descriptor" for the
                            physico-chemical feature ablation)
    ORC_BO_SYSTEM        -> system ("orc" default, or "membrane" for the Hammond A.12 case
                            study; point ORC_BO_DATA_CSV at data/polymer_library.csv with it)
    ORC_BO_INIT_UNIFORM_X-> mixture.init_uniform_composition ("0"/"1"; LHS still picks the two
                            components, but the initial mole fraction is drawn uniformly
                            instead of collapsing to ~0.49)
    ORC_BO_LAB_COST      -> bo.lab_cost (lab-to-process cost ratio; for the sensitivity sweep)
    ORC_BO_MIN_MOLE_FRAC -> mixture.min_mole_frac (composition clamp; for the clamp ablation)
    ORC_BO_LOG_PRESSURE  -> bo.log_pressure_scale ("0"/"1"; SCBO search parametrization)
    ORC_BO_PHYSICAL_BOUNDS-> bo.physical_bounds ("0"/"1"; pinch-derived vs generic SCBO bounds)
    ORC_BO_GRID_POLISH   -> bo.grid_polish ("0"/"1"; deterministic grid backstop of the SCBO search)
    ORC_BO_PROCESS_COST  -> bo.process_cost (SCBO cost in lab-units; the cost-asymmetry sweep)
    ORC_BO_COST_BUDGET   -> bo.cost_budget (process-eval budget; large values for convergence tests)
    ORC_BO_RECUPERATOR   -> orc.use_recuperator ("0"/"1"; internal heat exchanger on/off)
    ORC_BO_REFPROP_PATH  -> REFPROP install directory (see orc_bo.thermo; default is the
                            standard Windows location C:\\Program Files (x86)\\REFPROP)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Literal, Optional

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - older interpreters
    tomllib = None  # type: ignore[assignment]

ThermoBackend = Literal["REFPROP", "HEOS"]

_PACKAGE_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ORCConfig:
    """Organic Rankine Cycle operating conditions and component efficiencies.

    Temperatures are in degrees Celsius; pressures in Pascal; mass flow in kg/s.
    """

    t_in_source_c: float = 150.0
    t_out_source_c: float = 135.0
    t_in_sink_c: float = 25.0
    t_out_sink_c: float = 35.0
    mfr_source: float = 15.0
    pump_eff: float = 0.8
    turbine_eff: float = 0.65
    generator_eff: float = 0.97
    source_pressure_pa: float = 5e5
    sink_pressure_pa: float = 4e5
    # Minimum heat-exchanger approach temperatures (pinch), matching Chys et al. (2012,
    # Energy 44:623-632) Table 2 for the low-temperature heat source this study replicates.
    # A pinch of 0 (no minimum approach) is a thermodynamic idealization relative to the
    # source study; these defaults instead require the working fluid to stay at least this
    # many degrees from the source/sink profile at every point in each exchanger.
    pinch_evap_k: float = 20.0
    pinch_cond_k: float = 10.0
    # Internal heat exchanger (recuperator). When on, turbine-exhaust heat preheats the
    # pump outlet before the evaporator, reducing the evaporator duty and raising cycle
    # efficiency -- this is what closes the ~1.6 pp gap to Chys et al. (2012) Table 4, whose
    # results use a recuperator with dt_recup_k = 15 C (their low-temperature source). OFF by
    # default: the paper's headline mixture-vs-pure comparison (Section 5.2-5.3, Table 6) is
    # reported *without* a recuperator, and OFF preserves every result generated so far.
    # ``dt_recup_k`` is the cold-end minimum approach temperature (their Delta_T_recup, the
    # gap between the fluid entering the condenser and the fluid leaving the pump).
    use_recuperator: bool = False
    dt_recup_k: float = 15.0
    # Feasibility guards used by the simulation.
    eta_max: float = 0.35
    infeasible_penalty: float = -0.05
    infeasible_pinch: float = 500.0


@dataclass(frozen=True)
class MixtureConfig:
    """Binary-mixture composition constraints and discretization."""

    min_mole_frac: float = 0.05
    composition_threshold: float = 0.01
    # Initial-design composition sampling. LHS chooses the two COMPONENTS; this flag decides
    # the mole fraction. Taking it from the LHS point's edge projection (the legacy behaviour,
    # set False) collapses the initial design onto near-equimolar blends: the fraction is
    # driven by the gap between the top two order statistics of an n_c-dimensional draw, which
    # is ~1/(n_c+1), so x1 lands at ~0.49 every time (measured: mean 0.4921, sd 0.0089, full
    # range 0.450-0.500 over 400 draws). Since eta varies by a median 2.16 pp across the
    # compositions of a single fluid pair, that silently removed a whole design axis.
    # True (default) redraws x1 ~ U[min_mole_frac, 1 - min_mole_frac] instead. Initial design
    # only -- the BO/targeting loops get their compositions from the acquisition optimizer.
    init_uniform_composition: bool = True

    @property
    def max_mole_frac(self) -> float:
        """Maximum mole fraction of a component (1 - minimum)."""
        return 1.0 - self.min_mole_frac


@dataclass(frozen=True)
class BOConfig:
    """Bayesian optimization and SCBO (TuRBO) hyperparameters."""

    # Chemical representation the surrogate GP sees. "onehot" (default) makes every fluid an
    # orthogonal corner -- all pairs sqrt(2) apart, so the GP cannot generalise across
    # chemicals. "descriptor" uses a normalised physico-chemical feature vector per fluid
    # (data/fluid_descriptors.csv), so similar molecules sit close and the GP can transfer
    # information. Ablation toggle; "onehot" keeps every historical result byte-identical.
    chem_representation: str = "onehot"
    # SCBO inner loop over operating conditions (p_evap, p_cond).
    scbo_dim: int = 2
    batch_size: int = 4
    scbo_n_init: int = 10
    n_candidates: int = 5000
    tr_length_init: float = 0.8
    tr_length_min: float = 0.5 ** 6
    tr_length_max: float = 1.6
    success_tolerance: int = 3
    # Acquisition optimization (outer fluid-space loop).
    mc_samples: int = 512
    num_restarts: int = 10
    raw_samples: int = 512
    # Whole-SCBO retry attempts when no feasible operating point is found.
    scbo_max_retries: int = 4
    # GP fitting noise schedule.
    gp_noise: float = 1e-5
    gp_max_noise: float = 1.0
    # Cost-weighted budget, in LAB-SCALE UNITS. A standalone lab-scale property screen (a
    # two-stage Stage-1 targeting evaluation) is the unit cost ``lab_cost = 1``; one process-
    # scale SCBO evaluation (a full cycle optimisation) costs ``process_cost`` of those units
    # (default 10x). This lab-as-unit parametrization makes the cost-vs-eta figures legible:
    # cheap screens advance the x-axis by 1, expensive SCBO evaluations by ``process_cost``.
    #
    # ``cost_budget`` is expressed as a number of PROCESS-scale evaluations (so the total
    # resource is ``cost_budget * process_cost`` lab-units). One-stage spends it entirely on
    # SCBO: ``round(cost_budget)`` evaluations. Two-stage measures its screening count L
    # (cost ``lab_cost * L``) and runs ``round(cost_budget - lab_cost * L / process_cost)``
    # SCBO evaluations, so both spend the same total lab-unit resource. Sweep the cost
    # asymmetry by varying ``process_cost`` (10x, 20x, ...); None reverts to legacy
    # count-based budgeting.
    cost_budget: Optional[float] = 20.0
    process_cost: float = 10.0
    lab_cost: float = 1.0
    # SCBO search-space parametrization. The generic triple-to-critical pressure range is
    # enormous (often 6-11 orders of magnitude) and badly scaled relative to where a
    # pinch-feasible operating point actually lives (empirically: p_cond sits at a median
    # of ~3% of that range). Two independent, ablatable fixes:
    #   log_pressure_scale - search in log-pressure instead of linear pressure, so samples
    #     are spread evenly across pressure decades rather than crowding the near-critical
    #     tail that is almost never useful. Physically motivated (Clausius-Clapeyron: ln(P)
    #     varies roughly linearly with 1/T).
    #   physical_bounds - derive p_evap/p_cond bounds from the fixed source/sink
    #     temperatures and pinch requirement via the fluid's own saturation curve
    #     (thermo.saturation_pressure_at_temperature), instead of the generic
    #     triple/critical range. Falls back to the generic range if the derivation fails
    #     for a given fluid (e.g. the target temperature is outside its valid range).
    # Both default on; set either False to A/B against the old behaviour.
    log_pressure_scale: bool = True
    physical_bounds: bool = True
    # Safety margin [K] added beyond the pinch-derived temperature window on each side,
    # so a fluid whose true optimum sits close to the pinch-exact edge is not excluded.
    bounds_temp_buffer_k: float = 10.0
    # Grid polish of the 2-D operating-point search. SCBO/TuRBO can converge to a sub-optimal
    # feasible pocket when the feasible region is a thin corner (both pinch constraints binding
    # at once); because the inner problem is only 2-D and each simulate is cheap, a coarse
    # global grid over the derived pressure box plus a fine local refine reliably backstops it.
    # The inner result is max(SCBO, grid), so the polish is strictly non-worsening. Default on;
    # set False to A/B against the SCBO-only search.
    grid_polish: bool = True
    grid_polish_coarse: int = 16   # coarse grid is grid_polish_coarse^2 points over the box
    grid_polish_fine: int = 9      # fine local refine is grid_polish_fine^2 points


@dataclass(frozen=True)
class TwoStageConfig:
    """Hyperparameters specific to the two-stage property-targeting pipeline."""

    n_property_targets: int = 20

    # Chemicals whose properties two-stage determines at INITIALIZATION, chosen by Latin
    # hypercube in chemical space. This is two-stage's opening purchase of information: it
    # screens broadly (cheap) and simulates a small, well-spread subset (expensive). One-stage
    # screens only the `n_init` chemicals it actually simulates, and the two draws come from
    # the SAME pool, so one-stage's chemicals are a strict subset of these.
    n_screen_init: int = 150

    # How many of `n_screen_init` are chosen for process-scale simulation at initialization
    # (selected by maximin spread in property space -- the point of screening first).
    required_valid_init: int = 10

    # Property screens spent realizing one Step-8 target. This is where the arms' running costs
    # diverge: two-stage pays `target_budget` screens plus one simulation per iteration,
    # one-stage pays one screen plus one simulation.
    target_budget: int = 3
    radius_norm: float = 0.15
    
    # Minimum probability for GPC1 to classify a property region as physically reachable.
    gpc_feasibility_threshold: float = 0.5
    
    gpc_candidates: int = 20_000
    gpc_max_rounds: int = 4
    gpc_steps: int = 200
    gpc_lr: float = 0.1
    
    # Budget for the Step-8 cEI exploitation loop.
    system_budget: int = 3
    
    # Latent prior mean for the Validity GPC (GPC2). 
    #  * 0.0: Neutral (far-field probability ~0.5).
    #  * <0.0: Pessimistic (e.g., -1.0 yields ~0.24). Teaches the cEI to avoid 
    #          unexplored regions (like high-Tc corners) until demonstrated operable. 
    # Note: GPC1 (Reachability) always uses a neutral prior to prevent initialization stalls.
    validity_prior_mean: float = 0.0
    
    # Defines how Step 8 translates the cEI into a physical candidate:
    #  * "inverse": THE METHOD (default). Inverse design: maximizes cEI directly in property
    #               space to find an ideal target p*, then uses Stage-1 targeting to find a
    #               matching chemical. Its extra property screens are charged to the budget.
    #  * "screen":  DEPRECATED -- ablation only. Forward screening: samples chemical
    #               candidates, calculates their true Tc/Pc, evaluates cEI at those
    #               coordinates, and takes the argmax. Retained so bench/overnight stays
    #               reproducible, but it is handicapped in two ways and is NOT a like-for-like
    #               ablation as implemented: (1) its candidate pool comes from
    #               torch.rand(n_screen, n_c) + snapping, which collapses to near-equimolar
    #               blends (99% within 0.05 of equimolar), so it can never propose an 80/20
    #               mixture even though eta varies by a median 2.16 pp across the compositions
    #               of one fluid pair; (2) each of its n_screen=64 candidates per proposal
    #               costs a property screen (~2900/run) that is neither counted in
    #               n_lab_screens nor charged, while inverse design pays for its ~3.
    step8_proposal: str = "inverse"

    # How Step 7 picks WHICH screened chemicals to simulate:
    #   "maximin" (historical default) - greedy maximin spread in normalized property space:
    #               coverage for the GPs, at the price of a lower-quality initial incumbent.
    #   "nested"  - the FIRST required_valid_init chemicals of the shared LHS pool, i.e. the
    #               EXACT set one-stage simulates at the same n_init. Both arms' INIT phases
    #               are then identical by construction, so any post-init divergence is
    #               attributable to the information machinery (screens + property-space
    #               search) alone -- the equal-start ablation.
    init_selection: str = "maximin"

    # Halts Step 8 after this many consecutive invalid proposals. Set to 0 to disable.
    # Must be disabled (0) when benchmarking against a one-stage baseline to ensure 
    # neither architecture artificially under-spends its simulation budget.
    failure_allowance: int = 0
    
    # Optional domain prior: use_tc_band (implied). OFF by default to ensure fair, 
    # knowledge-free comparisons with baselines. If ON, restricts targeting strictly 
    # to the mechanically operable Tc band, avoiding fluids that inherently cannot run.
    use_tc_band: bool = False
    tc_min_k: Optional[float] = None
    tc_max_k: Optional[float] = None


@dataclass(frozen=True)
class ThermoConfig:
    """Thermodynamic backend selection.

    Binary mixtures require the REFPROP backend; when REFPROP cannot evaluate a pair the
    error propagates and the pipelines skip that candidate (there is no mixing-rule
    fallback). Mixtures that screen fine but fail cycle simulation are penalized and
    become invalid-labels for the validity classifier.
    """

    backend: ThermoBackend = "REFPROP"


@dataclass(frozen=True)
class Paths:
    """Filesystem locations used by the package."""

    package_root: Path = _PACKAGE_ROOT
    data_csv: Path = _PACKAGE_ROOT / "data" / "Joback_Refrigerants.csv"


@dataclass(frozen=True)
class MembraneConfig:
    """The membrane case study (Hammond A.12, shaped variant; see systems/membrane.py).

    The property-map and module constants transcribe the paper's equations. ``w_rec`` and
    ``min_flux`` are the two DOCUMENTED deviations from the published problem (paper values
    1 and 1e-6): as published, the material choice is worth 0.03 % of the objective and no
    polymer is ever infeasible, so a material-search comparison would measure nothing.
    Chosen by (and pinned to) ``scripts/make_polymer_library.py``'s enumeration.
    """

    # black-box property map f_BB (paper A.12)
    perm_scale: float = 1000.0
    perm_ffv_ref: float = 0.15
    perm_ffv_tau: float = 0.05
    perm_d_coef: float = 0.1
    sel_scale: float = 50.0
    sel_ffv_tau: float = 0.1
    sel_d_center: float = 5.0
    sel_d_width: float = 4.0
    strength_scale: float = 100.0
    strength_ffv_ref: float = 0.4
    strength_d_ref: float = 10.0
    barrer_si: float = 1e-10          # Barrer -> SI flux conversion
    # white-box module model: costs, constraint limit, design box
    area_cost: float = 0.1
    pressure_cost: float = 10.0
    pressure_area_limit: float = 100.0
    area_lo: float = 10.0
    area_hi: float = 1000.0
    thickness_lo: float = 0.1
    thickness_hi: float = 10.0
    dp_lo: float = 1.0
    dp_hi: float = 20.0
    # shaped constants (paper: 1 and 1e-6) -- see class docstring
    w_rec: float = 1.0e3
    min_flux: float = 4.0e-5
    # Mild sentinel, ORC-style: feasible optima are provably > -201 (recovery > 0 and the
    # optimizer never buys more module than the pressure-cost ceiling), so -300 is safely
    # below every real outcome while staying on the objective's own scale for the GPs.
    infeasible_penalty: float = -300.0


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration bundle."""

    orc: ORCConfig = field(default_factory=ORCConfig)
    bo: BOConfig = field(default_factory=BOConfig)
    mixture: MixtureConfig = field(default_factory=MixtureConfig)
    twostage: TwoStageConfig = field(default_factory=TwoStageConfig)
    thermo: ThermoConfig = field(default_factory=ThermoConfig)
    paths: Paths = field(default_factory=Paths)
    membrane: MembraneConfig = field(default_factory=MembraneConfig)
    # Which case study to run: "orc" (default) or "membrane". Selected by ORC_BO_SYSTEM;
    # resolved to a System instance by orc_bo.systems.build_system.
    system: str = "orc"


def _apply_table(obj: Any, table: Optional[Dict[str, Any]]) -> Any:
    """Return a copy of a frozen dataclass with keys from ``table`` overridden."""
    if not table:
        return obj
    known = {k: v for k, v in table.items() if k in obj.__dataclass_fields__}
    return replace(obj, **known)


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Build an :class:`AppConfig` from defaults, an optional TOML file, and env vars.

    Parameters
    ----------
    path:
        Optional path to a TOML file with ``[orc]``, ``[bo]``, ``[mixture]``,
        ``[thermo]`` and/or ``[paths]`` tables. Missing keys keep their defaults.

    Returns
    -------
    AppConfig
        The resolved configuration.
    """
    config = AppConfig()

    if path is not None and tomllib is not None:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
        config = AppConfig(
            orc=_apply_table(config.orc, data.get("orc")),
            bo=_apply_table(config.bo, data.get("bo")),
            mixture=_apply_table(config.mixture, data.get("mixture")),
            twostage=_apply_table(config.twostage, data.get("twostage")),
            thermo=_apply_table(config.thermo, data.get("thermo")),
            paths=config.paths,
            membrane=_apply_table(config.membrane, data.get("membrane")),
            system=data.get("system", config.system),
        )

    # Environment overrides take highest precedence.
    backend = os.environ.get("ORC_BO_BACKEND")
    if backend:
        config = replace(config, thermo=replace(config.thermo, backend=backend))  # type: ignore[arg-type]

    data_csv = os.environ.get("ORC_BO_DATA_CSV")
    if data_csv:
        config = replace(config, paths=replace(config.paths, data_csv=Path(data_csv)))

    n_targets = os.environ.get("ORC_BO_N_TARGETS")
    if n_targets:
        config = replace(
            config, twostage=replace(config.twostage, n_property_targets=int(n_targets))
        )

    step8 = os.environ.get("ORC_BO_STEP8_PROPOSAL")
    if step8:
        config = replace(config, twostage=replace(config.twostage, step8_proposal=step8))

    vprior = os.environ.get("ORC_BO_VALIDITY_PRIOR")
    if vprior:
        config = replace(
            config, twostage=replace(config.twostage, validity_prior_mean=float(vprior))
        )

    radius = os.environ.get("ORC_BO_RADIUS_NORM")
    if radius:
        config = replace(config, twostage=replace(config.twostage, radius_norm=float(radius)))

    n_screen = os.environ.get("ORC_BO_N_SCREEN_INIT")
    if n_screen:
        config = replace(
            config, twostage=replace(config.twostage, n_screen_init=int(n_screen))
        )

    n_sim_init = os.environ.get("ORC_BO_N_SIM_INIT")
    if n_sim_init:
        config = replace(
            config, twostage=replace(config.twostage, required_valid_init=int(n_sim_init))
        )

    chem_repr = os.environ.get("ORC_BO_CHEM_REPR")
    if chem_repr:
        config = replace(config, bo=replace(config.bo, chem_representation=chem_repr))

    system = os.environ.get("ORC_BO_SYSTEM")
    if system:
        config = replace(config, system=system)

    init_selection = os.environ.get("ORC_BO_INIT_SELECTION")
    if init_selection:
        config = replace(
            config, twostage=replace(config.twostage, init_selection=init_selection)
        )

    unif_x = os.environ.get("ORC_BO_INIT_UNIFORM_X")
    if unif_x is not None:
        config = replace(
            config,
            mixture=replace(config.mixture, init_uniform_composition=unif_x not in ("0", "")),
        )

    lab_cost = os.environ.get("ORC_BO_LAB_COST")
    if lab_cost is not None and lab_cost != "":
        config = replace(config, bo=replace(config.bo, lab_cost=float(lab_cost)))

    min_frac = os.environ.get("ORC_BO_MIN_MOLE_FRAC")
    if min_frac is not None and min_frac != "":
        config = replace(config, mixture=replace(config.mixture, min_mole_frac=float(min_frac)))

    log_pressure = os.environ.get("ORC_BO_LOG_PRESSURE")
    if log_pressure is not None and log_pressure != "":
        config = replace(config, bo=replace(config.bo, log_pressure_scale=bool(int(log_pressure))))

    physical_bounds = os.environ.get("ORC_BO_PHYSICAL_BOUNDS")
    if physical_bounds is not None and physical_bounds != "":
        config = replace(config, bo=replace(config.bo, physical_bounds=bool(int(physical_bounds))))

    grid_polish = os.environ.get("ORC_BO_GRID_POLISH")
    if grid_polish is not None and grid_polish != "":
        config = replace(config, bo=replace(config.bo, grid_polish=bool(int(grid_polish))))

    cost_budget = os.environ.get("ORC_BO_COST_BUDGET")
    if cost_budget is not None and cost_budget != "":
        config = replace(config, bo=replace(config.bo, cost_budget=float(cost_budget)))

    process_cost = os.environ.get("ORC_BO_PROCESS_COST")
    if process_cost is not None and process_cost != "":
        config = replace(config, bo=replace(config.bo, process_cost=float(process_cost)))

    recuperator = os.environ.get("ORC_BO_RECUPERATOR")
    if recuperator is not None and recuperator != "":
        config = replace(config, orc=replace(config.orc, use_recuperator=bool(int(recuperator))))

    return config


# A module-level default for convenience; callers may also build their own.
DEFAULT_CONFIG = AppConfig()
