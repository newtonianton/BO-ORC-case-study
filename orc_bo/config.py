from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Literal, Optional

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None

ThermoBackend = Literal["REFPROP", "HEOS"]
Architecture = Literal["nested", "joint"]
Tier = Literal["joint", "nested", "nested_polish"]

_PACKAGE_ROOT = Path(__file__).resolve().parent

RECUPERATOR_DEPRECATION = (
    "ORCConfig.use_recuperator is deprecated and will be removed. Run the plain subcritical "
    "cycle (use_recuperator=False). The recuperator path is retained only for "
    "scripts/validate_chys.py, whose reference (Chys et al. 2012, Table 4) is a recuperated "
    "cycle; efficiencies from recuperated runs are not comparable with non-recuperated ones."
)


@dataclass(frozen=True)
class ORCConfig:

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
    pinch_evap_k: float = 20.0
    pinch_cond_k: float = 10.0
    use_recuperator: bool = False
    dt_recup_k: float = 15.0
    eta_max: float = 0.35
    infeasible_penalty: float = -0.05
    infeasible_pinch: float = 500.0


@dataclass(frozen=True)
class MixtureConfig:

    min_mole_frac: float = 0.05
    composition_threshold: float = 0.01
    init_uniform_composition: bool = True

    @property
    def max_mole_frac(self) -> float:
        return 1.0 - self.min_mole_frac


@dataclass(frozen=True)
class BOConfig:

    architecture: Architecture = "nested"
    chem_representation: str = "onehot"
    scbo_dim: int = 2
    batch_size: int = 4
    scbo_n_init: int = 10
    n_candidates: int = 5000
    tr_length_init: float = 0.8
    tr_length_min: float = 0.5 ** 6
    tr_length_max: float = 1.6
    success_tolerance: int = 3
    mc_samples: int = 512
    num_restarts: int = 10
    raw_samples: int = 512
    scbo_max_retries: int = 4
    gp_noise: float = 1e-5
    gp_max_noise: float = 1.0
    cost_budget: Optional[float] = 20.0
    process_cost: float = 10.0
    lab_cost: float = 1.0
    log_pressure_scale: bool = True
    physical_bounds: bool = True
    bounds_temp_buffer_k: float = 10.0
    grid_polish: bool = True
    grid_polish_coarse: int = 16
    grid_polish_fine: int = 9


@dataclass(frozen=True)
class TwoStageConfig:

    n_property_targets: int = 20
    n_screen_init: int = 150
    required_valid_init: int = 10
    target_budget: int = 3
    radius_norm: float = 0.15
    radius_mode: str = "adaptive"
    radius_coverage: float = 0.2
    gpc_feasibility_threshold: float = 0.5
    gpc_candidates: int = 20_000
    gpc_max_rounds: int = 4
    gpc_steps: int = 200
    gpc_lr: float = 0.1
    system_budget: int = 3
    validity_prior_mean: float = 0.0
    step8_proposal: str = "inverse"
    init_selection: str = "maximin"
    failure_allowance: int = 0
    use_tc_band: bool = False
    tc_min_k: Optional[float] = None
    tc_max_k: Optional[float] = None


@dataclass(frozen=True)
class ThermoConfig:

    backend: ThermoBackend = "REFPROP"


@dataclass(frozen=True)
class Paths:

    package_root: Path = _PACKAGE_ROOT
    data_csv: Path = _PACKAGE_ROOT / "data" / "Joback_Refrigerants.csv"


@dataclass(frozen=True)
class MembraneConfig:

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
    barrer_si: float = 1e-10
    area_cost: float = 0.1
    pressure_cost: float = 10.0
    pressure_area_limit: float = 100.0
    area_lo: float = 10.0
    area_hi: float = 1000.0
    thickness_lo: float = 0.1
    thickness_hi: float = 10.0
    dp_lo: float = 1.0
    dp_hi: float = 20.0
    w_rec: float = 1.0e3
    min_flux: float = 4.0e-5
    infeasible_penalty: float = -300.0


@dataclass(frozen=True)
class AppConfig:

    orc: ORCConfig = field(default_factory=ORCConfig)
    bo: BOConfig = field(default_factory=BOConfig)
    mixture: MixtureConfig = field(default_factory=MixtureConfig)
    twostage: TwoStageConfig = field(default_factory=TwoStageConfig)
    thermo: ThermoConfig = field(default_factory=ThermoConfig)
    paths: Paths = field(default_factory=Paths)
    membrane: MembraneConfig = field(default_factory=MembraneConfig)
    system: str = "orc"


def _apply_table(obj: Any, table: Optional[Dict[str, Any]]) -> Any:
    if not table:
        return obj
    known = {k: v for k, v in table.items() if k in obj.__dataclass_fields__}
    return replace(obj, **known)


def apply_tier(config: AppConfig, tier: str) -> AppConfig:
    if tier == "joint":
        return replace(config, bo=replace(config.bo, architecture="joint", grid_polish=False))
    if tier == "nested":
        return replace(config, bo=replace(config.bo, architecture="nested", grid_polish=False))
    if tier == "nested_polish":
        return replace(config, bo=replace(config.bo, architecture="nested", grid_polish=True))
    raise ValueError(
        f"Unknown tier {tier!r}; expected 'joint', 'nested', or 'nested_polish'"
    )


def load_config(path: Optional[Path] = None) -> AppConfig:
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

    tier = os.environ.get("ORC_BO_TIER")
    if tier:
        config = apply_tier(config, tier)

    architecture = os.environ.get("ORC_BO_ARCHITECTURE")
    if architecture:
        if architecture not in ("nested", "joint"):
            raise ValueError(
                f"Unknown ORC_BO_ARCHITECTURE={architecture!r}; expected 'nested' or 'joint'"
            )
        config = replace(config, bo=replace(config.bo, architecture=architecture))

    backend = os.environ.get("ORC_BO_BACKEND")
    if backend:
        config = replace(config, thermo=replace(config.thermo, backend=backend))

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
        config = replace(
            config,
            twostage=replace(config.twostage, radius_norm=float(radius), radius_mode="fixed"),
        )

    radius_mode = os.environ.get("ORC_BO_RADIUS_MODE")
    if radius_mode:
        config = replace(config, twostage=replace(config.twostage, radius_mode=radius_mode))

    radius_coverage = os.environ.get("ORC_BO_RADIUS_COVERAGE")
    if radius_coverage:
        config = replace(
            config, twostage=replace(config.twostage, radius_coverage=float(radius_coverage))
        )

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
        enabled = bool(int(recuperator))
        if enabled:
            warnings.warn(RECUPERATOR_DEPRECATION, DeprecationWarning, stacklevel=2)
        config = replace(config, orc=replace(config.orc, use_recuperator=enabled))

    return config
