from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
import CoolProp.CoolProp as CP

from .config import ThermoBackend, ThermoConfig
from .geometry import make_refprop_mixture_string
from .logging_setup import get_logger

logger = get_logger(__name__)

_DEFAULT_REFPROP_PATH = r"C:\Program Files (x86)\REFPROP" if sys.platform == "win32" else ""


def _configure_refprop() -> None:
    path = os.environ.get("ORC_BO_REFPROP_PATH", _DEFAULT_REFPROP_PATH)
    if path and os.path.isdir(path):
        try:
            CP.set_config_string(CP.ALTERNATIVE_REFPROP_PATH, path)
        except (ValueError, RuntimeError):
            logger.debug("Could not set REFPROP path to %s", path)


_configure_refprop()

ThermoError = (ValueError, RuntimeError)

_SCREEN_COUNT: list = [0]
_SCREENED: set = set()
_SCREEN_FAILED: set = set()
_FAILED_PAIRS: set = set()


def reset_screen_count() -> None:
    _SCREEN_COUNT[0] = 0
    _SCREENED.clear()
    _SCREEN_FAILED.clear()
    _FAILED_PAIRS.clear()


def _screen_key(fluid1: str, fluid2: Optional[str], x1: float) -> tuple:
    if fluid2 is None:
        return (fluid1, None, None)
    if fluid2 < fluid1:
        return (fluid2, fluid1, round(1.0 - float(x1), 6))
    return (fluid1, fluid2, round(float(x1), 6))


def _mark_screened(fluid1: str, fluid2: Optional[str], x1: float) -> bool:
    key = _screen_key(fluid1, fluid2, x1)
    if key in _SCREENED:
        return False
    _SCREENED.add(key)
    _SCREEN_COUNT[0] += 1
    return True


def mark_screen(fluid1: str, fluid2: Optional[str] = None, x1: float = 1.0) -> None:
    _mark_screened(fluid1, fluid2, x1)


def screen_count() -> int:
    return _SCREEN_COUNT[0]


def failed_screen_count() -> int:
    return len(_SCREEN_FAILED)


def _remember_dead_pair(pair_key: Optional[tuple]) -> None:
    if pair_key is not None:
        _FAILED_PAIRS.add(pair_key)


@lru_cache(maxsize=1)
def refprop_available() -> bool:
    try:
        CP.PropsSI("Tcrit", "REFPROP::R134a")
        return True
    except ThermoError as exc:
        logger.warning("REFPROP backend unavailable: %s", exc)
        return False


def parse_fluid_string(wf: str) -> Tuple[str, Optional[List[float]]]:
    fluid_str = wf[len("REFPROP::"):] if wf.startswith("REFPROP::") else wf

    if "&" not in fluid_str:
        return fluid_str, None

    fluids: List[str] = []
    fractions: List[float] = []
    for component in fluid_str.split("&"):
        if "[" in component:
            name, _, frac = component.partition("[")
            fluids.append(name)
            fractions.append(float(frac.rstrip("]")))
        else:
            fluids.append(component)
            fractions.append(1.0)

    total = sum(fractions)
    fractions = [f / total for f in fractions]
    return "&".join(fluids), fractions


def make_abstract_state(wf: str, backend: ThermoBackend = "REFPROP") -> CP.AbstractState:
    fluid_str, mole_fracs = parse_fluid_string(wf)
    state = CP.AbstractState(backend, fluid_str)
    if mole_fracs is not None:
        state.set_mole_fractions(mole_fracs)
    return state


@lru_cache(maxsize=256)
def pure_critical_properties(
    fluid: str, backend: ThermoBackend = "REFPROP"
) -> Tuple[float, float]:
    spec = f"{backend}::{fluid}" if backend == "REFPROP" else fluid
    return CP.PropsSI("Tcrit", spec), CP.PropsSI("Pcrit", spec)


@lru_cache(maxsize=256)
def triple_pressure(fluid: str, backend: ThermoBackend = "REFPROP") -> float:
    spec = f"{backend}::{fluid}" if backend == "REFPROP" else fluid
    return CP.PropsSI("ptriple", spec)


def saturation_pressure_at_temperature(
    wf: str, t_k: float, backend: ThermoBackend = "REFPROP", quality: float = 0.0
) -> float:
    state = make_abstract_state(wf, backend)
    state.update(CP.QT_INPUTS, quality, t_k)
    return state.p()


def enthalpy_tp(fluid: str, t_k: float, p_pa: float, backend: ThermoBackend = "HEOS") -> float:
    spec = f"{backend}::{fluid}" if backend == "REFPROP" else fluid
    return CP.PropsSI("H", "T", t_k, "P", p_pa, spec)


@lru_cache(maxsize=256)
def molar_mass(fluid: str, backend: ThermoBackend = "REFPROP") -> float:
    spec = f"{backend}::{fluid}" if backend == "REFPROP" else fluid
    return CP.PropsSI("molar_mass", spec)


def critical_properties(
    fluid1: str,
    fluid2: Optional[str],
    x1: float,
    config: Optional[ThermoConfig] = None,
    refprop1: Optional[str] = None,
    refprop2: Optional[str] = None,
) -> Tuple[float, float]:
    config = config or ThermoConfig()
    rp1 = refprop1 or fluid1
    rp2 = refprop2 or fluid2

    pair_key = (config.backend, frozenset((fluid1, fluid2))) if fluid2 is not None else None
    if pair_key is not None and pair_key in _FAILED_PAIRS:
        raise RuntimeError(
            f"Mixture properties for {fluid1}/{fluid2} are unavailable on "
            f"{config.backend} (known-bad pair)"
        )

    _mark_screened(fluid1, fluid2, x1)
    try:
        if fluid2 is None:
            return pure_critical_properties(
                rp1 if config.backend == "REFPROP" else fluid1, config.backend
            )

        if config.backend != "REFPROP" or not refprop_available():
            _remember_dead_pair(pair_key)
            raise RuntimeError(
                f"Mixture properties for {fluid1}/{fluid2} require REFPROP, which is unavailable"
            )

        try:
            state = make_abstract_state(make_refprop_mixture_string(rp1, rp2, x1), "REFPROP")
        except ThermoError:
            _remember_dead_pair(pair_key)
            raise
        return (state.T_critical(), state.p_critical())
    except ThermoError:
        _SCREEN_FAILED.add(_screen_key(fluid1, fluid2, x1))
        raise


def h_isentropic_from_s_p(
    s_target: float,
    p: float,
    wf: str,
    backend: ThermoBackend = "REFPROP",
    phase_hint: str = "turbine",
) -> float:
    try:
        state = make_abstract_state(wf, backend)
        state.update(CP.PSmass_INPUTS, p, s_target)
        return state.hmass()
    except ThermoError:
        pass

    state = make_abstract_state(wf, backend)
    if phase_hint == "turbine":
        state.update(CP.PQ_INPUTS, p, 0)
        h_bub, s_bub = state.hmass(), state.smass()
        state.update(CP.PQ_INPUTS, p, 1)
        t_dew, h_dew, s_dew = state.T(), state.hmass(), state.smass()
        if s_target > s_dew:
            lo, hi = h_dew, h_dew
            for step in (10.0, 25.0, 50.0, 100.0, 200.0, 400.0):
                try:
                    state.update(CP.PT_INPUTS, p, t_dew + step)
                    s_hi, h_hi = state.smass(), state.hmass()
                except ThermoError:
                    continue
                if np.isfinite(s_hi) and np.isfinite(h_hi) and s_hi >= s_target:
                    hi = h_hi
                    break
            if hi <= lo:
                raise ValueError(
                    f"isentropic solve could not bracket superheated entropy for {wf} at p={p:.0f} Pa"
                )
        elif s_target >= s_bub:
            lo, hi = h_bub, h_dew
        else:
            raise ValueError(
                f"isentropic turbine target entropy below saturated liquid for {wf} at p={p:.0f} Pa"
            )
    else:
        state.update(CP.PQ_INPUTS, p, 0)
        t_bub, h_bub, s_bub = state.T(), state.hmass(), state.smass()
        t_trip = state.Ttriple()
        t_low = max(t_trip + 5.0, t_bub - 30.0)
        try:
            state.update(CP.PT_INPUTS, p, t_low)
            h_low = state.hmass()
        except ThermoError:
            state.update(CP.PT_INPUTS, p, min(t_bub - 10.0, t_bub * 0.98))
            h_low = state.hmass()
        if s_target > s_bub:
            s_target = s_bub - 1e-4 * max(abs(s_bub), 1.0)
        lo, hi = min(h_low, h_bub), max(h_low, h_bub)

    def entropy_residual(h: float) -> float:
        state.update(CP.HmassP_INPUTS, h, p)
        return state.smass() - s_target

    try:
        f_lo, f_hi = entropy_residual(lo), entropy_residual(hi)
    except ThermoError as exc:
        raise ValueError(f"isentropic solve could not evaluate the bracket for {wf}") from exc
    if not np.isfinite(f_lo) or not np.isfinite(f_hi) or f_lo * f_hi > 0:
        raise ValueError(
            f"isentropic solve could not bracket the target entropy for {wf} at p={p:.0f} Pa"
        )
    for _ in range(60):
        if abs(hi - lo) < 1e-3:
            break
        mid = 0.5 * (lo + hi)
        try:
            f_mid = entropy_residual(mid)
        except ThermoError as exc:
            raise ValueError(f"isentropic solve failed during bisection for {wf}") from exc
        if not np.isfinite(f_mid):
            raise ValueError(f"isentropic solve produced a non-finite residual for {wf}")
        if f_mid * f_lo < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)
