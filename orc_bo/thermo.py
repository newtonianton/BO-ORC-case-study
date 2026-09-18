"""Thermodynamic property access layer.

This is the only module that talks to CoolProp/REFPROP. Everything else in the package
goes through these helpers so that the backend (REFPROP vs HEOS) and the
REFPROP-unavailable fallback behavior are configured in exactly one place.

Key behaviors
-------------
* Pure fluids work on either backend; binary mixtures require REFPROP.
* When REFPROP cannot return mixture critical properties, :func:`critical_properties`
  raises (no analytic mixing-rule fallback): a mixture the reference model cannot
  describe is treated as unrealizable, and pipelines skip it. Mixtures that *screen*
  fine but later fail cycle simulation instead receive the infeasible penalty, which
  labels the validity classifier away from that property region.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
import CoolProp.CoolProp as CP

from .config import ThermoBackend, ThermoConfig
from .logging_setup import get_logger

logger = get_logger(__name__)

# Default REFPROP install directory. On Windows this is the standard installer location
# (contains REFPRP64.dll and the fluid files). Elsewhere -- e.g. an HPC node, where REFPROP is
# a librefprop.so built from the licensed FORTRAN source and installed under $HOME -- there is
# no conventional location, so the default is empty and ORC_BO_REFPROP_PATH must supply it.
_DEFAULT_REFPROP_PATH = r"C:\Program Files (x86)\REFPROP" if sys.platform == "win32" else ""


def _configure_refprop() -> None:
    """Point CoolProp at the REFPROP installation so its REFPROP backend can load.

    CoolProp needs the directory containing ``REFPRP64.dll`` and the fluid files. It is read
    from the ``ORC_BO_REFPROP_PATH`` environment variable, defaulting to the standard Windows
    location. This must run before the first REFPROP call, so it runs at import time; it is a
    no-op when the directory is absent (machines without REFPROP), leaving pure-fluid HEOS
    work unaffected.
    """
    path = os.environ.get("ORC_BO_REFPROP_PATH", _DEFAULT_REFPROP_PATH)
    if path and os.path.isdir(path):
        try:
            CP.set_config_string(CP.ALTERNATIVE_REFPROP_PATH, path)
        except (ValueError, RuntimeError):  # pragma: no cover - best-effort config
            logger.debug("Could not set REFPROP path to %s", path)


_configure_refprop()

# CoolProp raises ValueError for most failed property evaluations; some backends raise
# RuntimeError. These are the exceptions we treat as "property unavailable".
ThermoError = (ValueError, RuntimeError)

# Instrumentation: property screens (cost accounting). A screen is *attempting to find out a
# chemical's properties* -- so it is counted once per DISTINCT chemical, not once per call. The
# pipelines re-look-up properties they already hold (e.g. realizing a Stage-1-screened fluid for
# its SCBO run, or the nearest-fluid pick after inverse-design targeting); those repeats are
# free, because the value is already in D_cp.
#
# FAILED attempts ARE counted (changed 2026-08-07). Asking REFPROP for a pair it has no mixing
# model for still consumes lab effort, so it is billed; the chemical is recorded either way, so a
# retry of the same failed pair is free like any other repeat. ``failed_screen_count`` reports
# how many of the screens returned nothing, which is worth watching per arm: whichever pipeline
# proposes more REFPROP-incompatible pairs now pays for it.
#
# Pipelines reset this before Stage-1 targeting and read it after, giving the screening count L.
_SCREEN_COUNT: list = [0]
_SCREENED: set = set()
_SCREEN_FAILED: set = set()
# Component PAIRS known to have no mixture model, keyed by (backend, pair). Whether a pair can
# be evaluated is a property of the PAIR, not of the composition: Water|R114 fails at every x1.
# A chemist who failed to characterise it at one composition would not pay to retry at seven
# others, so the pair is charged once and further compositions of it are free. Without this the
# targeting loop bills the same impossible pair repeatedly -- one smoke run hit Water|R114 at 8
# compositions. The backend is part of the key because availability differs between them: a
# mixture unevaluable on HEOS may be perfectly fine on REFPROP.
_FAILED_PAIRS: set = set()


def reset_screen_count() -> None:
    """Reset the property-screen counter and the set of already-screened chemicals."""
    _SCREEN_COUNT[0] = 0
    _SCREENED.clear()
    _SCREEN_FAILED.clear()
    _FAILED_PAIRS.clear()


def _screen_key(fluid1: str, fluid2: Optional[str], x1: float) -> tuple:
    """Canonical identity of one chemical, for screen counting.

    Canonicalized by name order so ``(A, B, x)`` and ``(B, A, 1-x)`` -- the same physical
    mixture -- coincide. Callers pass components in snapped ``(j1, j2)`` order (see
    :func:`orc_bo.geometry.snap_selection`), and reversed orderings of one composition do occur
    across proposals, so canonicalizing here is load-bearing, not defensive.
    """
    if fluid2 is None:
        return (fluid1, None, None)
    if fluid2 < fluid1:
        return (fluid2, fluid1, round(1.0 - float(x1), 6))
    return (fluid1, fluid2, round(float(x1), 6))


def _mark_screened(fluid1: str, fluid2: Optional[str], x1: float) -> bool:
    """Count this chemical if it has not been screened since the last reset.

    Returns whether it was newly counted, so a caller can record a failure against the same
    chemical exactly once.
    """
    key = _screen_key(fluid1, fluid2, x1)
    if key in _SCREENED:
        return False
    _SCREENED.add(key)
    _SCREEN_COUNT[0] += 1
    return True


def mark_screen(fluid1: str, fluid2: Optional[str] = None, x1: float = 1.0) -> None:
    """Publicly register a property screen the pipeline performed outside this module.

    Needed because :func:`orc_bo.pipelines.common.realize_candidate` reaches a PURE critical
    point via :func:`pure_critical_properties` (HEOS), which does not pass through
    :func:`critical_properties` and so would otherwise leave pure-mode screening uncounted and
    unbilled.
    """
    _mark_screened(fluid1, fluid2, x1)


def screen_count() -> int:
    """Number of distinct chemicals screened since the last reset (failures included)."""
    return _SCREEN_COUNT[0]


def failed_screen_count() -> int:
    """How many of those screens returned no properties (e.g. no REFPROP mixing model)."""
    return len(_SCREEN_FAILED)


def _remember_dead_pair(pair_key: Optional[tuple]) -> None:
    """Record a component pair the backend cannot model AT ALL.

    Only for failures that are composition-independent -- the backend could not even load the
    pair. A critical-point solve that fails at one mole fraction says nothing about the others
    and must not land here, or one bad composition would blacklist a usable mixture.
    """
    if pair_key is not None:
        _FAILED_PAIRS.add(pair_key)


@lru_cache(maxsize=1)
def refprop_available() -> bool:
    """Return whether the REFPROP backend is usable on this machine (cached).

    The result is cached for the process lifetime; REFPROP availability does not change
    while running.
    """
    try:
        CP.PropsSI("Tcrit", "REFPROP::R134a") # test common fluid, CoolProp acts as wrapper
        return True
    except ThermoError as exc:
        logger.warning("REFPROP backend unavailable: %s", exc)
        return False


def parse_fluid_string(wf: str) -> Tuple[str, Optional[List[float]]]:
    """Parse a working-fluid string into a CoolProp fluid spec and mole fractions.

    Examples
    --------
    ``"REFPROP::R134a"``            -> ``("R134a", None)``
    ``"R134a"``                     -> ``("R134a", None)``
    ``"REFPROP::R32[0.7]&R125[0.3]"`` -> ``("R32&R125", [0.7, 0.3])``

    Returns
    -------
    tuple
        ``(fluid_string, mole_fractions)`` where ``mole_fractions`` is ``None`` for a
        pure fluid and a normalized list for a mixture.
    """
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
    """Create a configured CoolProp ``AbstractState`` for a pure fluid or mixture.

    Parameters
    ----------
    wf:
        Working-fluid string (pure name or REFPROP mixture spec).
    backend:
        ``"REFPROP"`` or ``"HEOS"``.

    Returns
    -------
    CoolProp.AbstractState
        State object with mole fractions set for mixtures.
    """
    fluid_str, mole_fracs = parse_fluid_string(wf)
    state = CP.AbstractState(backend, fluid_str)
    if mole_fracs is not None:
        state.set_mole_fractions(mole_fracs)
    return state


@lru_cache(maxsize=256)
def pure_critical_properties(
    fluid: str, backend: ThermoBackend = "REFPROP"
) -> Tuple[float, float]:
    """Return ``(Tcrit [K], Pcrit [Pa])`` for a pure fluid (cached)."""
    spec = f"{backend}::{fluid}" if backend == "REFPROP" else fluid
    return CP.PropsSI("Tcrit", spec), CP.PropsSI("Pcrit", spec)


@lru_cache(maxsize=256)
def triple_pressure(fluid: str, backend: ThermoBackend = "REFPROP") -> float:
    """Return the triple-point pressure [Pa] of a pure fluid (cached)."""
    spec = f"{backend}::{fluid}" if backend == "REFPROP" else fluid
    return CP.PropsSI("ptriple", spec)


def saturation_pressure_at_temperature(
    wf: str, t_k: float, backend: ThermoBackend = "REFPROP", quality: float = 0.0
) -> float:
    """Saturation pressure [Pa] of ``wf`` at temperature ``t_k`` [K] and vapor ``quality``.

    Works for pure fluids and mixtures alike, since it flashes the already-built
    working-fluid string ``wf`` (pure name or REFPROP mixture spec) rather than looking up
    per-component properties. ``quality=0`` (bubble point, the default) and ``quality=1``
    (dew point) coincide for a pure fluid; for a mixture they differ by the glide.

    Used to derive physically-motivated SCBO search bounds from the fixed ORC source/sink
    temperatures (see :mod:`orc_bo.scbo`), as an alternative to the generic
    triple-to-critical pressure range.

    Raises
    ------
    ValueError, RuntimeError
        When the backend cannot flash ``wf`` at ``t_k`` (e.g. ``t_k`` outside the fluid's
        valid saturation range). Callers should catch :data:`ThermoError` and fall back.
    """
    state = make_abstract_state(wf, backend)
    state.update(CP.QT_INPUTS, quality, t_k)
    return state.p()


def enthalpy_tp(fluid: str, t_k: float, p_pa: float, backend: ThermoBackend = "HEOS") -> float:
    """Return mass-specific enthalpy [J/kg] at temperature ``t_k`` and pressure ``p_pa``.

    Used for the heat-source/sink water streams, which are evaluated with the HEOS backend
    so they work regardless of REFPROP availability.
    """
    spec = f"{backend}::{fluid}" if backend == "REFPROP" else fluid
    return CP.PropsSI("H", "T", t_k, "P", p_pa, spec)


@lru_cache(maxsize=256)
def molar_mass(fluid: str, backend: ThermoBackend = "REFPROP") -> float:
    """Return the molar mass [kg/mol] of a pure fluid (cached).

    Useful for converting mole fractions to mass fractions (e.g. for mass-weighted GWP).
    """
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
    """Return ``(Tcrit, Pcrit)`` for a pure fluid or binary mixture.

    Mixture critical points come from the REFPROP equation of state only. If REFPROP is
    unavailable or cannot evaluate the pair, the error **propagates** (there is no analytic
    mixing-rule fallback): a mixture the reference model cannot describe is treated as
    unrealizable and skipped by the pipelines. Only a *successful* evaluation counts as one
    lab-scale screen for cost accounting; a failed attempt (the error propagates) yields no
    usable screen and is free, mirroring the one-stage pipeline's free failed initializations.

    Parameters
    ----------
    fluid1:
        First (or only) component's display/HEOS name.
    fluid2:
        Second component's display/HEOS name, or ``None`` for a pure fluid.
    x1:
        Mole fraction of ``fluid1`` (ignored for pure fluids).
    config:
        Thermo configuration; defaults to :class:`ThermoConfig` defaults.
    refprop1, refprop2:
        Optional REFPROP names for the two components (REFPROP and HEOS do not share a
        name space). Default to ``fluid1``/``fluid2`` when omitted.

    Returns
    -------
    tuple
        ``(Tcrit [K], Pcrit [Pa])``.

    Raises
    ------
    ValueError, RuntimeError
        When the backend cannot evaluate the fluid or mixture.
    """
    config = config or ThermoConfig()
    rp1 = refprop1 or fluid1
    rp2 = refprop2 or fluid2

    # A pair already known to have no mixture model fails at every composition, so it is not
    # re-billed: the run learned that the first time and would not pay to find out again.
    pair_key = (config.backend, frozenset((fluid1, fluid2))) if fluid2 is not None else None
    if pair_key is not None and pair_key in _FAILED_PAIRS:
        raise RuntimeError(
            f"Mixture properties for {fluid1}/{fluid2} are unavailable on "
            f"{config.backend} (known-bad pair)"
        )

    # Mark BEFORE attempting: the screen is the attempt to characterise the chemical, and an
    # attempt that comes back empty still consumed lab effort. Marking first is what makes a
    # failed lookup billable while keeping a retry of the same chemical free.
    _mark_screened(fluid1, fluid2, x1)
    try:
        if fluid2 is None:
            return pure_critical_properties(
                rp1 if config.backend == "REFPROP" else fluid1, config.backend
            )

        # Mixture: only the equation of state is acceptable. Use the AbstractState critical-point
        # API (not PropsSI("Tcrit", ...), which routes through the single-fluid Props1SI path and
        # cannot parse mixture strings, spuriously failing for every mixture).
        if config.backend != "REFPROP" or not refprop_available():
            # The backend cannot do mixtures at all -- true for this pair at every composition.
            _remember_dead_pair(pair_key)
            raise RuntimeError(
                f"Mixture properties for {fluid1}/{fluid2} require REFPROP, which is unavailable"
            )

        # TWO failures are possible here and they mean different things.
        #
        # (1) CONSTRUCTION fails ("Could not load these fluids: WATER|R114"). The backend has no
        #     mixture model for the pair at all; it is dead at EVERY composition, so remember it
        #     and stop paying to rediscover that.
        # (2) The critical-point SOLVE fails after the state loaded fine. That is a numerical
        #     failure at THIS composition, which says nothing about the pair elsewhere -- it must
        #     NOT condemn the pair, or one bad x1 would blacklist a perfectly good mixture.
        #
        # There is no error code to separate them: CoolProp raises the same exception types for
        # both. What distinguishes them is WHERE they are raised, so the construction gets its
        # own try rather than relying on matching message text (which is not a stable contract).
        try:
            state = make_abstract_state(make_refprop_mixture_string(rp1, rp2, x1), "REFPROP")
        except ThermoError:
            _remember_dead_pair(pair_key)
            raise
        return (state.T_critical(), state.p_critical())
    except ThermoError:
        _SCREEN_FAILED.add(_screen_key(fluid1, fluid2, x1))
        raise


def make_refprop_mixture_string(fluid1: str, fluid2: str, x1: float) -> str:
    """Build a REFPROP mixture string (re-exported from :mod:`orc_bo.geometry`)."""
    x2 = 1.0 - x1
    return f"REFPROP::{fluid1}[{x1:.8f}]&{fluid2}[{x2:.8f}]"


def h_isentropic_from_s_p(
    s_target: float,
    p: float,
    wf: str,
    backend: ThermoBackend = "REFPROP",
    phase_hint: str = "turbine",
) -> float:
    """Enthalpy [J/kg] at pressure ``p`` and entropy ``s_target`` for fluid ``wf``.

    Tries a direct ``(P, S)`` flash; if the backend cannot invert directly (a known
    REFPROP limitation, historically "error 1450"), falls back to bisection on enthalpy
    at fixed pressure within an appropriate bracket for the turbine (two-phase) or pump
    (subcooled) leg.

    Parameters
    ----------
    s_target:
        Target mass-specific entropy [J/kg/K].
    p:
        Pressure [Pa].
    wf:
        Working-fluid string.
    backend:
        Thermo backend.
    phase_hint:
        ``"turbine"`` (expand into two-phase) or ``"pump"`` (compress subcooled liquid).

    Returns
    -------
    float
        The isentropic enthalpy [J/kg].
    """
    # Direct inversion.
    try:
        state = make_abstract_state(wf, backend)
        state.update(CP.PSmass_INPUTS, p, s_target)
        return state.hmass()
    except ThermoError:
        pass  # Fall through to bisection.

    state = make_abstract_state(wf, backend)
    if phase_hint == "turbine":
        state.update(CP.PQ_INPUTS, p, 0)
        h_bub, s_bub = state.hmass(), state.smass()
        state.update(CP.PQ_INPUTS, p, 1)
        h_dew, s_dew = state.hmass(), state.smass()
        s_target = min(max(s_target, s_bub * 1.0001), s_dew * 0.9999)
        lo, hi = h_bub, h_dew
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
            s_target = s_bub * 0.9999
        lo, hi = min(h_low, h_bub), max(h_low, h_bub)

    def entropy_residual(h: float) -> float:
        state.update(CP.HmassP_INPUTS, h, p)
        return state.smass() - s_target

    # Bisect for the enthalpy whose entropy matches the target. If the bracket does not
    # enclose a sign change (the target entropy lies outside the two-phase range) or the
    # backend returns a non-finite residual, the isentropic state cannot be trusted: raise
    # rather than return the bracket midpoint. Returning the midpoint historically fabricated
    # a plausible-looking enthalpy that produced above-Carnot efficiencies; the caller
    # (:meth:`ORCSimulator.simulate`) instead treats the raised error as an infeasible point.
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
