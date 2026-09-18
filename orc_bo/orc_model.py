"""Organic Rankine Cycle thermodynamic simulation (single source of truth).

This module replaces the ``_simulation`` function that was copy-pasted across every
pipeline script. :class:`ORCSimulator` precomputes the heat-source/sink enthalpies from
:class:`~orc_bo.config.ORCConfig` and evaluates the cycle efficiency and pinch
constraints for a given working fluid and pair of operating pressures.

Pinch constraints come from a full-profile analysis: the working-fluid temperature is
sampled along each heat exchanger (capturing the bubble/dew kinks and any zeotropic glide)
and compared against the linear water profile, returning the minimum approach. This locates
the true, often *internal*, pinch -- so the fluid must stay at least ``pinch_evap_k`` /
``pinch_cond_k`` degrees from the source/sink profile at every point, not just at the two
ends. The earlier endpoint-only check compared the bubble temperature to the source outlet,
which over-constrained subcooled-inlet operation and excluded valid higher-pressure optima;
see :meth:`ORCSimulator._min_approach` and :class:`~orc_bo.config.ORCConfig`.

An optional recuperator (``use_recuperator``) recovers turbine-exhaust heat to preheat the
evaporator inlet, raising efficiency; it is off by default. See
:meth:`ORCSimulator._recuperated_evap_inlet`.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import CoolProp.CoolProp as CP

from .config import ORCConfig, ThermoBackend
from .logging_setup import get_logger
from . import thermo

logger = get_logger(__name__)


class SimulationResult(NamedTuple):
    """Outcome of an ORC evaluation.

    Indexable as ``(eta, sink_pinch, source_pinch)`` for backward compatibility, and also
    accessible by attribute. ``sink_pinch``/``source_pinch`` are margins in degrees Celsius
    against the configured minimum approach temperature (``pinch_cond_k``/``pinch_evap_k``);
    positive values violate the pinch (either the source/sink profile crosses the working
    fluid, or the two are closer than the required minimum approach).
    """

    eta: float
    sink_pinch: float
    source_pinch: float


class ORCSimulator:
    """Evaluate ORC efficiency and pinch constraints for candidate working fluids.

    Parameters
    ----------
    orc:
        Operating conditions and component efficiencies.
    backend:
        Thermodynamic backend for the working fluid (``"REFPROP"`` or ``"HEOS"``).
    """

    def __init__(self, orc: ORCConfig | None = None, backend: ThermoBackend = "REFPROP") -> None:
        self.orc = orc or ORCConfig()
        self.backend = backend
        # Heat-source/sink water enthalpies depend only on configuration; precompute once.
        o = self.orc
        self._hin_src = thermo.enthalpy_tp("water", o.t_in_source_c + 273.15, o.source_pressure_pa)
        self._hout_src = thermo.enthalpy_tp("water", o.t_out_source_c + 273.15, o.source_pressure_pa)
        # Physical efficiency ceiling: the Carnot bound between the hottest source and coldest
        # sink temperatures. No real cycle can exceed it, so any computed eta above it is a
        # numerical artifact (e.g. a fabricated isentropic state) and is rejected below.
        t_hot = o.t_in_source_c + 273.15
        t_cold = o.t_in_sink_c + 273.15
        self._carnot = 1.0 - t_cold / t_hot if t_hot > 0 else 1.0
        # Backend-coverage instrumentation (per fluid handed to can_evaluate).
        self.n_evaluations = 0
        self.n_backend_failures = 0
        # Ceiling-guard instrumentation (per simulate call): how often a finite, positive
        # efficiency exceeded min(eta_max, Carnot) and was rejected. A non-trivial rate
        # signals numerical artifacts (e.g. isentropic-solver issues), not physics.
        self.n_simulations = 0
        self.n_carnot_rejections = 0

    @property
    def _penalty(self) -> SimulationResult:
        p = self.orc.infeasible_pinch
        return SimulationResult(self.orc.infeasible_penalty, p, p)

    def can_evaluate(self, wf: str) -> bool:
        """Return whether the backend can build this working fluid's model.

        A mixture equation of state exists only for pairs the backend has parameters for;
        unmatched pairs (common on HEOS) fail at ``AbstractState`` construction, *before* any
        flash. Each call and each failure are counted (see :meth:`backend_failure_report`),
        so callers can skip fluids the backend cannot evaluate instead of wasting SCBO
        retries and mislabelling a backend gap as a merely infeasible fluid.
        """
        self.n_evaluations += 1
        try:
            thermo.make_abstract_state(wf, self.backend)
            return True
        except thermo.ThermoError as exc:
            self.n_backend_failures += 1
            logger.debug("Backend cannot build %s: %s", wf, str(exc)[:80])
            return False

    def backend_failure_report(self) -> str:
        """One-line summary of how many fluids the backend could not evaluate."""
        n, f = self.n_evaluations, self.n_backend_failures
        pct = (100.0 * f / n) if n else 0.0
        return f"backend could not evaluate {f}/{n} fluids ({pct:.0f}%)"

    def carnot_report(self) -> str:
        """One-line summary of how often the efficiency-ceiling (Carnot) guard fired.

        Written into ``summary.txt`` after each run so per-run output records whether
        above-ceiling efficiencies (numerical artifacts) were an issue.
        """
        n, r = self.n_simulations, self.n_carnot_rejections
        pct = (100.0 * r / n) if n else 0.0
        if r == 0:
            verdict = "no issue"
        elif pct < 0.1:
            verdict = "negligible"
        else:
            verdict = "investigate: possible isentropic-solver artifacts"
        ceiling = min(self.orc.eta_max, self._carnot)
        return (f"carnot_guard: {r}/{n} simulate calls ({pct:.2f}%) exceeded the eta "
                f"ceiling {ceiling:.4f} and were rejected ({verdict})")

    def _recuperated_evap_inlet(
        self, state: CP.AbstractState, p_evap: float, p_cond: float,
        h1: float, h2: float, t_dew_cond_c: float, t_bub_evap_c: float,
    ) -> float:
        """Enthalpy [J/kg] entering the evaporator after an internal heat exchanger
        (recuperator) preheats the pump outlet with turbine-exhaust heat.

        Models the recuperator as a counterflow exchanger with a cold-end minimum approach
        of ``dt_recup_k`` (the paper's Delta_T_recup): the hot stream (turbine exhaust at
        ``p_cond``) cools toward the cold inlet temperature + approach, the cold stream (pump
        outlet at ``p_evap``) heats toward the hot inlet temperature - approach, and the heat
        actually exchanged is the smaller of the two capacities. The hot stream is not cooled
        below its dew point and the cold stream not heated above its bubble point, so neither
        changes phase inside the recuperator (matching the paper's practice of raising the
        recuperator pinch to avoid recuperator condensation). Turbine and pump work are
        unaffected -- only the evaporator inlet enthalpy rises, reducing the evaporator duty
        and raising efficiency. Returns ``h1`` unchanged if no heat can be transferred or any
        flash fails (the recuperator is a bonus; its failure must not fail the cycle).
        """
        o = self.orc
        dt = o.dt_recup_k
        try:
            state.update(CP.HmassP_INPUTS, h1, p_evap)
            t1 = state.T()  # pump outlet (cold inlet) temperature [K]
            state.update(CP.HmassP_INPUTS, h2, p_cond)
            t2 = state.T()  # turbine outlet (hot inlet) temperature [K]

            # Hot stream cools to (cold inlet + approach), floored at its dew point.
            t_hot_out = max(t1 + dt, t_dew_cond_c + 273.15)
            if t_hot_out >= t2:
                return h1  # exhaust not hot enough to give up any heat
            state.update(CP.PT_INPUTS, p_cond, t_hot_out)
            dh_hot = h2 - state.hmass()

            # Cold stream heats to (hot inlet - approach), capped at its bubble point.
            t_cold_out = min(t2 - dt, t_bub_evap_c + 273.15)
            if t_cold_out <= t1:
                return h1
            state.update(CP.PT_INPUTS, p_evap, t_cold_out)
            dh_cold = state.hmass() - h1

            return h1 + max(0.0, min(dh_hot, dh_cold))
        except thermo.ThermoError:
            return h1

    def _min_approach(
        self, state: CP.AbstractState, p: float, h_start: float, h_end: float,
        t_water_start_c: float, t_water_end_c: float, *, fluid_is_hot: bool,
        knots: tuple[float, ...] = (), n: int = 10,
    ) -> float:
        """Minimum temperature approach [degC] between the working fluid and the water stream
        by a full-profile pinch analysis (not just the exchanger endpoints).

        The working fluid flows from enthalpy ``h_start`` to ``h_end`` at pressure ``p``; the
        single-phase water stream's temperature varies linearly with the heat transferred, from
        ``t_water_start_c`` (aligned with ``h_start``) to ``t_water_end_c`` (aligned with
        ``h_end``). That linearity is exact because heat transferred is linear in the fluid
        enthalpy at constant mass flow, so sampling along the fluid enthalpy traces the true
        temperature profile. The endpoint-only check this replaces mis-located the pinch: for a
        subcooled inlet the tightest approach is *internal* (at the bubble point, where the
        source is hotter than its outlet), so comparing the bubble temperature to the source
        outlet was over-conservative and excluded valid higher-pressure optima (matching the
        paper's points).

        Sampling is ``n`` uniform steps PLUS every ``knots`` enthalpy (the bubble/dew phase
        boundaries) that falls in range. The kinks matter because the pinch of these profiles
        sits at a phase boundary (where the fluid temperature stops rising / starts falling); a
        purely uniform grid can step over that sharp corner and under-report the pinch, so the
        knots are sampled explicitly and a small ``n`` then suffices. ``fluid_is_hot`` selects
        the sign: the evaporator's water is the hot stream (gap = water - fluid); the
        condenser's fluid is hot (gap = fluid - water). A negative return means the profiles
        cross.
        """
        span = h_end - h_start
        fracs = [k / n for k in range(n + 1)]
        if span != 0.0:
            lo, hi = (h_start, h_end) if span > 0 else (h_end, h_start)
            fracs += [(hk - h_start) / span for hk in knots if lo < hk < hi]
        min_gap = float("inf")
        for frac in fracs:
            state.update(CP.HmassP_INPUTS, h_start + frac * span, p)
            t_wf_c = state.T() - 273.15
            t_water_c = t_water_start_c + frac * (t_water_end_c - t_water_start_c)
            gap = (t_wf_c - t_water_c) if fluid_is_hot else (t_water_c - t_wf_c)
            if gap < min_gap:
                min_gap = gap
        return min_gap

    def simulate(self, wf: str, p_evap_bar: float, p_cond_bar: float) -> SimulationResult:
        """Simulate one ORC operating point.

        Parameters
        ----------
        wf:
            Working-fluid string (pure name or REFPROP mixture spec).
        p_evap_bar, p_cond_bar:
            Evaporator and condenser pressures in bar.

        Returns
        -------
        SimulationResult
            Efficiency and the binding sink/source pinch margins. On any infeasible or
            failed evaluation, returns the configured infeasibility penalty.
        """
        o = self.orc
        self.n_simulations += 1
        p_evap = p_evap_bar * 1e5
        p_cond = p_cond_bar * 1e5

        if p_cond >= p_evap:
            return self._penalty

        try:
            state = thermo.make_abstract_state(wf, self.backend)

            # Evaporator exit: saturated vapor.
            state.update(CP.PQ_INPUTS, p_evap, 1)
            h_g, s_g = state.hmass(), state.smass()

            # Condenser exit: saturated liquid.
            state.update(CP.PQ_INPUTS, p_cond, 0)
            h_f, s_f = state.hmass(), state.smass()

            # Turbine: isentropic expansion with efficiency.
            h2s = thermo.h_isentropic_from_s_p(s_g, p_cond, wf, self.backend, "turbine")
            h2 = h_g - o.turbine_eff * (h_g - h2s)

            # Pump: isentropic compression with efficiency.
            h1s = thermo.h_isentropic_from_s_p(s_f, p_evap, wf, self.backend, "pump")
            h1 = h_f - (h_f - h1s) / o.pump_eff

            # Saturation states at the recuperator's phase boundaries (dew at the condenser,
            # bubble at the evaporator) so it neither condenses nor boils a stream; the same
            # enthalpies are the pinch "knots" -- the kinks each min-approach must sample.
            state.update(CP.PQ_INPUTS, p_cond, 1)
            t_dew_cond_c = state.T() - 273.15
            h_dew_cond = state.hmass()
            state.update(CP.PQ_INPUTS, p_evap, 0)
            t_bub_evap_c = state.T() - 273.15
            h_bub_evap = state.hmass()

            # Optional recuperator: preheat the evaporator inlet with turbine-exhaust heat.
            # It must be applied before the pinch analysis because it changes both the
            # evaporator inlet (h_evap_in) and, by the same heat, the condenser inlet.
            h_evap_in = h1
            if o.use_recuperator:
                h_evap_in = self._recuperated_evap_inlet(
                    state, p_evap, p_cond, h1, h2, t_dew_cond_c, t_bub_evap_c
                )
            # Heat the recuperator drew from the exhaust also cools the condenser inlet.
            h_cond_in = h2 - (h_evap_in - h1)

            # Pinch constraints by full-profile analysis (minimum approach along each
            # exchanger), not just the endpoints -- see _min_approach. Positive = the profiles
            # come closer than the required minimum approach (or cross); feasible when <= 0.
            src_approach = self._min_approach(
                state, p_evap, h_evap_in, h_g, o.t_out_source_c, o.t_in_source_c,
                fluid_is_hot=False, knots=(h_bub_evap,))
            snk_approach = self._min_approach(
                state, p_cond, h_cond_in, h_f, o.t_out_sink_c, o.t_in_sink_c,
                fluid_is_hot=True, knots=(h_dew_cond,))
            src_pinch = o.pinch_evap_k - src_approach
            snk_pinch = o.pinch_cond_k - snk_approach

            # Energy balance. The source fixes q_evap; the (possibly preheated) inlet enthalpy
            # sets the working-fluid flow. Turbine and pump specific work are unchanged; a
            # higher h_evap_in shrinks (h_g - h_evap_in), raising mfr_wf and hence efficiency.
            q_evap = o.mfr_source * (self._hin_src - self._hout_src)
            if (h_g - h_evap_in) <= 0:
                return self._penalty
            mfr_wf = q_evap / (h_g - h_evap_in)
            w_pump = mfr_wf * (h1 - h_f)
            w_turb = mfr_wf * (h_g - h2)
            w_gen = o.generator_eff * w_turb
            eta = (w_gen - w_pump) / q_evap

            if not np.isfinite(eta) or eta < 0:
                return self._penalty
            ceiling = min(o.eta_max, self._carnot)
            if eta > ceiling:
                self.n_carnot_rejections += 1
                logger.debug("eta=%.4f exceeds ceiling %.4f for %s; rejected", eta, ceiling, wf)
                return self._penalty

            return SimulationResult(eta, snk_pinch, src_pinch)

        except thermo.ThermoError as exc:
            logger.debug("ORC simulation failed for wf=%s p=(%.3f,%.3f): %s",
                         wf, p_evap_bar, p_cond_bar, exc)
            return self._penalty
