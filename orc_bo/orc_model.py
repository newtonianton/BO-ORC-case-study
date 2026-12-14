from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
import CoolProp.CoolProp as CP

from .config import RECUPERATOR_DEPRECATION, ORCConfig, ThermoBackend
from .logging_setup import get_logger
from . import thermo

logger = get_logger(__name__)


class SimulationResult(NamedTuple):

    eta: float
    sink_pinch: float
    source_pinch: float


class ORCSimulator:

    def __init__(self, orc: ORCConfig | None = None, backend: ThermoBackend = "REFPROP") -> None:
        self.orc = orc or ORCConfig()
        self.backend = backend
        o = self.orc
        if o.use_recuperator:
            warnings.warn(RECUPERATOR_DEPRECATION, DeprecationWarning, stacklevel=2)
        self._hin_src = thermo.enthalpy_tp("water", o.t_in_source_c + 273.15, o.source_pressure_pa)
        self._hout_src = thermo.enthalpy_tp("water", o.t_out_source_c + 273.15, o.source_pressure_pa)
        t_hot = o.t_in_source_c + 273.15
        t_cold = o.t_in_sink_c + 273.15
        self._carnot = 1.0 - t_cold / t_hot if t_hot > 0 else 1.0
        self.n_evaluations = 0
        self.n_backend_failures = 0
        self.n_simulations = 0
        self.n_carnot_rejections = 0

    @property
    def _penalty(self) -> SimulationResult:
        p = self.orc.infeasible_pinch
        return SimulationResult(self.orc.infeasible_penalty, p, p)

    def can_evaluate(self, wf: str) -> bool:
        self.n_evaluations += 1
        try:
            thermo.make_abstract_state(wf, self.backend)
            return True
        except thermo.ThermoError as exc:
            self.n_backend_failures += 1
            logger.debug("Backend cannot build %s: %s", wf, str(exc)[:80])
            return False

    def backend_failure_report(self) -> str:
        n, f = self.n_evaluations, self.n_backend_failures
        pct = (100.0 * f / n) if n else 0.0
        return f"backend could not evaluate {f}/{n} fluids ({pct:.0f}%)"

    def carnot_report(self) -> str:
        n, r = self.n_simulations, self.n_carnot_rejections
        pct = (100.0 * r / n) if n else 0.0
        if r == 0:
            verdict = "no issue"
        elif pct < 0.1:
            verdict = "negligible"
        else:
            verdict = "investigate: possible isentropic-solver artifacts"
        ceiling = min(self.orc.eta_max, self._carnot)
        return (
            f"carnot_guard: {r}/{n} simulate calls ({pct:.2f}%) exceeded the eta "
            f"ceiling (global {ceiling:.4f}, or the per-point Carnot bound from the "
            f"evaporator dew / condenser bubble temperatures) and were rejected ({verdict})"
        )

    def recuperator_report(self) -> str:
        return (f"recuperator: DEPRECATED, ENABLED (dt_recup_k={self.orc.dt_recup_k:.1f} K) "
                "-- eta is not comparable with non-recuperated runs")

    def _recuperated_evap_inlet(
        self, state: CP.AbstractState, p_evap: float, p_cond: float,
        h1: float, h2: float, t_dew_cond_c: float, t_bub_evap_c: float,
    ) -> float:
        o = self.orc
        dt = o.dt_recup_k
        try:
            state.update(CP.HmassP_INPUTS, h1, p_evap)
            t1 = state.T()
            state.update(CP.HmassP_INPUTS, h2, p_cond)
            t2 = state.T()

            t_hot_out = max(t1 + dt, t_dew_cond_c + 273.15)
            if t_hot_out >= t2:
                return h1
            state.update(CP.PT_INPUTS, p_cond, t_hot_out)
            dh_hot = h2 - state.hmass()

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
        o = self.orc
        self.n_simulations += 1
        p_evap = p_evap_bar * 1e5
        p_cond = p_cond_bar * 1e5

        if p_cond >= p_evap:
            return self._penalty

        try:
            state = thermo.make_abstract_state(wf, self.backend)

            state.update(CP.PQ_INPUTS, p_evap, 1)
            t_dew_evap_k = state.T()
            h_g, s_g = state.hmass(), state.smass()

            state.update(CP.PQ_INPUTS, p_cond, 0)
            t_bub_cond_k = state.T()
            h_f, s_f = state.hmass(), state.smass()

            h2s = thermo.h_isentropic_from_s_p(s_g, p_cond, wf, self.backend, "turbine")
            h2 = h_g - o.turbine_eff * (h_g - h2s)

            h1s = thermo.h_isentropic_from_s_p(s_f, p_evap, wf, self.backend, "pump")
            h1 = h_f - (h_f - h1s) / o.pump_eff

            state.update(CP.PQ_INPUTS, p_cond, 1)
            t_dew_cond_c = state.T() - 273.15
            h_dew_cond = state.hmass()
            state.update(CP.PQ_INPUTS, p_evap, 0)
            t_bub_evap_c = state.T() - 273.15
            h_bub_evap = state.hmass()

            h_evap_in = h1
            if o.use_recuperator:
                h_evap_in = self._recuperated_evap_inlet(
                    state, p_evap, p_cond, h1, h2, t_dew_cond_c, t_bub_evap_c
                )
            h_cond_in = h2 - (h_evap_in - h1)

            src_approach = self._min_approach(
                state, p_evap, h_evap_in, h_g, o.t_out_source_c, o.t_in_source_c,
                fluid_is_hot=False, knots=(h_bub_evap,))
            snk_approach = self._min_approach(
                state, p_cond, h_cond_in, h_f, o.t_out_sink_c, o.t_in_sink_c,
                fluid_is_hot=True, knots=(h_dew_cond,))
            src_pinch = o.pinch_evap_k - src_approach
            snk_pinch = o.pinch_cond_k - snk_approach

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
            local_carnot = 1.0 - t_bub_cond_k / t_dew_evap_k if t_dew_evap_k > 0 else 0.0
            ceiling = min(o.eta_max, self._carnot, local_carnot)
            if eta > ceiling:
                self.n_carnot_rejections += 1
                logger.debug("eta=%.4f exceeds ceiling %.4f for %s; rejected", eta, ceiling, wf)
                return self._penalty

            return SimulationResult(eta, snk_pinch, src_pinch)

        except thermo.ThermoError as exc:
            logger.debug("ORC simulation failed for wf=%s p=(%.3f,%.3f): %s",
                         wf, p_evap_bar, p_cond_bar, exc)
            return self._penalty
