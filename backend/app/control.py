"""Decision / control engine: PI loops + predictive pre-emption + configurable safety limits.

Four loops: temperature -> heater, oxygen -> gas supply (then pump), pH -> buffer dosing,
flow -> pump command (compensates blockages). In AUTO mode the commands are applied;
in MANUAL mode they are only reported as recommendations.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

from .simulation import Actuators
from .tissues import Tissue

ACT_LIMITS_DEFAULT = {"heater": (0.0, 1.0), "gas": (0.0, 1.0), "buffer": (0.1, 0.9)}


@dataclass
class PI:
    kp: float
    ki: float
    lo: float
    hi: float
    integral: float = 0.0

    def update(self, error: float, dt: float, base: float) -> tuple[float, bool]:
        unsat = base + self.kp * error + self.ki * self.integral
        out = float(np.clip(unsat, self.lo, self.hi))
        saturated = out != unsat
        if not saturated or (error * (unsat - out) < 0):   # anti-windup
            self.integral += error * dt
        return out, saturated


class ControlEngine:
    def __init__(self, tissue: Tissue, nominal: Actuators):
        self.tissue = tissue
        self.nominal = nominal
        self.mode = "auto"                      # auto | manual
        self.manual = Actuators(**nominal.__dict__)
        self.current = Actuators(**nominal.__dict__)
        self.limits = {"heater": list(ACT_LIMITS_DEFAULT["heater"]), "gas": list(ACT_LIMITS_DEFAULT["gas"]),
                       "buffer": list(ACT_LIMITS_DEFAULT["buffer"]),
                       "pump": [5.0, tissue.flow * 2.0]}
        self.loops = {
            "temp": PI(kp=0.25, ki=0.004, lo=0.0, hi=1.0),
            "do": PI(kp=0.12, ki=0.0015, lo=0.0, hi=1.0),
            "ph": PI(kp=1.2, ki=0.01, lo=0.1, hi=0.9),
            "flow": PI(kp=0.8, ki=0.02, lo=5.0, hi=tissue.flow * 2.0),
        }
        self.history: list[dict] = []           # regulation history
        self._last_logged: dict[str, tuple[float, float]] = {}
        self.status: dict[str, dict] = {}

    # ---- configuration --------------------------------------------
    def set_mode(self, mode: str):
        if mode not in ("auto", "manual"):
            raise ValueError("mode must be 'auto' or 'manual'")
        if mode == "manual":
            self.manual = Actuators(**self.current.__dict__)
        self.mode = mode

    def set_manual(self, **vals):
        for k, v in vals.items():
            if v is not None and hasattr(self.manual, k):
                lo, hi = self.limits[k]
                setattr(self.manual, k, float(np.clip(v, lo, hi)))
        self.mode = "manual"

    def set_limits(self, limits: dict):
        for k, (lo, hi) in limits.items():
            if k in self.limits and lo < hi:
                self.limits[k] = [float(lo), float(hi)]
                if k in self.loops:
                    pass
        self.loops["temp"].lo, self.loops["temp"].hi = self.limits["heater"]
        self.loops["do"].lo, self.loops["do"].hi = self.limits["gas"]
        self.loops["ph"].lo, self.loops["ph"].hi = self.limits["buffer"]
        self.loops["flow"].lo, self.loops["flow"].hi = self.limits["pump"]

    # ---- core step --------------------------------------------------
    def decide(self, reading: dict, forecast: dict | None, dt: float, t: float) -> dict:
        tis = self.tissue
        cmd = Actuators(**self.current.__dict__)
        reasons: dict[str, str] = {}
        recs: list[dict] = []

        def eff(param: str) -> float:
            """Blend present value with the forecast at ~30 s ahead so we act before a limit is hit."""
            v = reading[param]
            if forecast and param in forecast and forecast[param].get("values"):
                vals = forecast[param]["values"]
                idx = min(len(vals) - 1, 14)
                return 0.7 * v + 0.3 * vals[idx]
            return v

        # temperature -> heater
        e = tis.temp - eff("temp")
        cmd.heater, sat = self.loops["temp"].update(e, dt, self.nominal.heater)
        status_temp = self._loop_status("temp", reading["temp"], sat)
        if abs(e) > tis.temp_optimal.hi - tis.temp:
            reasons["heater"] = f"temperature {reading['temp']:.2f} C vs target {tis.temp:.1f} C"

        # oxygen -> gas, then pump boost if gas is saturated
        e = tis.do - eff("do")
        cmd.gas, sat_do = self.loops["do"].update(e, dt, self.nominal.gas)
        status_do = self._loop_status("do", reading["do"], sat_do)
        if abs(e) > tis.do_optimal.hi - tis.do:
            reasons["gas"] = f"dissolved oxygen {reading['do']:.2f} mg/L vs target {tis.do:.1f} mg/L"

        # pH -> buffer
        e = tis.ph - eff("ph")
        cmd.buffer, sat = self.loops["ph"].update(e, dt, self.nominal.buffer)
        status_ph = self._loop_status("ph", reading["ph"], sat)
        if abs(e) > tis.ph_optimal.hi - tis.ph:
            reasons["buffer"] = f"pH {reading['ph']:.3f} vs target {tis.ph:.2f}"

        # flow -> pump (compensates blockage; oxygen demand adds a feed-forward boost)
        e = tis.flow - reading["flow"]
        pump_base = self.nominal.pump
        pump, sat_f = self.loops["flow"].update(e, dt, pump_base)
        if sat_do and reading["do"] < tis.do_optimal.lo:
            pump *= 1.15
            reasons["pump"] = "oxygen supply saturated - raising perfusion to deliver more oxygen"
        cmd.pump = float(np.clip(pump, *self.limits["pump"]))
        status_flow = self._loop_status("flow", reading["flow"], sat_f)
        if "pump" not in reasons and abs(e) > tis.flow * 0.15:
            reasons["pump"] = f"flow {reading['flow']:.1f} uL/min vs target {tis.flow:.0f} uL/min"

        self.status = {"temp": status_temp, "do": status_do, "ph": status_ph, "flow": status_flow}
        for k in ("heater", "gas", "buffer", "pump"):
            if k in reasons:
                recs.append({"actuator": k, "value": round(getattr(cmd, k), 3), "reason": reasons[k]})

        if self.mode == "auto":
            self.current = cmd
            self._log(t, cmd, reasons)
        else:
            self.current = Actuators(**self.manual.__dict__)
            for loop in self.loops.values():     # don't wind up while manual
                loop.integral = 0.0
            for s in self.status.values():
                s["state"] = "manual"
        return {"mode": self.mode, "actuators": self.current.to_dict(), "recommendations": recs,
                "loops": self.status}

    def _loop_status(self, param: str, value: float, saturated: bool) -> dict:
        opt, safe = self.tissue.ranges(param)
        if saturated and not opt.contains(value):
            state = "saturated"
        elif opt.contains(value):
            state = "in_range"
        elif safe.contains(value):
            state = "correcting"
        else:
            state = "out_of_safe_range"
        return {"state": state, "error": round(self.tissue.target(param) - value, 4)}

    def _log(self, t: float, cmd: Actuators, reasons: dict):
        for k in ("heater", "gas", "buffer", "pump"):
            if k not in reasons:
                continue
            v = getattr(cmd, k)
            last_t, last_v = self._last_logged.get(k, (-1e9, None))
            if last_v is None or (abs(v - last_v) > 0.03 * max(abs(last_v), 1e-3) and t - last_t >= 10):
                self._last_logged[k] = (t, v)
                self.history.append({"t": round(t, 2), "actuator": k, "value": round(v, 4), "reason": reasons[k]})
                del self.history[:-500]
