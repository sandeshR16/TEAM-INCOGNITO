"""Physics-based (first-order ODE) simulation of the organ-on-chip microenvironment.

State: pH, dissolved oxygen (mg/L), temperature (C), flow (uL/min).
Actuators: pump (uL/min), heater (0-1), gas (0-1, oxygen supply), buffer (0-1, pH dosing).
Scenarios inject physical disturbances (oxygen supply loss, acidic inlet, heater fault, blockage...).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict, field
import numpy as np

from .tissues import Tissue, CHIP_VOLUME_UL, DO_SAT, INLET_PH_BASE, AMBIENT_C, NOMINAL_GAS

HEATER_GAIN = 0.2      # C/s at full power
THERMAL_TAU = 120.0    # s
FLOW_TAU = 10.0        # s, pump response
NOISE = {"ph": 0.01, "do": 0.05, "temp": 0.05, "flow": 0.5}


@dataclass
class Actuators:
    pump: float
    heater: float
    gas: float
    buffer: float

    def clipped(self, tissue: Tissue) -> "Actuators":
        return Actuators(
            pump=float(np.clip(self.pump, 5.0, tissue.flow * 2.5)),
            heater=float(np.clip(self.heater, 0.0, 1.0)),
            gas=float(np.clip(self.gas, 0.0, 1.0)),
            buffer=float(np.clip(self.buffer, 0.0, 1.0)),
        )

    def to_dict(self):
        return {k: round(v, 4) for k, v in asdict(self).items()}


@dataclass
class Disturbance:
    do_in_scale: float = 1.0     # multiplies oxygen supply
    ph_in_delta: float = 0.0     # shifts inlet pH
    ambient_delta: float = 0.0   # C
    heater_eff: float = 1.0      # heater fault (>1 over-heating, <1 weak)
    flow_eff: float = 1.0        # <1 = blockage
    met_mult: float = 1.0        # metabolic surge


# scenario name -> disturbance at full severity
SCENARIOS: dict[str, dict] = {
    "normal": {},
    "oxygen_variation": {"do_in_scale": 0.6},
    "ph_variation": {"ph_in_delta": -0.45},
    "temperature_spike": {"heater_eff": 2.0, "ambient_delta": 6.0},
    "flow_disturbance": {"flow_eff": 0.45},
    "metabolic_surge": {"met_mult": 2.0},
    "multi_fault": {"do_in_scale": 0.5, "ph_in_delta": -0.3, "flow_eff": 0.55},
}
SCENARIO_DESCRIPTIONS = {
    "normal": "Healthy steady operation.",
    "oxygen_variation": "Oxygen supply drops (gas line / medium oxygenation issue).",
    "ph_variation": "Inlet medium becomes acidic.",
    "temperature_spike": "Heater plate fault plus warm environment.",
    "flow_disturbance": "Partial microchannel blockage reduces delivered flow.",
    "metabolic_surge": "Cells double their metabolic rate (oxygen use and acid output).",
    "multi_fault": "Oxygen loss, acidic inlet and partial blockage together.",
    "custom": "User-defined disturbance parameters.",
}


class ChipSimulator:
    def __init__(self, tissue: Tissue, seed: int | None = None, noise: bool = True):
        self.tissue = tissue
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.scenario = "normal"
        self.custom: dict = {}
        self.onset = 20.0       # s before disturbance starts
        self.ramp = 60.0        # s to reach full severity
        self.severity = 1.0
        self.scenario_start = 0.0
        self.reset()

    # ---- lifecycle -------------------------------------------------
    def reset(self):
        t = self.tissue
        self.t = 0.0
        self.ph, self.do, self.temp, self.flow = t.ph, t.do, t.temp, t.flow
        self.scenario_start = 0.0

    def nominal_actuators(self) -> Actuators:
        t = self.tissue
        k = t.k_nominal
        heater = ((t.temp - AMBIENT_C) / THERMAL_TAU + 0.3 * k * (t.temp - (AMBIENT_C + 3))) / HEATER_GAIN
        return Actuators(pump=t.flow, heater=heater, gas=NOMINAL_GAS, buffer=0.5)

    def set_scenario(self, name: str, params: dict | None = None, severity: float = 1.0,
                     onset: float = 20.0, ramp: float = 60.0):
        if name != "custom" and name not in SCENARIOS:
            raise KeyError(f"unknown scenario '{name}'")
        self.scenario, self.custom = name, dict(params or {})
        self.severity, self.onset, self.ramp = severity, onset, ramp
        self.scenario_start = self.t

    # ---- disturbance model ----------------------------------------
    def disturbance(self) -> Disturbance:
        full = self.custom if self.scenario == "custom" else SCENARIOS[self.scenario]
        if not full:
            return Disturbance()
        since = self.t - self.scenario_start - self.onset
        a = 0.0 if since <= 0 else min(1.0, since / max(self.ramp, 1e-6))
        a *= self.severity
        d = Disturbance()
        for key, target in full.items():
            if not hasattr(d, key):
                continue
            base = getattr(d, key)
            setattr(d, key, base + (target - base) * a)
        return d

    # ---- dynamics --------------------------------------------------
    def step(self, dt: float, act: Actuators) -> dict:
        t = self.tissue
        act = act.clipped(t)
        n = max(1, int(math.ceil(dt / 1.0)))
        h = dt / n
        for _ in range(n):
            d = self.disturbance()
            flow_target = act.pump * d.flow_eff
            self.flow += (flow_target - self.flow) * (1 - math.exp(-h / FLOW_TAU))
            k = self.flow / 60.0 / CHIP_VOLUME_UL
            do_in = act.gas * DO_SAT * d.do_in_scale
            our = t.our * d.met_mult * 2 ** ((self.temp - 37.0) / 10.0)
            crit = 0.6 * t.do
            hypoxia = max(0.0, (crit - self.do) / crit)
            acid = t.acid * d.met_mult * (1 + 4 * hypoxia)
            ph_in = INLET_PH_BASE + 0.5 * (act.buffer - 0.5) + d.ph_in_delta
            t_in = AMBIENT_C + d.ambient_delta + 3
            amb = AMBIENT_C + d.ambient_delta

            self.do = max(0.0, self.do + (k * (do_in - self.do) - our) * h)
            self.ph = float(np.clip(self.ph + (k * (ph_in - self.ph) - acid) * h, 5.5, 8.5))
            self.temp += (HEATER_GAIN * act.heater * d.heater_eff - (self.temp - amb) / THERMAL_TAU
                          - 0.3 * k * (self.temp - t_in)) * h
            self.t += h
        return self.read()

    def read(self) -> dict:
        """Noisy sensor readings of the current true state."""
        s = {"ph": self.ph, "do": self.do, "temp": self.temp, "flow": self.flow}
        if self.noise:
            s = {p: v + self.rng.normal(0, NOISE[p]) for p, v in s.items()}
        s["do"] = max(0.0, s["do"])
        return {"t": round(self.t, 3), **{p: round(v, 4) for p, v in s.items()}}
