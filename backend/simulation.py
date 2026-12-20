"""
Pure-Python headless simulation of the organ-on-chip model.
Mirrors the JavaScript physics in Virtual Organ-on-Chip.html so the
backend can run scenario comparisons and store results without a browser.

All readings are simulated. Nothing here is measured from a real chip.
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Physical constants (match the HTML model)
# ---------------------------------------------------------------------------
DT = 0.25           # simulation step (s)
KK = 4e-4           # first-order medium-exchange coefficient
PROD = 1e-3         # acid production coefficient
CONS_GENERIC = 0.008  # generic-tissue O2 consumption
CONS_LIVER = 0.084    # liver O2 consumption
PHIN = 7.45         # pH of incoming medium
MU = 0.78e-3        # dynamic viscosity (Pa·s)
MG = 0.042          # mg/L of dissolved O2 per mmHg at 37 °C

# Channel geometry (mm)
TOP_W, TOP_H, TOP_L = 1.0, 0.3, 12.0
BOT_W, BOT_H, BOT_L = 0.5, 0.3, 12.0

# Parallel-plate conductance (arbitrary units)
_G1 = 1.0 / (1.0 / (TOP_W * TOP_H ** 3))
_G2 = 1.0 / (1.0 / (BOT_W * BOT_H ** 3))
_G0 = _G1 + _G2


# ---------------------------------------------------------------------------
# Tissue presets
# ---------------------------------------------------------------------------
@dataclass
class TissueParams:
    id: str
    name: str
    liver: bool
    cons: float
    o2_supply: float
    do_target: float
    warn_lo: float
    warn_hi: float
    crit: float
    ctl_lo: float
    ctl_sc: float
    ctl_hi: float
    ctl_hi_sc: float
    viab_k: float
    t_clock: int        # simulated minutes per real second
    s_lo: float
    s_sc: float
    s_hi: float
    s_hi_sc: float


TISSUES: Dict[str, TissueParams] = {
    "liver": TissueParams(
        id="liver", name="Liver (human hepatocytes)", liver=True,
        cons=CONS_LIVER, o2_supply=6.3, do_target=2.1,
        warn_lo=1.05, warn_hi=3.15, crit=0.84,
        ctl_lo=1.3, ctl_sc=0.3, ctl_hi=3.4, ctl_hi_sc=0.3,
        viab_k=0.0012, t_clock=5,
        s_lo=1.26, s_sc=1.0, s_hi=4.2, s_hi_sc=2.0,
    ),
    "generic": TissueParams(
        id="generic", name="Generic tissue", liver=False,
        cons=CONS_GENERIC, o2_supply=6.9, do_target=6.5,
        warn_lo=5.5, warn_hi=8.2, crit=4.5,
        ctl_lo=5.8, ctl_sc=0.6, ctl_hi=7.8, ctl_hi_sc=0.6,
        viab_k=0.004, t_clock=1,
        s_lo=6.0, s_sc=3.0, s_hi=8.2, s_hi_sc=2.0,
    ),
}


# ---------------------------------------------------------------------------
# Hydraulics helpers
# ---------------------------------------------------------------------------
def _hyd(occl: float) -> Tuple[float, float]:
    """Return (resistance_ratio, top_channel_fraction) for a given occlusion 0–1."""
    g1 = _G1 * (1 - occl) ** 3
    gt = g1 + _G2
    return _G0 / gt, g1 / gt


# ---------------------------------------------------------------------------
# Simulation state
# ---------------------------------------------------------------------------
@dataclass
class SimState:
    t: float = 0.0
    cmd: float = 50.0
    q: float = 50.0
    T: float = 37.0
    pH: float = 7.40
    DO: float = 2.1
    occl: float = 0.0
    bub: bool = False
    bub_s: float = 0.0
    P: float = 1.65
    Rn: float = 1.0
    f1: float = _G1 / _G0
    v1: float = 0.0
    v2: float = 0.0
    viab: float = 1.0
    stress: float = 0.0
    meta: float = 1.0

    # history buffers (kept at ≤ 700 samples)
    h_t: List[float] = field(default_factory=list)
    h_q: List[float] = field(default_factory=list)
    h_T: List[float] = field(default_factory=list)
    h_pH: List[float] = field(default_factory=list)
    h_DO: List[float] = field(default_factory=list)
    h_P: List[float] = field(default_factory=list)


@dataclass
class SimParams:
    base: float = 50.0
    load: float = 1.0
    acid: float = 1.0
    o2: float = 6.3
    occl: float = 0.0        # 0–100 (percent)
    heat: float = 0.0
    bubble: bool = False


@dataclass
class SimStats:
    n: int = 0
    ok: int = 0
    alerts: int = 0
    first_alert: Optional[float] = None
    min_viab: float = 1.0
    worst_ph: float = 7.4


# ---------------------------------------------------------------------------
# Core simulation class
# ---------------------------------------------------------------------------
class Simulation:
    """
    Headless organ-on-chip simulation.

    Usage::

        sim = Simulation(tissue="liver")
        sim.warm(60)                        # 60 s healthy warm-up
        sim.params.acid = 5.0              # apply a lactate-surge scenario
        for _ in range(180):
            sim.advance(1.0)               # advance 1 simulated second
        print(sim.stats.ok / sim.stats.n)  # fraction of time in range
    """

    def __init__(
        self,
        tissue: str = "liver",
        params: Optional[SimParams] = None,
        ai: bool = True,
        seed: Optional[int] = None,
    ):
        self.ti = TISSUES.get(tissue, TISSUES["liver"])
        self.params = params or SimParams(o2=self.ti.o2_supply, base=50)
        self.ai = ai
        self._rng = random.Random(seed)
        self._acc = 0.0
        self._next_sample = 1.0
        self._t0 = 0.0

        self.state = SimState(DO=self.ti.do_target, cmd=self.params.base, q=self.params.base)
        self.stats = SimStats()

        # simple rule-based alert levels per channel
        self._levels: Dict[str, int] = {c: 0 for c in ("q", "T", "pH", "DO", "P")}
        self._level_up: Dict[str, int] = {c: 0 for c in self._levels}

        # PI controller state
        self._I = 0.0

        # smoothed readings for analysis
        self._F: Dict[str, float] = {"q": 50.0, "T": 37.0, "pH": 7.4, "DO": self.ti.do_target, "P": 1.65}
        self._ratios: List[float] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def warm(self, seconds: float) -> None:
        """Run healthy conditions for `seconds`, then reset stats and t0."""
        self._run(seconds)
        self._t0 = self.state.t
        self._next_sample = math.floor(self.state.t) + 1.0
        self.stats = SimStats()
        self._levels = {c: 0 for c in self._levels}
        self._I = 0.0

    def advance(self, seconds: float) -> None:
        """Advance the simulation by `seconds` of real (simulated) time."""
        self._acc += seconds
        while self._acc >= DT:
            self._tick(DT)
            self._acc -= DT

    def readings(self) -> Dict[str, float]:
        """Return the latest noisy sensor readings (same as what the UI shows)."""
        g = self._rng.gauss
        S = self.state
        return {
            "flow": max(0.0, S.q + g(0, 0.8)),
            "temperature": S.T + g(0, 0.05),
            "ph": S.pH + g(0, 0.007),
            "dissolved_o2": S.DO + g(0, 0.04),
            "pressure": max(0.0, S.P + g(0, 0.04)),
            "pump_command": S.cmd,
            "viability": S.viab,
            "stress": S.stress,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _run(self, seconds: float) -> None:
        n = round(seconds / DT)
        for _ in range(n):
            self._tick(DT)

    def _tick(self, dt: float) -> None:
        S = self.state
        P = self.params
        ti = self.ti

        # --- occlusion lag ---
        S.occl += (P.occl / 100.0 - S.occl) * min(1.0, dt * 0.15)
        Rn, f1 = _hyd(S.occl)
        S.Rn = Rn
        S.f1 = f1

        # --- bubbles ---
        if P.bubble and not S.bub and self._rng.random() < dt / 14.0:
            S.bub = True
            S.bub_s = 0.0
        if S.bub:
            S.bub_s += max(S.cmd * S.f1, 6.0) / 60.0 / TOP_H / TOP_L * dt
            if S.bub_s >= 1.0:
                S.bub = False
                S.bub_s = 0.0
        bf = 0.1 if S.bub else 1.0

        # --- flow ---
        q_tgt = S.cmd / (1.0 + 0.6 * (S.Rn - 1.0)) * bf
        S.q += (q_tgt - S.q) * min(1.0, dt)

        # --- temperature ---
        S.T += ((37.0 + P.heat - 0.012 * (S.q - 50.0)) - S.T) * min(1.0, dt / 20.0)
        S.meta = P.load * math.pow(2.0, (S.T - 37.0) / 10.0)

        # --- pH ---
        S.pH += (-PROD * P.acid * S.meta + KK * S.q * (PHIN - S.pH)) * dt
        S.pH = max(6.4, min(7.9, S.pH))

        # --- dissolved oxygen ---
        S.DO += (KK * S.q * (P.o2 - S.DO) - ti.cons * S.meta) * dt
        S.DO = max(0.2, min(10.0, S.DO))

        # --- pressure ---
        S.P = 0.4 + 0.025 * S.cmd * S.Rn + (1.0 if S.bub else 0.0)

        # --- velocities ---
        Q1 = S.q * S.f1
        S.v1 = Q1 / 60.0 / (TOP_W * TOP_H)
        S.v2 = (S.q - Q1) / 60.0 / (BOT_W * BOT_H)

        S.t += dt

        # --- sample at 1 Hz ---
        if S.t >= self._next_sample - 1e-9:
            self._sample()
            self._next_sample += 1.0

    def _stress_now(self) -> float:
        S = self.state
        ti = self.ti
        s_ph = abs(S.pH - 7.4) / 0.3
        s_o = max(0.0, ti.s_lo - S.DO) / ti.s_sc
        s_t = abs(S.T - 37.0) / 3.0
        s_x = max(0.0, S.DO - ti.s_hi) / ti.s_hi_sc
        return min(1.0, math.sqrt(s_ph ** 2 + s_o ** 2 + s_t ** 2 + s_x ** 2))

    def _sample(self) -> None:
        S = self.state
        P = self.params
        ti = self.ti

        stress = self._stress_now()
        S.stress = stress
        if stress > 0.5:
            S.viab = max(0.0, S.viab - ti.viab_k * (stress - 0.5) / 0.5)
        elif stress < 0.3:
            S.viab = min(1.0, S.viab + 0.002)

        # update smoothed readings
        F = self._F
        for k, v in (("q", S.q), ("T", S.T), ("pH", S.pH), ("DO", S.DO), ("P", S.P)):
            F[k] += 0.35 * (v - F[k])

        r = S.q / max(1.0, S.cmd)
        self._ratios.append(r)
        if len(self._ratios) > 12:
            self._ratios.pop(0)

        # rule-based alerts
        def _lv_T(v: float) -> int:
            d = abs(v - 37.0)
            return 2 if d > 2 else (1 if d > 1 else 0)

        def _lv_pH(v: float) -> int:
            return 2 if v < 7.2 or v > 7.6 else (1 if v < 7.3 or v > 7.5 else 0)

        def _lv_DO(v: float) -> int:
            return 2 if v < ti.crit else (1 if v < ti.warn_lo or v > ti.warn_hi else 0)

        def _lv_P(v: float) -> int:
            return 2 if v > 7 else (1 if v > 5 else 0)

        for key, lv in (("T", _lv_T(F["T"])), ("pH", _lv_pH(F["pH"])),
                        ("DO", _lv_DO(F["DO"])), ("P", _lv_P(F["P"]))):
            prev = self._levels[key]
            if lv > prev:
                self._level_up[key] = self._level_up.get(key, 0) + 1
                if self._level_up[key] >= 2:
                    self._levels[key] = lv
                    self._level_up[key] = 0
                    self.stats.alerts += 1
                    if self.stats.first_alert is None:
                        self.stats.first_alert = S.t - self._t0
            else:
                self._level_up[key] = 0
                self._levels[key] = lv

        ok = all(v == 0 for v in self._levels.values())
        self.stats.n += 1
        if ok:
            self.stats.ok += 1
        self.stats.min_viab = min(self.stats.min_viab, S.viab)
        if abs(S.pH - 7.4) > abs(self.stats.worst_ph - 7.4):
            self.stats.worst_ph = S.pH

        # AI / PI controller
        if self.ai:
            self._control()
        else:
            S.cmd = P.base

        # keep history buffers bounded
        for attr, val in (
            ("h_t", S.t), ("h_q", S.q), ("h_T", S.T),
            ("h_pH", S.pH), ("h_DO", S.DO), ("h_P", S.P),
        ):
            lst = getattr(S, attr)
            lst.append(val)
            if len(lst) > 700:
                lst.pop(0)

    def _control(self) -> None:
        S = self.state
        P = self.params
        ti = self.ti
        F = self._F

        e_ph = max(0.0, (7.36 - F["pH"]) / 0.06)
        e_do = max(0.0, (ti.ctl_lo - F["DO"]) / ti.ctl_sc)
        e = max(e_ph, e_do)
        e_hi = max(
            (F["pH"] - 7.48) / 0.05,
            (F["DO"] - ti.ctl_hi) / ti.ctl_hi_sc,
            0.0,
        )

        if e > 0.0:
            self._I = min(100.0, self._I + 5.0 * e)
        else:
            self._I *= 0.96

        want = P.base + 40.0 * e + self._I
        if e == 0.0 and e_hi > 0.0:
            want = P.base - 50.0 * min(e_hi, 1.5)
            self._I = 0.0

        if F["P"] > 4.9:
            want = min(want, S.cmd * 0.95)

        want = max(8.0, min(140.0, want))
        S.cmd += max(-10.0, min(10.0, want - S.cmd))
        S.cmd = max(8.0, min(140.0, S.cmd))
