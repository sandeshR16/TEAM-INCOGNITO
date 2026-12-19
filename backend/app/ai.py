"""AI layer: Isolation-Forest anomaly detection, AR/Ridge forecasting, insight generation."""
from __future__ import annotations
from collections import deque
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge

from .tissues import Tissue, PARAMS

SLOPE_WIN = 10
SCALE = {"ph": 0.1, "do": 1.2, "temp": 0.5, "flow": 0.25}   # normalisation (fraction of target for flow)
LABEL = {"ph": "pH", "do": "dissolved oxygen", "temp": "temperature", "flow": "flow rate"}
UNIT = {"ph": "", "do": " mg/L", "temp": " C", "flow": " uL/min"}


def features(tissue: Tissue, window: list[dict]) -> np.ndarray:
    """Normalised value (z) and slope per parameter, 8 features."""
    cur = window[-1]
    old = window[-min(len(window), SLOPE_WIN)]
    dt = max(cur["t"] - old["t"], 1e-6)
    f = []
    for p in PARAMS:
        scale = SCALE[p] * (tissue.flow if p == "flow" else 1.0)
        f.append((cur[p] - tissue.target(p)) / scale)
        f.append((cur[p] - old[p]) / scale / dt * 60.0)   # per minute
    return np.array(f)


class AnomalyDetector:
    def __init__(self, tissue: Tissue):
        self.tissue = tissue
        self.model: IsolationForest | None = None
        self.threshold = 0.0
        self.spread = 0.1
        self.metrics: dict = {}
        self.recent: deque = deque(maxlen=5)

    def fit(self, baseline_runs: list[list[dict]], validation: list[dict] | None = None):
        X = []
        for run in baseline_runs:
            for i in range(SLOPE_WIN, len(run)):
                X.append(features(self.tissue, run[: i + 1]))
        X = np.array(X)
        self.model = IsolationForest(n_estimators=150, contamination=0.01, random_state=7).fit(X)
        s = self.model.score_samples(X)
        self.threshold = float(np.percentile(s, 0.5))
        self.spread = float(max(np.std(s), 1e-3))
        self.metrics = {"model": "IsolationForest", "training_samples": int(len(X)), "features": 8}
        if validation:
            Xv = np.array([features(self.tissue, validation[: i + 1]) for i in range(SLOPE_WIN, len(validation))])
            fpr = float(np.mean(self.model.score_samples(Xv) < self.threshold))
            self.metrics["baseline_false_positive_rate"] = round(fpr, 4)

    def score(self, window: list[dict]) -> dict:
        if self.model is None or len(window) < SLOPE_WIN + 1:
            return {"score": 0.0, "is_anomaly": False, "confidence": 0.0, "contributor": None, "raw_flag": False}
        x = features(self.tissue, window)
        raw = float(self.model.score_samples(x.reshape(1, -1))[0])
        flag = raw < self.threshold
        self.recent.append(flag)
        sustained = sum(self.recent) >= 3          # 3 of last 5 -> debounced anomaly
        z = {p: abs(x[2 * i]) for i, p in enumerate(PARAMS)}
        contributor = max(z, key=z.get)
        conf = float(np.clip((self.threshold - raw) / (3 * self.spread) + 0.5, 0, 1)) if flag else \
               float(np.clip(0.5 - (raw - self.threshold) / (3 * self.spread), 0, 0.5))
        return {"score": round(raw, 4), "is_anomaly": bool(sustained), "raw_flag": bool(flag),
                "confidence": round(conf, 3), "contributor": contributor if flag or sustained else None,
                "z": {p: round(float(v), 2) for p, v in z.items()}}


class Forecaster:
    """Per-parameter autoregressive Ridge model refit on a rolling window, recursive multi-step forecast."""
    LAGS = 8

    def __init__(self, horizon: int = 30):
        self.horizon = horizon
        self.mae: dict[str, deque] = {p: deque(maxlen=200) for p in PARAMS}
        self._last_pred: dict[str, float] = {}

    def update_error(self, reading: dict):
        for p, pred in self._last_pred.items():
            self.mae[p].append(abs(reading[p] - pred))

    def forecast(self, history: list[dict], dt: float) -> dict:
        out = {}
        for p in PARAMS:
            y = np.array([r[p] for r in history[-150:]], dtype=float)
            if len(y) < 40:
                continue
            mu, sd = y.mean(), y.std() + 1e-9
            yn = (y - mu) / sd
            X = np.array([yn[i:i + self.LAGS] for i in range(len(yn) - self.LAGS)])
            tgt = yn[self.LAGS:]
            m = Ridge(alpha=1.0).fit(X, tgt)
            resid = float(np.std(tgt - m.predict(X)) * sd)
            buf = list(yn[-self.LAGS:])
            vals = []
            for _ in range(self.horizon):
                nxt = float(m.predict(np.array(buf[-self.LAGS:]).reshape(1, -1))[0])
                buf.append(nxt)
                vals.append(nxt * sd + mu)
            h = np.arange(1, self.horizon + 1)
            band = (1.96 * resid * np.sqrt(h)).tolist()
            out[p] = {"values": [round(v, 4) for v in vals], "band": [round(b, 4) for b in band],
                      "step_s": dt, "horizon_s": round(dt * self.horizon, 1)}
            self._last_pred[p] = vals[0]
        return out

    def performance(self) -> dict:
        return {p: round(float(np.mean(v)), 4) for p, v in self.mae.items() if v}


def generate_insights(tissue: Tissue, reading: dict, forecast: dict | None, anomaly: dict, control: dict) -> list[dict]:
    """Plain-language insights from current state, forecast and control status."""
    ins: list[dict] = []
    for p in PARAMS:
        opt, safe = tissue.ranges(p)
        v = reading[p]
        if not safe.contains(v):
            ins.append({"severity": "critical", "parameter": p,
                        "text": f"{LABEL[p].capitalize()} {v:.2f}{UNIT[p]} is outside the safe range "
                                f"({safe.lo:.2f}-{safe.hi:.2f}). Tissue viability is at risk."})
        elif not opt.contains(v):
            ins.append({"severity": "warning", "parameter": p,
                        "text": f"{LABEL[p].capitalize()} {v:.2f}{UNIT[p]} left the optimal band "
                                f"({opt.lo:.2f}-{opt.hi:.2f}); controller is correcting."})
        if forecast and p in forecast and forecast[p]["values"]:
            fv = forecast[p]["values"][-1]
            if opt.contains(v) and not safe.contains(fv):
                ins.append({"severity": "warning", "parameter": p,
                            "text": f"Forecast: {LABEL[p]} may reach {fv:.2f}{UNIT[p]} within "
                                    f"{forecast[p]['horizon_s']:.0f} s (outside safe range)."})
    if anomaly.get("is_anomaly"):
        c = anomaly.get("contributor")
        ins.append({"severity": "warning", "parameter": c,
                    "text": f"Isolation Forest flags an unusual pattern (confidence {anomaly['confidence']:.0%}), "
                            f"mainly driven by {LABEL.get(c, 'multiple parameters')}."})
    sat = [k for k, v in control.get("loops", {}).items() if v["state"] in ("saturated", "out_of_safe_range")]
    if sat:
        ins.append({"severity": "critical", "parameter": sat[0],
                    "text": "Control loop(s) " + ", ".join(sat) + " cannot restore the target - consider manual intervention."})
    if not ins:
        ins.append({"severity": "info", "parameter": None, "text": "All parameters are inside their optimal bands."})
    return ins
