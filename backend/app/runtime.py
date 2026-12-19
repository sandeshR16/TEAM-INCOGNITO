"""Live runtime: owns the active experiment, runs the tick loop and fans frames out to WebSocket clients."""
from __future__ import annotations
import asyncio, json, threading
from collections import deque
from functools import lru_cache

from . import config
from .ai import AnomalyDetector, Forecaster, generate_insights
from .control import ControlEngine
from .db import SessionLocal
from .models import Experiment, Reading, Prediction, Alert, ControlAction
from .simulation import ChipSimulator, SCENARIOS
from .tissues import get_tissue, PARAMS

_db_lock = threading.Lock()


@lru_cache(maxsize=16)
def trained_detector_state(tissue_key: str):
    """Fit the anomaly model on simulated healthy runs (closed loop, several seeds)."""
    tissue = get_tissue(tissue_key)

    def baseline(seed, n=500):
        sim = ChipSimulator(tissue, seed=seed)
        ctl = ControlEngine(tissue, sim.nominal_actuators())
        act, run = sim.nominal_actuators(), []
        for _ in range(n):
            r = sim.step(config.SIM_SECONDS_PER_TICK, act)
            ctl.decide(r, None, config.SIM_SECONDS_PER_TICK, sim.t)
            act = ctl.current
            run.append(r)
        return run
    runs = [baseline(s) for s in (101, 102, 103)]
    det = AnomalyDetector(tissue)
    det.fit(runs, validation=baseline(999))
    return det.model, det.threshold, det.spread, det.metrics


class Session:
    """One running experiment."""

    def __init__(self, exp: Experiment, seed: int | None):
        self.exp = exp
        self.tissue = get_tissue(exp.tissue)
        self.sim = ChipSimulator(self.tissue, seed=seed)
        self.ctl = ControlEngine(self.tissue, self.sim.nominal_actuators())
        self.ctl.set_mode(exp.mode)
        self.sim.set_scenario(exp.scenario, **(exp.config.get("scenario_kwargs") or {}))
        self.det = AnomalyDetector(self.tissue)
        self.det.model, self.det.threshold, self.det.spread, self.det.metrics = trained_detector_state(exp.tissue)
        self.fc = Forecaster()
        self.history: deque = deque(maxlen=config.HISTORY_LEN)
        self.forecast: dict | None = None
        self.last_frame: dict | None = None
        self.n = 0
        self.open_alerts: dict[str, Alert] = {}
        self.pending = {"readings": [], "predictions": [], "alerts": [], "actions": [], "resolve": []}
        self.logged_actions = 0
        self.anomaly_count = 0

    # ---- one tick -----------------------------------------------------
    def tick(self) -> dict:
        dt = config.SIM_SECONDS_PER_TICK
        reading = self.sim.step(dt, self.ctl.current)
        self.fc.update_error(reading)
        self.history.append(reading)
        window = list(self.history)
        if self.n % 5 == 0:
            self.forecast = self.fc.forecast(window, dt) or self.forecast
            if self.forecast:
                self.pending["predictions"].append(Prediction(experiment_id=self.exp.id, t=reading["t"], forecast=self.forecast))
        anomaly = self.det.score(window)
        control = self.ctl.decide(reading, self.forecast, dt, reading["t"])
        status = {p: self._status(p, reading[p]) for p in PARAMS}
        self._alerts(reading, status, anomaly)
        for a in self.ctl.history[self.logged_actions:]:
            self.pending["actions"].append(ControlAction(experiment_id=self.exp.id, **a))
        self.logged_actions = len(self.ctl.history)
        self.anomaly_count += int(anomaly["is_anomaly"])
        insights = generate_insights(self.tissue, reading, self.forecast, anomaly, control)
        act = control["actuators"]
        self.pending["readings"].append(Reading(
            experiment_id=self.exp.id, t=reading["t"], ph=reading["ph"], do=reading["do"], temp=reading["temp"],
            flow=reading["flow"], pump=act["pump"], heater=act["heater"], gas=act["gas"], buffer=act["buffer"],
            anomaly_score=anomaly["score"], is_anomaly=anomaly["is_anomaly"], scenario=self.sim.scenario))
        self.n += 1
        self.last_frame = {
            "experiment_id": self.exp.id, "tissue": self.exp.tissue, "scenario": self.sim.scenario,
            "reading": reading, "status": status, "anomaly": anomaly, "control": control,
            "forecast": self.forecast, "insights": insights,
            "alerts_open": [{"id": a.id, "severity": a.severity, "parameter": a.parameter, "message": a.message}
                            for a in self.open_alerts.values()],
            "model_performance": {**self.det.metrics, "forecast_mae": self.fc.performance(),
                                  "anomaly_rate": round(self.anomaly_count / self.n, 4)},
        }
        if self.n % config.DB_FLUSH_EVERY == 0:
            self.flush()
        return self.last_frame

    def _status(self, p, v):
        opt, safe = self.tissue.ranges(p)
        return "optimal" if opt.contains(v) else ("warning" if safe.contains(v) else "critical")

    def _alerts(self, reading, status, anomaly):
        t = reading["t"]
        keys = {}
        for p in PARAMS:
            if status[p] != "optimal":
                keys[f"{p}:threshold"] = (status[p], p, "threshold",
                    f"{p} = {reading[p]:.2f} is {'outside the safe range' if status[p]=='critical' else 'outside the optimal band'}")
        if anomaly["is_anomaly"]:
            c = anomaly["contributor"] or "multi"
            keys[f"{c}:ai"] = ("warning", c, "ai", f"AI anomaly detected (confidence {anomaly['confidence']:.0%}), driver: {c}")
        for key, (sev, p, src, msg) in keys.items():
            cur = self.open_alerts.get(key)
            if cur is None or cur.severity != sev:
                if cur is not None:
                    cur.resolved_t = t
                    self.pending["resolve"].append(cur)
                al = Alert(experiment_id=self.exp.id, t=t, severity=sev, parameter=p, source=src, message=msg)
                self.open_alerts[key] = al
                self.pending["alerts"].append(al)
        for key in [k for k in self.open_alerts if k not in keys]:
            al = self.open_alerts.pop(key)
            al.resolved_t = t
            self.pending["resolve"].append(al)

    def flush(self):
        with _db_lock, SessionLocal() as db:
            p, self.pending = self.pending, {k: [] for k in self.pending}
            db.add_all(p["readings"] + p["predictions"] + p["alerts"] + p["actions"])
            for a in p["resolve"]:
                db.merge(a)
            db.commit()
            for a in p["alerts"]:
                db.refresh(a)


class Runtime:
    def __init__(self):
        self.session: Session | None = None
        self.clients: set = set()
        self.task = None                      # concurrent.futures.Future of the tick loop
        self.loop: asyncio.AbstractEventLoop | None = None   # set at app startup
        self.speed = 1.0
        self.paused = False

    def start(self, exp: Experiment, seed, autorun=True):
        self.stop_session()
        self.session = Session(exp, seed)
        self.paused = False
        if autorun and self.loop is not None:     # endpoints run in worker threads, so schedule on the server loop
            self.task = asyncio.run_coroutine_threadsafe(self._loop(), self.loop)

    def stop_session(self):
        if self.task:
            self.task.cancel()
            self.task = None
        s, self.session = self.session, None
        if s:
            s.flush()
        return s

    async def _loop(self):
        while self.session:
            if not self.paused:
                frame = self.session.tick()
                await self.broadcast(frame)
            await asyncio.sleep(1.0 / (config.TICK_HZ * max(self.speed, 0.1)))

    async def broadcast(self, frame):
        msg = json.dumps({"type": "frame", **frame})
        for ws in list(self.clients):
            try:
                await ws.send_text(msg)
            except Exception:
                self.clients.discard(ws)


runtime = Runtime()
