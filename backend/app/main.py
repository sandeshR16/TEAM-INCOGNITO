"""FastAPI application: REST + WebSocket API for the Organ-on-Chip Intelligence Platform."""
from __future__ import annotations
import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select, delete
from sqlalchemy.orm import Session as DB

from . import config, analytics, reports
from .db import init_db, get_db, SessionLocal
from .models import Experiment, Reading, Prediction, Alert, ControlAction
from .runtime import runtime
from .simulation import SCENARIOS, SCENARIO_DESCRIPTIONS
from .tissues import TISSUES, get_tissue


@asynccontextmanager
async def lifespan(app):
    init_db()
    runtime.loop = asyncio.get_running_loop()
    yield
    runtime.stop_session()


app = FastAPI(title="Organ-on-Chip Intelligence Platform", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ schemas
class StartExperiment(BaseModel):
    name: str = "Experiment"
    tissue: str = "liver"
    scenario: str = "normal"
    mode: str = Field("auto", pattern="^(auto|manual)$")
    seed: int | None = None
    autorun: bool = True


class ScenarioIn(BaseModel):
    name: str
    severity: float = Field(1.0, ge=0, le=1.5)
    onset_s: float = 20.0
    ramp_s: float = 60.0
    params: dict[str, float] = {}      # for 'custom': do_in_scale, ph_in_delta, ambient_delta, heater_eff, flow_eff, met_mult


class ActuatorsIn(BaseModel):
    pump: float | None = None
    heater: float | None = None
    gas: float | None = None
    buffer: float | None = None


class ModeIn(BaseModel):
    mode: str = Field(pattern="^(auto|manual)$")


class LimitsIn(BaseModel):
    limits: dict[str, tuple[float, float]]


def _active():
    if runtime.session is None:
        raise HTTPException(409, "No active experiment. POST /api/experiments first.")
    return runtime.session


def _exp(db: DB, exp_id: int) -> Experiment:
    e = db.get(Experiment, exp_id)
    if not e:
        raise HTTPException(404, "experiment not found")
    return e


def _exp_dict(e: Experiment):
    return {"id": e.id, "name": e.name, "tissue": e.tissue, "scenario": e.scenario, "mode": e.mode, "status": e.status,
            "created_at": e.created_at, "ended_at": e.ended_at, "summary": e.summary}


def _frames_df(db, exp_id):
    rows = db.execute(select(Reading).where(Reading.experiment_id == exp_id).order_by(Reading.t)).scalars().all()
    cols = ["t", "ph", "do", "temp", "flow", "pump", "heater", "gas", "buffer", "anomaly_score", "is_anomaly", "scenario"]
    return pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], columns=cols)


def _finalize(db: DB, e: Experiment):
    if runtime.session and runtime.session.exp.id == e.id:
        runtime.session.flush()
    df = _frames_df(db, e.id)
    alerts = db.execute(select(Alert).where(Alert.experiment_id == e.id)).scalars().all()
    actions = db.execute(select(ControlAction).where(ControlAction.experiment_id == e.id)).scalars().all()
    m = analytics.metrics(e, df, alerts, actions)
    return df, alerts, actions, m


# ------------------------------------------------------------------ meta
@app.get("/api/health")
def health():
    return {"status": "ok", "active_experiment": runtime.session.exp.id if runtime.session else None,
            "database": config.DATABASE_URL.split("://")[0]}


@app.get("/api/tissues")
def tissues():
    return {k: t.to_dict() for k, t in TISSUES.items()}


@app.get("/api/scenarios")
def scenarios():
    return [{"name": n, "description": SCENARIO_DESCRIPTIONS[n], "disturbance": SCENARIOS.get(n, {})}
            for n in [*SCENARIOS, "custom"]]


# ------------------------------------------------------------------ experiments
@app.post("/api/experiments", status_code=201)
def start_experiment(body: StartExperiment, db: DB = Depends(get_db)):
    try:
        get_tissue(body.tissue)
    except KeyError as ex:
        raise HTTPException(422, str(ex))
    if body.scenario != "custom" and body.scenario not in SCENARIOS:
        raise HTTPException(422, f"unknown scenario '{body.scenario}'")
    if runtime.session:                                  # finish the previous run first
        prev = db.get(Experiment, runtime.session.exp.id)
        runtime.stop_session()
        if prev and prev.status == "running":
            _close(db, prev)
    e = Experiment(name=body.name, tissue=body.tissue, scenario=body.scenario, mode=body.mode, seed=body.seed, config={})
    db.add(e); db.commit(); db.refresh(e)
    runtime.start(e, body.seed, autorun=body.autorun)
    return _exp_dict(e)


def _close(db: DB, e: Experiment):
    _, _, _, m = _finalize(db, e)
    e.status, e.ended_at = "stopped", datetime.now(timezone.utc)
    e.summary = {"metrics": m, "text": analytics.summarize(e, m)}
    db.commit()


@app.post("/api/experiments/active/stop")
def stop_experiment(db: DB = Depends(get_db)):
    s = _active()
    e = db.get(Experiment, s.exp.id)
    runtime.stop_session()
    _close(db, e)
    return _exp_dict(e)


@app.get("/api/experiments")
def list_experiments(db: DB = Depends(get_db), limit: int = 100):
    rows = db.execute(select(Experiment).order_by(Experiment.id.desc()).limit(limit)).scalars().all()
    return [_exp_dict(e) for e in rows]


@app.get("/api/experiments/compare")
def compare(ids: str = Query(..., description="comma-separated experiment ids, first is the baseline"), db: DB = Depends(get_db)):
    items = []
    for i in [int(x) for x in ids.split(",") if x.strip()]:
        e = _exp(db, i)
        items.append((e, _finalize(db, e)[3]))
    if len(items) < 2:
        raise HTTPException(422, "need at least two experiment ids")
    return analytics.compare(items)


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: int, db: DB = Depends(get_db)):
    e = _exp(db, exp_id)
    d = _exp_dict(e)
    d["metrics"] = _finalize(db, e)[3]
    return d


@app.delete("/api/experiments/{exp_id}", status_code=204)
def delete_experiment(exp_id: int, db: DB = Depends(get_db)):
    e = _exp(db, exp_id)
    if runtime.session and runtime.session.exp.id == exp_id:
        runtime.stop_session()
    for model in (Reading, Prediction, Alert, ControlAction):
        db.execute(delete(model).where(model.experiment_id == exp_id))
    db.delete(e); db.commit()


@app.get("/api/experiments/{exp_id}/readings")
def readings(exp_id: int, since: float = 0.0, limit: int = Query(2000, le=20000), db: DB = Depends(get_db)):
    _exp(db, exp_id)
    if runtime.session and runtime.session.exp.id == exp_id:
        runtime.session.flush()
    rows = db.execute(select(Reading).where(Reading.experiment_id == exp_id, Reading.t > since)
                      .order_by(Reading.t).limit(limit)).scalars().all()
    return [{c: getattr(r, c) for c in ("t", "ph", "do", "temp", "flow", "pump", "heater", "gas", "buffer",
                                          "anomaly_score", "is_anomaly", "scenario")} for r in rows]


@app.get("/api/experiments/{exp_id}/alerts")
def alerts(exp_id: int, db: DB = Depends(get_db)):
    _exp(db, exp_id)
    if runtime.session and runtime.session.exp.id == exp_id:
        runtime.session.flush()
    rows = db.execute(select(Alert).where(Alert.experiment_id == exp_id).order_by(Alert.t)).scalars().all()
    return [{"id": a.id, "t": a.t, "resolved_t": a.resolved_t, "severity": a.severity, "parameter": a.parameter,
             "source": a.source, "message": a.message} for a in rows]


@app.get("/api/experiments/{exp_id}/actions")
def actions(exp_id: int, db: DB = Depends(get_db)):
    _exp(db, exp_id)
    if runtime.session and runtime.session.exp.id == exp_id:
        runtime.session.flush()
    rows = db.execute(select(ControlAction).where(ControlAction.experiment_id == exp_id).order_by(ControlAction.t)).scalars().all()
    return [{"t": a.t, "actuator": a.actuator, "value": a.value, "reason": a.reason} for a in rows]


@app.get("/api/experiments/{exp_id}/predictions")
def predictions(exp_id: int, limit: int = 20, db: DB = Depends(get_db)):
    _exp(db, exp_id)
    if runtime.session and runtime.session.exp.id == exp_id:
        runtime.session.flush()
    rows = db.execute(select(Prediction).where(Prediction.experiment_id == exp_id).order_by(Prediction.t.desc()).limit(limit)).scalars().all()
    return [{"t": p.t, "forecast": p.forecast} for p in rows]


@app.get("/api/experiments/{exp_id}/summary")
def summary(exp_id: int, db: DB = Depends(get_db)):
    e = _exp(db, exp_id)
    m = _finalize(db, e)[3]
    return {"experiment": _exp_dict(e), "metrics": m, "text": analytics.summarize(e, m)}


@app.get("/api/experiments/{exp_id}/report.csv")
def report_csv(exp_id: int, db: DB = Depends(get_db)):
    e = _exp(db, exp_id)
    df = _finalize(db, e)[0]
    return Response(reports.readings_csv(df), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="experiment_{exp_id}.csv"'})


@app.get("/api/experiments/{exp_id}/report.pdf")
def report_pdf(exp_id: int, db: DB = Depends(get_db)):
    e = _exp(db, exp_id)
    df, al, ac, m = _finalize(db, e)
    pdf = reports.experiment_pdf(e, df, m, analytics.summarize(e, m), al, ac)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="experiment_{exp_id}.pdf"'})


# ------------------------------------------------------------------ live status / control
@app.get("/api/status")
def status():
    s = _active()
    return s.last_frame or {"experiment_id": s.exp.id, "message": "no ticks yet"}


@app.post("/api/simulation/step")
def step(n: int = Query(1, ge=1, le=5000)):
    """Advance the active experiment n ticks synchronously (testing / fast-forward)."""
    s = _active()
    frame = None
    for _ in range(n):
        frame = s.tick()
    return frame


@app.post("/api/simulation/pause")
def pause(paused: bool = True):
    _active(); runtime.paused = paused
    return {"paused": paused}


@app.post("/api/simulation/speed")
def speed(factor: float = Query(1.0, ge=0.1, le=20)):
    _active(); runtime.speed = factor
    return {"speed": factor}


@app.post("/api/simulation/scenario")
def set_scenario(body: ScenarioIn):
    s = _active()
    try:
        s.sim.set_scenario(body.name, body.params, body.severity, body.onset_s, body.ramp_s)
    except KeyError as ex:
        raise HTTPException(422, str(ex))
    return {"scenario": body.name, "severity": body.severity}


@app.post("/api/control/mode")
def control_mode(body: ModeIn):
    s = _active(); s.ctl.set_mode(body.mode)
    return {"mode": s.ctl.mode, "actuators": s.ctl.current.to_dict()}


@app.post("/api/control/actuators")
def control_actuators(body: ActuatorsIn):
    """Virtual pump / heater / gas / buffer adjustment. Switches to manual mode."""
    s = _active(); s.ctl.set_manual(**body.model_dump())
    return {"mode": s.ctl.mode, "actuators": s.ctl.manual.to_dict()}


@app.put("/api/control/limits")
def control_limits(body: LimitsIn):
    s = _active(); s.ctl.set_limits(body.limits)
    return {"limits": s.ctl.limits}


@app.get("/api/control/history")
def control_history():
    s = _active()
    return {"mode": s.ctl.mode, "limits": s.ctl.limits, "loops": s.ctl.status, "history": s.ctl.history[-100:]}


@app.get("/api/ai/insights")
def ai_insights():
    s = _active()
    if not s.last_frame:
        return {"insights": [], "model_performance": s.det.metrics}
    f = s.last_frame
    return {"insights": f["insights"], "anomaly": f["anomaly"], "forecast": f["forecast"], "model_performance": f["model_performance"]}


# ------------------------------------------------------------------ websocket
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    """Server pushes a 'frame' per tick. Client may send {"cmd": ...} for scenario/mode/actuators."""
    await ws.accept()
    runtime.clients.add(ws)
    try:
        if runtime.session and runtime.session.last_frame:
            import json
            await ws.send_text(json.dumps({"type": "frame", **runtime.session.last_frame}))
        while True:
            msg = await ws.receive_json()
            s = runtime.session
            if not s:
                await ws.send_json({"type": "error", "detail": "no active experiment"}); continue
            cmd = msg.get("cmd")
            try:
                if cmd == "scenario":
                    s.sim.set_scenario(msg["name"], msg.get("params"), msg.get("severity", 1.0))
                elif cmd == "mode":
                    s.ctl.set_mode(msg["mode"])
                elif cmd == "actuators":
                    s.ctl.set_manual(**{k: msg.get(k) for k in ("pump", "heater", "gas", "buffer")})
                elif cmd == "pause":
                    runtime.paused = bool(msg.get("paused", True))
                else:
                    await ws.send_json({"type": "error", "detail": f"unknown cmd {cmd}"}); continue
                await ws.send_json({"type": "ack", "cmd": cmd})
            except (KeyError, ValueError) as ex:
                await ws.send_json({"type": "error", "detail": str(ex)})
    except WebSocketDisconnect:
        pass
    finally:
        runtime.clients.discard(ws)


if os.path.isdir(config.FRONTEND_DIR):      # serve the existing JS / Three.js frontend alongside the API
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
