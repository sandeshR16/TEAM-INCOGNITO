# Organ-on-Chip Intelligence Platform: backend

FastAPI + WebSockets, NumPy/SciPy simulation, scikit-learn AI, control engine, SQLAlchemy (PostgreSQL), PDF/CSV reports.

## Run
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload          # SQLite by default: ./organ_chip.db
# PostgreSQL + API:  docker compose up --build
pytest -q                               # 10 tests
```
Interactive API docs: http://localhost:8000/docs . If a `./frontend` folder exists it is served at `/`.
Env vars: `DATABASE_URL`, `TICK_HZ` (2), `SIM_SECONDS_PER_TICK` (2), `CORS_ORIGINS`, `FRONTEND_DIR`.

## Architecture (matches the deck)
| Module | File | What it does |
|---|---|---|
| Simulation engine | `simulation.py`, `tissues.py` | ODE model of pH, dissolved O2, temperature, flow; 7 scenarios + custom; tissue profiles (liver first) |
| AI engine | `ai.py` | Isolation Forest anomaly detection (8 features, debounced), Ridge AR forecaster (30 steps + confidence band), plain-language insights |
| Control engine | `control.py` | 4 PI loops (heater, gas, buffer, pump), forecast-aware, anti-windup, configurable safety limits, manual/auto, regulation history |
| Runtime | `runtime.py` | Tick loop, alert open/resolve tracking, batched DB writes, WebSocket broadcast |
| Experiment intelligence | `analytics.py` | Time-in-range, stability score, summaries, multi-experiment comparison |
| Reporting | `reports.py` | CSV and PDF (stats table, 4 graphs, alerts, interventions) |
| Persistence | `models.py`, `db.py` | experiments, readings, predictions, alerts, control_actions |

## Typical flow
1. `POST /api/experiments` `{"name":"Liver run 1","tissue":"liver","scenario":"normal","mode":"auto"}`
2. Connect `ws://localhost:8000/ws/live`: one JSON `frame` per tick (reading, status, anomaly, control, forecast, insights, open alerts, model performance).
3. Inject faults: `POST /api/simulation/scenario` `{"name":"oxygen_variation"}` (or WS `{"cmd":"scenario","name":"ph_variation"}`).
4. Virtual pump: `POST /api/control/actuators` `{"pump":90}` (switches to manual); `POST /api/control/mode` `{"mode":"auto"}`.
5. `POST /api/experiments/active/stop`, then `GET /api/experiments/compare?ids=1,2`, `/summary`, `/report.pdf`, `/report.csv`.

## Endpoints
`GET /api/health /tissues /scenarios /status /ai/insights /control/history` ·
`POST /api/experiments`, `/experiments/active/stop`, `/simulation/step?n=`, `/simulation/pause`, `/simulation/speed`, `/simulation/scenario`, `/control/mode`, `/control/actuators` ·
`PUT /api/control/limits` · `GET /api/experiments`, `/{id}`, `/{id}/readings|alerts|actions|predictions|summary|report.csv|report.pdf`, `/compare` · `DELETE /api/experiments/{id}` · `WS /ws/live`.

## Frontend snippet (existing JS/Three.js)
```js
const ws = new WebSocket(`ws://${location.host}/ws/live`);
ws.onmessage = e => { const m = JSON.parse(e.data); if (m.type === "frame") {
  const {ph, do: o2, temp, flow} = m.reading;   // drive gauges, Plotly traces and Three.js fluid speed/colour
  // m.status.ph == "optimal|warning|critical", m.anomaly.is_anomaly, m.forecast.ph.values, m.insights, m.control.actuators
}};
ws.send(JSON.stringify({cmd:"scenario", name:"oxygen_variation"}));
```

## Notes
- **Tissue numbers are indicative simulation defaults.** Replace targets/ranges in `app/tissues.py` with the literature values you cite (each profile carries a `source_note`).
- The plant model is a lumped first-order model calibrated so the nominal operating point sits on the tissue target; it is a simulation, not a validated physiological model.
- One experiment runs at a time (hackathon scope). Anomaly models are trained on simulated healthy runs at first use per tissue (~1 s).
