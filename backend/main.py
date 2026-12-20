"""
FastAPI backend for the Virtual Organ-on-Chip project.

Endpoints
---------
GET  /health                      — liveness check
GET  /tissues                     — list available tissue types
POST /experiments                 — create a new experiment record
GET  /experiments                 — list all experiments
GET  /experiments/{id}            — fetch one experiment
POST /experiments/{id}/readings   — append sensor readings to an experiment
GET  /experiments/{id}/readings   — fetch all readings for an experiment
POST /simulate                    — run a headless simulation and return summary stats
POST /ai/anomaly                  — score a feature vector with the Isolation Forest
POST /ai/classify                 — classify a feature vector with the Random Forest

Run with:
    uvicorn main:app --reload
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database import get_db, init_db
from models import Experiment as ExperimentModel, SensorReading as ReadingModel
from simulation import Simulation, SimParams, TISSUES
from ai_model import ModelCache, extract_features

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Virtual Organ-on-Chip API",
    version="1.0.0",
    description="Backend for the microfluidic simulation with ML monitoring.",
)

# Allow the Vite dev server and the standalone HTML page to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite default
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "*",                       # widen for local dev; restrict in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class ExperimentCreate(BaseModel):
    name: str
    tissue: str = "liver"
    scenario: str = "normal"
    ai_on: bool = True


class ExperimentOut(BaseModel):
    id: int
    name: str
    tissue: str
    scenario: str
    ai_on: bool
    duration_s: int
    time_in_range: float
    min_viability: float
    worst_ph: float
    alert_count: int
    first_alert_s: Optional[float]

    class Config:
        from_attributes = True


class ExperimentUpdate(BaseModel):
    duration_s: Optional[int] = None
    time_in_range: Optional[float] = None
    min_viability: Optional[float] = None
    worst_ph: Optional[float] = None
    alert_count: Optional[int] = None
    first_alert_s: Optional[float] = None


class ReadingCreate(BaseModel):
    sim_time_s: float
    flow_ul_min: Optional[float] = None
    temperature_c: Optional[float] = None
    ph: Optional[float] = None
    dissolved_o2_mg_l: Optional[float] = None
    pressure_kpa: Optional[float] = None
    pump_command: Optional[float] = None
    viability: Optional[float] = None
    stress: Optional[float] = None


class ReadingOut(ReadingCreate):
    id: int
    experiment_id: int

    class Config:
        from_attributes = True


class SimulateRequest(BaseModel):
    tissue: str = "liver"
    scenario: str = "normal"
    ai_on: bool = True
    duration_s: int = Field(default=180, ge=10, le=600)
    base_flow: float = Field(default=50.0, ge=10.0, le=120.0)
    load: float = Field(default=1.0, ge=0.5, le=5.0)
    acid: float = Field(default=1.0, ge=1.0, le=6.0)
    o2: Optional[float] = None
    occl: float = Field(default=0.0, ge=0.0, le=85.0)
    heat: float = Field(default=0.0, ge=-5.0, le=6.0)
    bubble: bool = False


class SimulateResult(BaseModel):
    duration_s: int
    time_in_range: float
    min_viability: float
    worst_ph: float
    alert_count: int
    first_alert_s: Optional[float]


class AnomalyRequest(BaseModel):
    features: List[float] = Field(..., min_items=10, max_items=10)
    tissue: str = "liver"


class AnomalyResult(BaseModel):
    score: float
    is_anomaly: bool
    threshold: float


class ClassifyRequest(BaseModel):
    features: List[float] = Field(..., min_items=10, max_items=10)
    tissue: str = "liver"


class ClassifyResult(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]


# ---------------------------------------------------------------------------
# Routes — health and metadata
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/tissues")
def tissues() -> List[Dict[str, Any]]:
    return [
        {"id": t.id, "name": t.name, "liver": t.liver}
        for t in TISSUES.values()
    ]


# ---------------------------------------------------------------------------
# Routes — experiments
# ---------------------------------------------------------------------------
@app.post("/experiments", response_model=ExperimentOut, status_code=201)
def create_experiment(body: ExperimentCreate, db: Session = Depends(get_db)) -> ExperimentModel:
    if body.tissue not in TISSUES:
        raise HTTPException(status_code=422, detail=f"Unknown tissue '{body.tissue}'. Choose from: {list(TISSUES)}")
    exp = ExperimentModel(**body.model_dump())
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return exp


@app.get("/experiments", response_model=List[ExperimentOut])
def list_experiments(db: Session = Depends(get_db)) -> List[ExperimentModel]:
    return db.query(ExperimentModel).order_by(ExperimentModel.id.desc()).all()


@app.get("/experiments/{experiment_id}", response_model=ExperimentOut)
def get_experiment(experiment_id: int, db: Session = Depends(get_db)) -> ExperimentModel:
    exp = db.get(ExperimentModel, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return exp


@app.patch("/experiments/{experiment_id}", response_model=ExperimentOut)
def update_experiment(
    experiment_id: int, body: ExperimentUpdate, db: Session = Depends(get_db)
) -> ExperimentModel:
    exp = db.get(ExperimentModel, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    for field, value in body.model_dump(exclude_none=True).items():
        setattr(exp, field, value)
    db.commit()
    db.refresh(exp)
    return exp


# ---------------------------------------------------------------------------
# Routes — sensor readings
# ---------------------------------------------------------------------------
@app.post("/experiments/{experiment_id}/readings", response_model=ReadingOut, status_code=201)
def add_reading(
    experiment_id: int, body: ReadingCreate, db: Session = Depends(get_db)
) -> ReadingModel:
    if db.get(ExperimentModel, experiment_id) is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    reading = ReadingModel(experiment_id=experiment_id, **body.model_dump())
    db.add(reading)
    db.commit()
    db.refresh(reading)
    return reading


@app.get("/experiments/{experiment_id}/readings", response_model=List[ReadingOut])
def get_readings(experiment_id: int, db: Session = Depends(get_db)) -> List[ReadingModel]:
    if db.get(ExperimentModel, experiment_id) is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return (
        db.query(ReadingModel)
        .filter(ReadingModel.experiment_id == experiment_id)
        .order_by(ReadingModel.sim_time_s)
        .all()
    )


# ---------------------------------------------------------------------------
# Routes — headless simulation
# ---------------------------------------------------------------------------
_SCENARIO_PARAMS: Dict[str, Dict[str, Any]] = {
    "normal":     {},
    "lactate":    {"acid": 5.0},
    "overgrowth": {"load": 4.5},
    "o2drop":     {"o2": 5.7},
    "o2high":     {"o2": 9.0},
    "occlusion":  {"occl": 65.0},
    "heater":     {"heat": 4.0},
    "bubbles":    {"bubble": True},
}


@app.post("/simulate", response_model=SimulateResult)
def simulate(body: SimulateRequest) -> SimulateResult:
    if body.tissue not in TISSUES:
        raise HTTPException(status_code=422, detail=f"Unknown tissue '{body.tissue}'")
    if body.scenario not in _SCENARIO_PARAMS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown scenario '{body.scenario}'. Choose from: {list(_SCENARIO_PARAMS)}",
        )

    ti = TISSUES[body.tissue]
    p = SimParams(
        base=body.base_flow,
        load=body.load,
        acid=body.acid,
        o2=body.o2 if body.o2 is not None else ti.o2_supply,
        occl=body.occl,
        heat=body.heat,
        bubble=body.bubble,
    )
    sim = Simulation(tissue=body.tissue, params=p, ai=body.ai_on)
    sim.warm(60)

    # Apply scenario overrides on top of the user-supplied params.
    for k, v in _SCENARIO_PARAMS[body.scenario].items():
        setattr(sim.params, k, v)

    sim.advance(float(body.duration_s))

    st = sim.stats
    return SimulateResult(
        duration_s=st.n,
        time_in_range=st.ok / max(1, st.n),
        min_viability=st.min_viab,
        worst_ph=st.worst_ph,
        alert_count=st.alerts,
        first_alert_s=st.first_alert,
    )


# ---------------------------------------------------------------------------
# Routes — AI
# ---------------------------------------------------------------------------
@app.post("/ai/anomaly", response_model=AnomalyResult)
def anomaly(body: AnomalyRequest) -> AnomalyResult:
    if body.tissue not in TISSUES:
        raise HTTPException(status_code=422, detail=f"Unknown tissue '{body.tissue}'")
    models = ModelCache.get(body.tissue)
    score = models.iso.score(body.features)
    return AnomalyResult(
        score=round(score, 4),
        is_anomaly=score > models.threshold,
        threshold=round(models.threshold, 4),
    )


@app.post("/ai/classify", response_model=ClassifyResult)
def classify(body: ClassifyRequest) -> ClassifyResult:
    if body.tissue not in TISSUES:
        raise HTTPException(status_code=422, detail=f"Unknown tissue '{body.tissue}'")
    models = ModelCache.get(body.tissue)
    probs = models.rf.predict_proba(body.features)
    from ai_model import CLASSES
    best_idx = probs.index(max(probs))
    return ClassifyResult(
        predicted_class=CLASSES[best_idx],
        confidence=round(probs[best_idx], 4),
        probabilities={cls: round(p, 4) for cls, p in zip(CLASSES, probs)},
    )
