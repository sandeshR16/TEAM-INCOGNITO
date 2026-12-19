from datetime import datetime, timezone
from sqlalchemy import Integer, String, Float, Boolean, DateTime, JSON, ForeignKey, Index
from sqlalchemy.orm import Mapped, mapped_column
from .db import Base


def now():
    return datetime.now(timezone.utc)


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    tissue: Mapped[str] = mapped_column(String(50))
    scenario: Mapped[str] = mapped_column(String(50), default="normal")
    mode: Mapped[str] = mapped_column(String(20), default="auto")
    status: Mapped[str] = mapped_column(String(20), default="running")   # running | stopped
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Reading(Base):
    __tablename__ = "readings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), index=True)
    t: Mapped[float] = mapped_column(Float)
    ph: Mapped[float] = mapped_column(Float)
    do: Mapped[float] = mapped_column(Float)
    temp: Mapped[float] = mapped_column(Float)
    flow: Mapped[float] = mapped_column(Float)
    pump: Mapped[float] = mapped_column(Float)
    heater: Mapped[float] = mapped_column(Float)
    gas: Mapped[float] = mapped_column(Float)
    buffer: Mapped[float] = mapped_column(Float)
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, default=False)
    scenario: Mapped[str] = mapped_column(String(50), default="normal")
    __table_args__ = (Index("ix_readings_exp_t", "experiment_id", "t"),)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), index=True)
    t: Mapped[float] = mapped_column(Float)
    forecast: Mapped[dict] = mapped_column(JSON)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), index=True)
    t: Mapped[float] = mapped_column(Float)
    resolved_t: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity: Mapped[str] = mapped_column(String(20))
    parameter: Mapped[str] = mapped_column(String(20))
    source: Mapped[str] = mapped_column(String(20), default="threshold")   # threshold | ai
    message: Mapped[str] = mapped_column(String(500))


class ControlAction(Base):
    __tablename__ = "control_actions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), index=True)
    t: Mapped[float] = mapped_column(Float)
    actuator: Mapped[str] = mapped_column(String(20))
    value: Mapped[float] = mapped_column(Float)
    reason: Mapped[str] = mapped_column(String(500))
