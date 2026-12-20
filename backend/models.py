"""
SQLAlchemy ORM models for the Virtual Organ-on-Chip backend.
"""

from sqlalchemy import Column, Integer, Float, String, Boolean, DateTime
from sqlalchemy.orm import declarative_base
import datetime

Base = declarative_base()


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    tissue = Column(String, default="liver")
    scenario = Column(String, default="normal")
    ai_on = Column(Boolean, default=True)
    duration_s = Column(Integer, default=0)
    time_in_range = Column(Float, default=0.0)   # fraction 0–1
    min_viability = Column(Float, default=1.0)
    worst_ph = Column(Float, default=7.4)
    alert_count = Column(Integer, default=0)
    first_alert_s = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, nullable=False, index=True)
    sim_time_s = Column(Float, nullable=False)
    flow_ul_min = Column(Float)
    temperature_c = Column(Float)
    ph = Column(Float)
    dissolved_o2_mg_l = Column(Float)
    pressure_kpa = Column(Float)
    pump_command = Column(Float)
    viability = Column(Float)
    stress = Column(Float)
