"""Runtime configuration, read from environment variables."""
import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./organ_chip.db")  # postgresql+psycopg://user:pw@host/db
TICK_HZ = float(os.getenv("TICK_HZ", "2"))            # real-time ticks per second
SIM_SECONDS_PER_TICK = float(os.getenv("SIM_SECONDS_PER_TICK", "2"))  # simulated seconds per tick
HISTORY_LEN = int(os.getenv("HISTORY_LEN", "3600"))   # samples kept in memory
DB_FLUSH_EVERY = int(os.getenv("DB_FLUSH_EVERY", "10"))
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
FRONTEND_DIR = os.getenv("FRONTEND_DIR", "./frontend")  # existing JS/Three.js frontend is served here if present
