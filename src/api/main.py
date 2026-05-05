"""
src/api/main.py
FastAPI application entry point for the SOC Anomaly Detection scoring service.

Endpoints
---------
POST /score          Score a single log event
POST /batch          Score up to 1000 log events
GET  /health         Service health check
GET  /model/info     Model metadata
POST /model/retrain  Trigger manual retraining (protected)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from src.api.routes import router
from src.api.schemas import HealthResponse
from src.model.isolation_forest import SOCIsolationForest
from src.features.normalizer import FeatureNormalizer
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Application state (loaded once at startup)
# ---------------------------------------------------------------------------

class AppState:
    model: SOCIsolationForest | None = None
    normalizer: FeatureNormalizer | None = None
    model_path: Path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    scaler_path: Path = Path(os.getenv("SCALER_PATH", "models/scaler.pkl"))


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML artifacts at startup, release on shutdown."""
    logger.info("api.startup", model_path=str(state.model_path))
    try:
        state.model = SOCIsolationForest.load(state.model_path)
        state.normalizer = FeatureNormalizer.load(state.scaler_path)
        logger.info("api.models_loaded")
    except FileNotFoundError:
        logger.warning(
            "api.models_not_found",
            hint="Run `python scripts/train.py` to generate model artifacts."
        )
    yield
    logger.info("api.shutdown")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SOC Anomaly Detection API",
    description="Real-time Isolation Forest scoring for SIEM integration",
    version="2.4.1",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Attach state to app for access in routes
app.state.soc = state

app.include_router(router)


@app.get("/", include_in_schema=False)
async def root():
    """Redirect browser visits to the interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Suppress favicon 404s."""
    return RedirectResponse(url="https://fastapi.tiangolo.com/img/favicon.png")


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=state.model is not None,
        model_trained_at=state.model._trained_at if state.model else None,
    )
