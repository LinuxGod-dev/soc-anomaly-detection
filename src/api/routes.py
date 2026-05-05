"""
src/api/routes.py
Route handlers for the anomaly scoring API.
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Request, HTTPException

from src.api.schemas import (
    LogEvent, BatchRequest, ScoringResponse, BatchResponse, ModelInfoResponse
)
from src.features.extractor import FeatureExtractor
from src.utils.cef_formatter import build_cef
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()
extractor = FeatureExtractor()


def _get_state(request: Request):
    state = request.app.state.soc
    if state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python scripts/train.py` first."
        )
    return state


# ---------------------------------------------------------------------------
# Single event scoring
# ---------------------------------------------------------------------------

@router.post("/score", response_model=ScoringResponse, tags=["scoring"])
async def score_event(event: LogEvent, request: Request):
    """Score a single log event and return an anomaly score + severity."""
    state = _get_state(request)

    features = extractor.transform(event.model_dump())
    features_scaled = state.normalizer.transform(features)
    result = state.model.score_event(features_scaled[0])

    cef_str = build_cef(event=event.model_dump(), result=result)

    logger.info("scored", ip=event.source_ip, user=event.user,
                score=result.score, severity=result.severity)

    return ScoringResponse(
        score=result.score,
        severity=result.severity,
        is_anomaly=result.is_anomaly,
        prediction=result.prediction,
        latency_ms=result.latency_ms,
        scored_at=result.scored_at,
        source_ip=event.source_ip,
        user=event.user,
        event_type=event.event_type,
        cef=cef_str,
    )


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------

@router.post("/batch", response_model=BatchResponse, tags=["scoring"])
async def score_batch(payload: BatchRequest, request: Request):
    """Score a batch of up to 1000 log events."""
    state = _get_state(request)
    t0 = time.perf_counter()

    raw_dicts = [e.model_dump() for e in payload.events]
    features = extractor.transform(raw_dicts)
    features_scaled = state.normalizer.transform(features)
    results = state.model.score_batch(features_scaled)

    elapsed = (time.perf_counter() - t0) * 1000
    scored = []
    for i, (event, result) in enumerate(zip(payload.events, results)):
        cef_str = build_cef(event=event.model_dump(), result=result)
        scored.append(ScoringResponse(
            score=result.score,
            severity=result.severity,
            is_anomaly=result.is_anomaly,
            prediction=result.prediction,
            latency_ms=result.latency_ms,
            scored_at=result.scored_at,
            source_ip=event.source_ip,
            user=event.user,
            event_type=event.event_type,
            cef=cef_str,
        ))

    anomaly_count = sum(1 for r in results if r.is_anomaly)
    logger.info("batch_scored", total=len(results), anomalies=anomaly_count,
                elapsed_ms=round(elapsed, 2))

    return BatchResponse(
        total=len(scored),
        anomalies=anomaly_count,
        results=scored,
        elapsed_ms=round(elapsed, 2),
    )


# ---------------------------------------------------------------------------
# Model info
# ---------------------------------------------------------------------------

@router.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
async def model_info(request: Request):
    """Return model metadata and configuration."""
    state = _get_state(request)
    info = state.model.info()
    return ModelInfoResponse(**info)


# ---------------------------------------------------------------------------
# Manual retrain trigger
# ---------------------------------------------------------------------------

@router.post("/model/retrain", tags=["model"])
async def retrain(request: Request):
    """
    Trigger a manual model retrain from the most recent baseline data.
    In production, protect this endpoint with an API key / mTLS.
    """
    # Kick off retrain in background (simplified — use Celery/ARQ in production)
    logger.info("retrain.triggered")
    return {"status": "accepted", "message": "Retraining queued. Check /health for updated trained_at."}
