"""
src/api/schemas.py
Pydantic v2 request and response models for the scoring API.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, field_validator


class LogEvent(BaseModel):
    """
    A single raw log event submitted for anomaly scoring.
    All network/auth fields are optional — missing values default to 0
    in the FeatureExtractor so partial records are handled gracefully.
    """

    # Identity
    source_ip: Optional[str] = Field(None, example="10.0.5.44")
    user: Optional[str] = Field(None, example="john.doe")
    event_type: Optional[str] = Field(None, example="network_connection")
    timestamp: Optional[str] = Field(None, example="2025-05-04T03:22:11Z")

    # Network features
    bytes_sent: float = Field(0.0, ge=0, example=98423)
    bytes_recv: float = Field(0.0, ge=0, example=1024)
    conn_count: float = Field(1.0, ge=0, example=847)
    unique_dest_count: float = Field(1.0, ge=0, example=34)

    # Authentication features
    failed_auth_count: float = Field(0.0, ge=0, example=12)

    # Geo features
    geo_distance_km: float = Field(0.0, ge=0, example=8200)
    home_lat: Optional[float] = None
    home_lon: Optional[float] = None
    event_lat: Optional[float] = None
    event_lon: Optional[float] = None

    # Time features
    hour_of_day: float = Field(12.0, ge=0, le=23, example=3)

    # Endpoint features
    dns_query_count: float = Field(0.0, ge=0, example=201)
    process_count: float = Field(1.0, ge=0, example=4)
    privilege_escalations: float = Field(0.0, ge=0, example=2)

    @field_validator("hour_of_day")
    @classmethod
    def clamp_hour(cls, v: float) -> float:
        return max(0.0, min(23.0, v))


class BatchRequest(BaseModel):
    """Batch scoring request — up to 1000 events."""
    events: list[LogEvent] = Field(..., min_length=1, max_length=1000)


class ScoringResponse(BaseModel):
    """Scoring result for a single event."""
    score: float = Field(..., description="Anomaly score [0.0, 1.0]. Higher = more anomalous.")
    severity: str = Field(..., description="CRITICAL / HIGH / MEDIUM / LOW / NORMAL")
    is_anomaly: bool
    prediction: int = Field(..., description="-1 = anomaly, 1 = normal")
    latency_ms: float
    scored_at: str
    # Echoed back for correlation
    source_ip: Optional[str] = None
    user: Optional[str] = None
    event_type: Optional[str] = None
    # CEF string for direct SIEM forwarding
    cef: Optional[str] = None


class BatchResponse(BaseModel):
    """Batch scoring response."""
    total: int
    anomalies: int
    results: list[ScoringResponse]
    elapsed_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_trained_at: Optional[str] = None


class ModelInfoResponse(BaseModel):
    algorithm: str
    n_estimators: int
    contamination: float
    threshold: float
    trained_at: Optional[str]
    training_samples: int
    feature_names: list[str]
    thresholds: dict[str, float]
