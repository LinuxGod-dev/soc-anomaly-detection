"""
tests/test_api.py
Integration tests for the FastAPI scoring endpoints.
Uses httpx TestClient (no live server required).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.model.isolation_forest import ScoringResult


@pytest.fixture
def mock_state():
    """Mock the model and normalizer so tests don't need trained artifacts."""
    mock_result = ScoringResult(
        score=0.78,
        raw_score=-0.22,
        is_anomaly=True,
        severity="HIGH",
        prediction=-1,
        latency_ms=1.5,
        scored_at="2025-05-04T03:00:00",
    )
    mock_model = MagicMock()
    mock_model.score_event.return_value = mock_result
    mock_model.score_batch.return_value = [mock_result] * 3
    mock_model.info.return_value = {
        "algorithm": "IsolationForest",
        "n_estimators": 100,
        "contamination": 0.023,
        "threshold": 0.60,
        "trained_at": "2025-05-04T00:00:00",
        "training_samples": 10000,
        "feature_names": [f"f{i}" for i in range(10)],
        "thresholds": {"CRITICAL": 0.85, "HIGH": 0.70, "MEDIUM": 0.55, "LOW": 0.40},
    }

    mock_norm = MagicMock()
    mock_norm.transform.return_value = np.zeros((1, 10))

    return mock_model, mock_norm


@pytest.fixture
def client(mock_state):
    mock_model, mock_norm = mock_state
    app.state.soc.model = mock_model
    app.state.soc.normalizer = mock_norm
    with TestClient(app) as c:
        yield c


SAMPLE_EVENT = {
    "source_ip": "10.0.5.44",
    "user": "john.doe",
    "bytes_sent": 98423,
    "bytes_recv": 1024,
    "conn_count": 847,
    "failed_auth_count": 12,
    "unique_dest_count": 34,
    "geo_distance_km": 8200,
    "hour_of_day": 3,
    "dns_query_count": 201,
    "process_count": 4,
    "privilege_escalations": 2,
}


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_model_loaded(self, client):
        data = resp = client.get("/health").json()
        assert data["model_loaded"] is True

    def test_health_status_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"


class TestScoreEndpoint:
    def test_score_returns_200(self, client):
        resp = client.post("/score", json=SAMPLE_EVENT)
        assert resp.status_code == 200

    def test_score_has_required_fields(self, client):
        data = client.post("/score", json=SAMPLE_EVENT).json()
        for field in ("score", "severity", "is_anomaly", "prediction", "latency_ms"):
            assert field in data, f"Missing field: {field}"

    def test_score_range_valid(self, client):
        data = client.post("/score", json=SAMPLE_EVENT).json()
        assert 0.0 <= data["score"] <= 1.0

    def test_score_severity_valid(self, client):
        data = client.post("/score", json=SAMPLE_EVENT).json()
        assert data["severity"] in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "NORMAL")

    def test_score_cef_present(self, client):
        data = client.post("/score", json=SAMPLE_EVENT).json()
        assert "cef" in data
        assert data["cef"].startswith("CEF:0")

    def test_empty_event_defaults(self, client):
        """An empty event body should not crash the API."""
        resp = client.post("/score", json={})
        assert resp.status_code == 200


class TestBatchEndpoint:
    def test_batch_returns_200(self, client, mock_state):
        mock_model, mock_norm = mock_state
        mock_norm.transform.return_value = np.zeros((3, 10))
        payload = {"events": [SAMPLE_EVENT] * 3}
        resp = client.post("/batch", json=payload)
        assert resp.status_code == 200

    def test_batch_empty_events_rejected(self, client):
        resp = client.post("/batch", json={"events": []})
        assert resp.status_code == 422

    def test_batch_too_many_events_rejected(self, client):
        payload = {"events": [SAMPLE_EVENT] * 1001}
        resp = client.post("/batch", json=payload)
        assert resp.status_code == 422


class TestModelInfoEndpoint:
    def test_model_info_returns_200(self, client):
        resp = client.get("/model/info")
        assert resp.status_code == 200

    def test_model_info_has_algorithm(self, client):
        data = client.get("/model/info").json()
        assert data["algorithm"] == "IsolationForest"


class TestWithoutModel:
    def test_score_without_model_returns_503(self):
        app.state.soc.model = None
        with TestClient(app) as c:
            resp = c.post("/score", json=SAMPLE_EVENT)
        assert resp.status_code == 503
