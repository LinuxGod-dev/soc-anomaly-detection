"""
src/model/isolation_forest.py
Core Isolation Forest model wrapper for SOC anomaly detection.
Wraps sklearn IsolationForest with SOC-specific scoring, persistence,
and severity classification.
"""

from __future__ import annotations

import os
import time
import joblib
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

from sklearn.ensemble import IsolationForest as _IsolationForest

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Severity thresholds (score range 0.0 → 1.0, higher = more anomalous)
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "CRITICAL": 0.85,
    "HIGH":     0.70,
    "MEDIUM":   0.55,
    "LOW":      0.40,
}

FEATURE_NAMES = [
    "bytes_sent",
    "bytes_recv",
    "conn_count",
    "failed_auth_count",
    "unique_dest_count",
    "geo_distance_km",
    "hour_of_day",
    "dns_query_count",
    "process_count",
    "privilege_escalations",
]


@dataclass
class ScoringResult:
    """Single-event scoring result emitted to the SIEM pipeline."""
    score: float                     # Normalised anomaly score  [0.0, 1.0]
    raw_score: float                 # Raw sklearn decision_function output
    is_anomaly: bool                 # True when score >= threshold
    severity: str                    # CRITICAL / HIGH / MEDIUM / LOW / NORMAL
    prediction: int                  # -1 = anomaly, 1 = normal (sklearn convention)
    scored_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    latency_ms: float = 0.0


class SOCIsolationForest:
    """
    Production Isolation Forest wrapper for SOC anomaly detection.

    Key design choices
    ------------------
    - Scores are normalised to [0, 1] (0 = perfectly normal, 1 = extreme anomaly)
      by mapping the raw decision_function output through: score = 1 - (raw + 0.5)
      and clipping to [0, 1].
    - The sklearn model labels anomalies as -1 and normals as +1.
    - Contamination is set to the observed baseline anomaly rate (~2.3%) so the
      decision boundary is calibrated to real data.
    - n_jobs=-1 enables parallel tree evaluation across all CPU cores.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int = 256,
        contamination: float = 0.023,
        random_state: int = 42,
        n_jobs: int = -1,
        threshold: float = 0.60,
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threshold = threshold

        self._model: Optional[_IsolationForest] = None
        self._trained_at: Optional[str] = None
        self._training_samples: int = 0
        self._feature_names = FEATURE_NAMES

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "SOCIsolationForest":
        """
        Fit the Isolation Forest on a baseline feature matrix.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Normalised feature matrix from FeatureExtractor + FeatureNormalizer.

        Returns
        -------
        self
        """
        logger.info("training_start", n_samples=X.shape[0], n_features=X.shape[1],
                    n_estimators=self.n_estimators, contamination=self.contamination)

        t0 = time.perf_counter()
        self._model = _IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self._model.fit(X)

        elapsed = (time.perf_counter() - t0) * 1000
        self._trained_at = datetime.utcnow().isoformat()
        self._training_samples = X.shape[0]

        logger.info("training_complete", elapsed_ms=round(elapsed, 2),
                    trained_at=self._trained_at)
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_event(self, features: np.ndarray) -> ScoringResult:
        """
        Score a single event feature vector.

        Parameters
        ----------
        features : np.ndarray, shape (n_features,)

        Returns
        -------
        ScoringResult
        """
        self._assert_fitted()
        t0 = time.perf_counter()

        x = features.reshape(1, -1)
        raw = float(self._model.decision_function(x)[0])
        pred = int(self._model.predict(x)[0])

        # Normalise: decision_function ∈ (~-0.5, ~0.5), shift so anomalies → 1.0
        score = float(np.clip(1.0 - (raw + 0.5), 0.0, 1.0))
        is_anomaly = score >= self.threshold
        severity = self._classify_severity(score)
        latency = (time.perf_counter() - t0) * 1000

        return ScoringResult(
            score=round(score, 4),
            raw_score=round(raw, 6),
            is_anomaly=is_anomaly,
            severity=severity,
            prediction=pred,
            latency_ms=round(latency, 3),
        )

    def score_batch(self, X: np.ndarray) -> list[ScoringResult]:
        """
        Score a batch of feature vectors efficiently using vectorised operations.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        list[ScoringResult]
        """
        self._assert_fitted()
        t0 = time.perf_counter()

        raws = self._model.decision_function(X)
        preds = self._model.predict(X)
        scores = np.clip(1.0 - (raws + 0.5), 0.0, 1.0)
        elapsed = (time.perf_counter() - t0) * 1000

        results = []
        for i, (score, raw, pred) in enumerate(zip(scores, raws, preds)):
            score_f = float(round(score, 4))
            results.append(ScoringResult(
                score=score_f,
                raw_score=float(round(raw, 6)),
                is_anomaly=score_f >= self.threshold,
                severity=self._classify_severity(score_f),
                prediction=int(pred),
                latency_ms=round(elapsed / len(scores), 3),
            ))

        logger.info("batch_scored", n=len(results), elapsed_ms=round(elapsed, 2),
                    anomalies=sum(1 for r in results if r.is_anomaly))
        return results

    # ------------------------------------------------------------------
    # Severity classification
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_severity(score: float) -> str:
        if score >= THRESHOLDS["CRITICAL"]:
            return "CRITICAL"
        if score >= THRESHOLDS["HIGH"]:
            return "HIGH"
        if score >= THRESHOLDS["MEDIUM"]:
            return "MEDIUM"
        if score >= THRESHOLDS["LOW"]:
            return "LOW"
        return "NORMAL"

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist model to disk using joblib compression."""
        self._assert_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self._model,
            "trained_at": self._trained_at,
            "training_samples": self._training_samples,
            "threshold": self.threshold,
            "feature_names": self._feature_names,
            "params": {
                "n_estimators": self.n_estimators,
                "max_samples": self.max_samples,
                "contamination": self.contamination,
            },
        }
        joblib.dump(payload, path, compress=3)
        logger.info("model_saved", path=str(path))

    @classmethod
    def load(cls, path: str | Path) -> "SOCIsolationForest":
        """Load a persisted model from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        payload = joblib.load(path)
        params = payload["params"]

        instance = cls(
            n_estimators=params["n_estimators"],
            max_samples=params["max_samples"],
            contamination=params["contamination"],
            threshold=payload["threshold"],
        )
        instance._model = payload["model"]
        instance._trained_at = payload["trained_at"]
        instance._training_samples = payload["training_samples"]
        instance._feature_names = payload["feature_names"]

        logger.info("model_loaded", path=str(path), trained_at=instance._trained_at,
                    training_samples=instance._training_samples)
        return instance

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def info(self) -> dict:
        """Return model metadata for the /model/info API endpoint."""
        self._assert_fitted()
        return {
            "algorithm": "IsolationForest",
            "sklearn_version": __import__("sklearn").__version__,
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "contamination": self.contamination,
            "threshold": self.threshold,
            "trained_at": self._trained_at,
            "training_samples": self._training_samples,
            "feature_names": self._feature_names,
            "thresholds": THRESHOLDS,
        }

    def _assert_fitted(self) -> None:
        if self._model is None:
            raise RuntimeError("Model is not fitted. Call .fit() or .load() first.")
