"""
tests/test_model.py
Unit and integration tests for the SOC Isolation Forest model.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.model.isolation_forest import SOCIsolationForest, FEATURE_NAMES, THRESHOLDS


@pytest.fixture
def trained_model() -> SOCIsolationForest:
    """Return a model fitted on synthetic data."""
    rng = np.random.default_rng(42)
    X_normal = rng.normal(loc=0.0, scale=1.0, size=(500, len(FEATURE_NAMES)))
    model = SOCIsolationForest(
        n_estimators=50,
        max_samples=64,
        contamination=0.05,
        random_state=42,
    )
    model.fit(X_normal)
    return model


# ------------------------------------------------------------------
# Fit / persistence
# ------------------------------------------------------------------

class TestFit:
    def test_fit_returns_self(self, tmp_path):
        X = np.random.rand(200, len(FEATURE_NAMES))
        model = SOCIsolationForest(n_estimators=10, max_samples=32, contamination=0.1)
        result = model.fit(X)
        assert result is model

    def test_fit_sets_trained_at(self):
        X = np.random.rand(100, len(FEATURE_NAMES))
        model = SOCIsolationForest(n_estimators=10, max_samples=32, contamination=0.1)
        model.fit(X)
        assert model._trained_at is not None

    def test_save_and_load(self, tmp_path, trained_model):
        path = tmp_path / "model.pkl"
        trained_model.save(path)
        loaded = SOCIsolationForest.load(path)
        assert loaded._trained_at == trained_model._trained_at
        assert loaded.n_estimators == trained_model.n_estimators

    def test_load_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            SOCIsolationForest.load(tmp_path / "nonexistent.pkl")

    def test_score_before_fit_raises(self):
        model = SOCIsolationForest()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.score_event(np.zeros(len(FEATURE_NAMES)))


# ------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------

class TestScoring:
    def test_score_returns_valid_range(self, trained_model):
        x = np.zeros(len(FEATURE_NAMES))
        result = trained_model.score_event(x)
        assert 0.0 <= result.score <= 1.0

    def test_score_has_prediction(self, trained_model):
        x = np.zeros(len(FEATURE_NAMES))
        result = trained_model.score_event(x)
        assert result.prediction in (-1, 1)

    def test_extreme_outlier_high_score(self, trained_model):
        """A point far from the training distribution should score near 1.0."""
        x = np.ones(len(FEATURE_NAMES)) * 1000  # Extreme outlier
        result = trained_model.score_event(x)
        assert result.score > 0.5, f"Expected high score for outlier, got {result.score}"

    def test_in_distribution_low_score(self, trained_model):
        """A point right at the training mean should score near 0.0."""
        x = np.zeros(len(FEATURE_NAMES))  # Mean of the training Normal(0,1)
        result = trained_model.score_event(x)
        assert result.score < 0.6, f"Expected low score for normal event, got {result.score}"

    def test_batch_length_matches_input(self, trained_model):
        X = np.random.rand(50, len(FEATURE_NAMES))
        results = trained_model.score_batch(X)
        assert len(results) == 50

    def test_batch_all_have_severity(self, trained_model):
        X = np.random.rand(20, len(FEATURE_NAMES))
        results = trained_model.score_batch(X)
        valid = {"CRITICAL", "HIGH", "MEDIUM", "LOW", "NORMAL"}
        for r in results:
            assert r.severity in valid

    def test_latency_populated(self, trained_model):
        x = np.random.rand(len(FEATURE_NAMES))
        result = trained_model.score_event(x)
        assert result.latency_ms >= 0


# ------------------------------------------------------------------
# Severity classification
# ------------------------------------------------------------------

class TestSeverityClassification:
    @pytest.mark.parametrize("score,expected", [
        (0.90, "CRITICAL"),
        (0.85, "CRITICAL"),
        (0.75, "HIGH"),
        (0.70, "HIGH"),
        (0.60, "MEDIUM"),
        (0.55, "MEDIUM"),
        (0.45, "LOW"),
        (0.40, "LOW"),
        (0.20, "NORMAL"),
        (0.00, "NORMAL"),
    ])
    def test_classify(self, score, expected):
        result = SOCIsolationForest._classify_severity(score)
        assert result == expected


# ------------------------------------------------------------------
# Model info
# ------------------------------------------------------------------

class TestModelInfo:
    def test_info_keys(self, trained_model):
        info = trained_model.info()
        required = {"algorithm", "n_estimators", "contamination", "threshold",
                    "trained_at", "training_samples", "feature_names", "thresholds"}
        assert required.issubset(info.keys())

    def test_info_feature_names(self, trained_model):
        info = trained_model.info()
        assert info["feature_names"] == FEATURE_NAMES
