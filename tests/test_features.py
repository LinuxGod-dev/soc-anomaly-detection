"""
tests/test_features.py
Tests for feature extraction and normalisation.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.features.extractor import FeatureExtractor, FEATURE_NAMES
from src.features.normalizer import FeatureNormalizer


@pytest.fixture
def extractor() -> FeatureExtractor:
    return FeatureExtractor()


@pytest.fixture
def sample_event() -> dict:
    return {
        "source_ip": "10.0.5.44",
        "user": "john.doe",
        "timestamp": "2025-05-04T03:22:11Z",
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


class TestFeatureExtractor:
    def test_single_event_shape(self, extractor, sample_event):
        X = extractor.transform(sample_event)
        assert X.shape == (1, len(FEATURE_NAMES))

    def test_dict_list_shape(self, extractor, sample_event):
        events = [sample_event, sample_event, sample_event]
        X = extractor.transform(events)
        assert X.shape == (3, len(FEATURE_NAMES))

    def test_values_non_negative(self, extractor, sample_event):
        X = extractor.transform(sample_event)
        assert (X >= 0).all(), "All features should be non-negative"

    def test_missing_fields_fallback_to_zero(self, extractor):
        """An empty dict should produce a zero vector without raising."""
        X = extractor.transform({})
        assert X.shape == (1, len(FEATURE_NAMES))
        assert not np.any(np.isnan(X))

    def test_bytes_sent_extracted(self, extractor, sample_event):
        X = extractor.transform(sample_event)
        idx = FEATURE_NAMES.index("bytes_sent")
        assert X[0, idx] == 98423.0

    def test_hour_from_timestamp(self, extractor):
        event = {"timestamp": "2025-05-04T14:30:00Z"}
        X = extractor.transform(event)
        idx = FEATURE_NAMES.index("hour_of_day")
        assert X[0, idx] == 14.0

    def test_haversine_zero_same_point(self, extractor):
        dist = extractor._haversine(0, 0, 0, 0)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_haversine_london_to_nairobi(self, extractor):
        # London (51.5, -0.1) → Nairobi (-1.3, 36.8) ≈ 6820 km
        dist = extractor._haversine(51.5, -0.1, -1.3, 36.8)
        assert 6500 < dist < 7100

    def test_nan_not_propagated(self, extractor):
        event = {"bytes_sent": float("nan"), "bytes_recv": float("inf")}
        X = extractor.transform(event)
        assert not np.any(np.isnan(X))
        assert not np.any(np.isinf(X))


class TestFeatureNormalizer:
    def test_fit_transform_shape(self):
        X = np.random.rand(100, len(FEATURE_NAMES))
        norm = FeatureNormalizer()
        X_scaled = norm.fit_transform(X)
        assert X_scaled.shape == X.shape

    def test_transform_without_fit_raises(self):
        norm = FeatureNormalizer()
        with pytest.raises(RuntimeError, match="not fitted"):
            norm.transform(np.zeros((5, len(FEATURE_NAMES))))

    def test_save_and_load(self, tmp_path):
        X = np.random.rand(100, len(FEATURE_NAMES))
        norm = FeatureNormalizer()
        norm.fit_transform(X)
        path = tmp_path / "scaler.pkl"
        norm.save(path)
        loaded = FeatureNormalizer.load(path)
        X_test = np.random.rand(10, len(FEATURE_NAMES))
        np.testing.assert_allclose(norm.transform(X_test), loaded.transform(X_test))

    def test_scaled_mean_near_zero(self):
        X = np.random.rand(1000, len(FEATURE_NAMES)) * 1000  # Large scale
        norm = FeatureNormalizer()
        X_scaled = norm.fit_transform(X)
        col_means = X_scaled.mean(axis=0)
        assert np.allclose(col_means, 0.0, atol=0.1)
