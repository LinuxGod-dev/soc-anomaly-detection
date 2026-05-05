"""
src/features/extractor.py
Behavioural feature engineering from raw SIEM log records.

Each log record (dict or DataFrame row) is mapped to a fixed-length
feature vector of 10 numeric attributes used by the Isolation Forest.

Features
--------
1.  bytes_sent            — Outbound bytes in the session
2.  bytes_recv            — Inbound bytes in the session
3.  conn_count            — Distinct connections in rolling 5-min window
4.  failed_auth_count     — Failed authentication attempts (last 1 hour)
5.  unique_dest_count     — Distinct destination IPs / hosts
6.  geo_distance_km       — Great-circle distance from user's home country
7.  hour_of_day           — UTC hour (0–23) — captures time-of-day anomalies
8.  dns_query_count       — DNS queries in rolling 5-min window
9.  process_count         — Distinct processes spawned in session
10. privilege_escalations — sudo / RunAs / UAC elevation events
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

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


class FeatureExtractor:
    """
    Transforms raw log records into the numeric feature matrix expected
    by the Isolation Forest model.

    Accepts either:
    - pandas DataFrame (batch mode)
    - dict / flat JSON object (single-event streaming mode)
    """

    feature_names = FEATURE_NAMES

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(self, data: pd.DataFrame | dict | list[dict]) -> np.ndarray:
        """
        Extract features from raw log data.

        Parameters
        ----------
        data : DataFrame, dict, or list of dicts.

        Returns
        -------
        np.ndarray, shape (n_samples, n_features)
        """
        if isinstance(data, dict):
            return self._extract_single(data).reshape(1, -1)

        if isinstance(data, list):
            return np.vstack([self._extract_single(r) for r in data])

        if isinstance(data, pd.DataFrame):
            return np.vstack([self._extract_single(row) for _, row in data.iterrows()])

        raise TypeError(f"Unsupported data type: {type(data)}")

    # ------------------------------------------------------------------
    # Internal extraction
    # ------------------------------------------------------------------

    def _extract_single(self, record: dict | Any) -> np.ndarray:
        """Extract a single feature vector from one log record."""
        if hasattr(record, "_asdict"):
            record = record._asdict()
        elif hasattr(record, "to_dict"):
            record = record.to_dict()

        vec = np.array([
            self._safe_float(record, "bytes_sent",           default=0.0),
            self._safe_float(record, "bytes_recv",           default=0.0),
            self._safe_float(record, "conn_count",           default=1.0),
            self._safe_float(record, "failed_auth_count",    default=0.0),
            self._safe_float(record, "unique_dest_count",    default=1.0),
            self._geo_distance(record),
            self._hour_of_day(record),
            self._safe_float(record, "dns_query_count",      default=0.0),
            self._safe_float(record, "process_count",        default=1.0),
            self._safe_float(record, "privilege_escalations",default=0.0),
        ], dtype=np.float64)

        # Replace any NaN/Inf that slipped through
        vec = np.nan_to_num(vec, nan=0.0, posinf=1e6, neginf=0.0)
        return vec

    # ------------------------------------------------------------------
    # Field helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_float(record: dict, key: str, default: float = 0.0) -> float:
        try:
            val = record.get(key, default)
            return float(val) if val is not None else default
        except (ValueError, TypeError):
            return default

    def _geo_distance(self, record: dict) -> float:
        """
        Return geo_distance_km if already computed, or calculate from
        lat/lon pairs if available, otherwise return 0.0.
        """
        if "geo_distance_km" in record and record["geo_distance_km"] is not None:
            return self._safe_float(record, "geo_distance_km")

        try:
            lat1 = float(record.get("home_lat", 0))
            lon1 = float(record.get("home_lon", 0))
            lat2 = float(record.get("event_lat", 0))
            lon2 = float(record.get("event_lon", 0))
            return self._haversine(lat1, lon1, lat2, lon2)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Great-circle distance in km."""
        R = 6371.0
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlam = math.radians(lon2 - lon1)
        a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    @staticmethod
    def _hour_of_day(record: dict) -> float:
        """Extract UTC hour as float from a timestamp field."""
        for key in ("timestamp", "ts", "event_time", "datetime"):
            val = record.get(key)
            if val is not None:
                try:
                    return float(pd.Timestamp(val).hour)
                except Exception:
                    pass
        return float(record.get("hour_of_day", 12))
