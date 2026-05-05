"""
src/features/normalizer.py
StandardScaler wrapper with joblib persistence.
Ensures the same scaling learned during training is applied at inference time.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureNormalizer:
    """
    Thin wrapper around sklearn StandardScaler providing:
    - fit_transform() during training
    - transform()     during inference
    - save() / load() for artifact persistence
    """

    def __init__(self):
        self._scaler = StandardScaler()
        self._fitted = False

    @property
    def feature_names_(self) -> list[str]:
        from src.features.extractor import FEATURE_NAMES
        return FEATURE_NAMES

    # ------------------------------------------------------------------
    # Fit / transform
    # ------------------------------------------------------------------

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaler on training data and return scaled matrix."""
        X_scaled = self._scaler.fit_transform(X)
        self._fitted = True
        logger.info("normalizer.fit", mean=self._scaler.mean_.round(3).tolist(),
                    std=self._scaler.scale_.round(3).tolist())
        return X_scaled

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply already-fitted scaler to new data."""
        self._assert_fitted()
        return self._scaler.transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Reverse scaling for interpretability."""
        self._assert_fitted()
        return self._scaler.inverse_transform(X)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist scaler to disk."""
        self._assert_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._scaler, path, compress=3)
        logger.info("normalizer.saved", path=str(path))

    @classmethod
    def load(cls, path: str | Path) -> "FeatureNormalizer":
        """Load a persisted scaler from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Scaler file not found: {path}")
        instance = cls()
        instance._scaler = joblib.load(path)
        instance._fitted = True
        logger.info("normalizer.loaded", path=str(path))
        return instance

    def _assert_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted. Call fit_transform() or load() first.")
