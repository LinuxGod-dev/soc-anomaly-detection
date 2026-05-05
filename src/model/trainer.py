"""
src/model/trainer.py
Training pipeline — loads raw logs, extracts features, fits the
Isolation Forest, and persists the model artifact.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.extractor import FeatureExtractor
from src.features.normalizer import FeatureNormalizer
from src.model.isolation_forest import SOCIsolationForest
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    """
    Orchestrates the full training pipeline:
    1. Load raw log data (CSV or DataFrame)
    2. Extract behavioural features
    3. Normalize features
    4. Fit Isolation Forest
    5. Save model + scaler artifacts
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int = 256,
        contamination: float = 0.023,
        threshold: float = 0.60,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.threshold = threshold
        self.random_state = random_state

        self.extractor = FeatureExtractor()
        self.normalizer = FeatureNormalizer()
        self.model: SOCIsolationForest | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_from_csv(self, csv_path: str | Path, output_dir: str | Path) -> dict:
        """
        Full train-and-save pipeline from a CSV log file.

        Parameters
        ----------
        csv_path   : Path to the raw log CSV file.
        output_dir : Directory to write model.pkl and scaler.pkl.

        Returns
        -------
        dict with training metadata.
        """
        logger.info("trainer.load_csv", path=str(csv_path))
        df = pd.read_csv(csv_path)
        return self.train_from_dataframe(df, output_dir)

    def train_from_dataframe(self, df: pd.DataFrame, output_dir: str | Path) -> dict:
        """Train from an already-loaded DataFrame."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()

        # 1. Feature extraction
        logger.info("trainer.extract_features", n_rows=len(df))
        X_raw = self.extractor.transform(df)

        # 2. Normalisation
        logger.info("trainer.normalize")
        X_scaled = self.normalizer.fit_transform(X_raw)

        # 3. Fit model
        logger.info("trainer.fit_model", n_samples=X_scaled.shape[0])
        self.model = SOCIsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            threshold=self.threshold,
            random_state=self.random_state,
        )
        self.model.fit(X_scaled)

        # 4. Persist artifacts
        model_path = output_dir / "model.pkl"
        scaler_path = output_dir / "scaler.pkl"
        self.model.save(model_path)
        self.normalizer.save(scaler_path)

        elapsed = (time.perf_counter() - t0) * 1000
        meta = {
            "status": "success",
            "n_samples": X_scaled.shape[0],
            "n_features": X_scaled.shape[1],
            "model_path": str(model_path),
            "scaler_path": str(scaler_path),
            "elapsed_ms": round(elapsed, 2),
        }
        logger.info("trainer.done", **meta)
        return meta

    def quick_score_sample(self, n: int = 5) -> list[dict]:
        """
        Score a few synthetic events using the just-trained model.
        Useful for sanity-checking after training.
        """
        if self.model is None:
            raise RuntimeError("Model not yet trained.")

        sample = np.random.rand(n, len(self.normalizer.feature_names_))
        results = self.model.score_batch(sample)
        return [
            {"event": i, "score": r.score, "severity": r.severity}
            for i, r in enumerate(results)
        ]
