#!/usr/bin/env python
"""
scripts/train.py
CLI script to train the Isolation Forest model on baseline log data.

Usage
-----
    python scripts/train.py --data data/sample_logs.csv --output models/

Options
-------
    --data         Path to the baseline log CSV file
    --output       Directory to write model.pkl and scaler.pkl
    --contamination  Expected anomaly fraction (default: 0.023)
    --n-estimators   Number of isolation trees (default: 100)
    --threshold    Anomaly score threshold for severity classification (default: 0.60)
    --config       Path to model_config.yaml (optional, overrides CLI flags)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.model.trainer import ModelTrainer
from src.utils.logger import get_logger

logger = get_logger("train")


def load_config(config_path: str | None) -> dict:
    if config_path is None:
        return {}
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return cfg.get("model", {})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train SOC Isolation Forest on baseline log data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data",          required=True,  help="Path to baseline log CSV")
    p.add_argument("--output",        default="models/", help="Output directory for artifacts")
    p.add_argument("--contamination", type=float, default=None, help="Expected anomaly fraction")
    p.add_argument("--n-estimators",  type=int,   default=None, dest="n_estimators")
    p.add_argument("--max-samples",   type=int,   default=None, dest="max_samples")
    p.add_argument("--threshold",     type=float, default=None)
    p.add_argument("--config",        default="config/model_config.yaml", help="YAML config path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load YAML config, then override with any explicit CLI flags
    cfg = load_config(args.config if Path(args.config).exists() else None)

    contamination  = args.contamination  or cfg.get("contamination",  0.023)
    n_estimators   = args.n_estimators   or cfg.get("n_estimators",   100)
    max_samples    = args.max_samples    or cfg.get("max_samples",     256)
    threshold      = args.threshold      or cfg.get("threshold",       0.60)

    logger.info("train.config",
                data=args.data,
                output=args.output,
                contamination=contamination,
                n_estimators=n_estimators,
                max_samples=max_samples,
                threshold=threshold)

    trainer = ModelTrainer(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        threshold=threshold,
    )

    meta = trainer.train_from_csv(csv_path=args.data, output_dir=args.output)

    print("\n" + "=" * 55)
    print("  Training complete")
    print("=" * 55)
    for k, v in meta.items():
        print(f"  {k:<22} {v}")
    print("=" * 55)

    # Quick sanity check
    print("\n  Sanity check — 5 synthetic events:")
    for item in trainer.quick_score_sample(5):
        print(f"  event={item['event']}  score={item['score']:.4f}  sev={item['severity']}")
    print()


if __name__ == "__main__":
    main()
