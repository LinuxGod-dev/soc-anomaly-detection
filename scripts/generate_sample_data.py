#!/usr/bin/env python
"""
scripts/generate_sample_data.py
Generate synthetic SOC log data for training and testing.

Produces a CSV that mimics real network/auth log aggregations:
  - ~97.7% normal behaviour (Gaussian clusters)
  - ~2.3% injected anomalies (port scans, brute-force, data exfil patterns)

Usage
-----
    python scripts/generate_sample_data.py --rows 10000 --output data/sample_logs.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

FEATURE_PARAMS = {
    # (normal_mean, normal_std, anomaly_mean, anomaly_std)
    "bytes_sent":            (5_000,   8_000,   500_000,  200_000),
    "bytes_recv":            (50_000,  30_000,  2_000,    500),
    "conn_count":            (15,      10,      800,      300),
    "failed_auth_count":     (0.5,     1.0,     25,       10),
    "unique_dest_count":     (5,       4,       200,      80),
    "geo_distance_km":       (500,     800,     9_000,    1_000),
    "hour_of_day":           (10,      4,       3,        2),
    "dns_query_count":       (20,      15,      500,      200),
    "process_count":         (8,       5,       2,        1),
    "privilege_escalations": (0.1,     0.3,     5,        3),
}

EVENT_TYPES = [
    "network_connection", "auth_event", "dns_query",
    "file_access", "process_spawn", "privilege_escalation",
]

ANOMALY_TYPES = [
    "port_scan", "brute_force", "data_exfiltration",
    "lateral_movement", "dns_tunneling", "priv_escalation",
]

USERS = ["alice", "bob", "carol", "dave", "svc_backup", "svc_api",
         "svc_db", "admin", "root", "john.doe", "jane.smith"]

IPS = [f"10.0.{rng.integers(0,10)}.{rng.integers(1,254)}" for _ in range(30)]
ANOMALY_IPS = ["203.0.113.45", "198.51.100.22", "192.0.2.100", "10.99.99.99"]


def generate_record(is_anomaly: bool, idx: int) -> dict:
    record: dict = {}
    for feat, (nm, ns, am, as_) in FEATURE_PARAMS.items():
        if is_anomaly:
            val = rng.normal(am, as_)
        else:
            val = rng.normal(nm, ns)
        record[feat] = max(0.0, round(float(val), 2))

    record["hour_of_day"] = int(np.clip(round(record["hour_of_day"]), 0, 23))

    ts_hour = record["hour_of_day"]
    ts_min  = int(rng.integers(0, 60))
    ts_sec  = int(rng.integers(0, 60))
    record["timestamp"] = f"2025-05-04T{ts_hour:02d}:{ts_min:02d}:{ts_sec:02d}Z"

    if is_anomaly:
        record["source_ip"] = rng.choice(ANOMALY_IPS)
        record["user"] = rng.choice(["unknown", "root", "admin"])
        record["event_type"] = rng.choice(ANOMALY_TYPES)
        record["label"] = 1  # anomaly label (for evaluation only, not used by model)
    else:
        record["source_ip"] = rng.choice(IPS)
        record["user"] = rng.choice(USERS)
        record["event_type"] = rng.choice(EVENT_TYPES)
        record["label"] = 0

    record["event_id"] = f"EVT-{idx:07d}"
    return record


def generate_dataset(n_rows: int, contamination: float = 0.023) -> pd.DataFrame:
    n_anomalies = int(n_rows * contamination)
    n_normal    = n_rows - n_anomalies

    records = []
    for i in range(n_normal):
        records.append(generate_record(is_anomaly=False, idx=i))
    for i in range(n_anomalies):
        records.append(generate_record(is_anomaly=True, idx=n_normal + i))

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic SOC log data")
    p.add_argument("--rows",   type=int,   default=10_000,              help="Total rows to generate")
    p.add_argument("--output", type=str,   default="data/sample_logs.csv", help="Output CSV path")
    p.add_argument("--contamination", type=float, default=0.023,       help="Anomaly fraction")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Generating {args.rows} records ({args.contamination*100:.1f}% anomalies)...")

    df = generate_dataset(args.rows, args.contamination)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    anomaly_count = df["label"].sum()
    print(f"Saved {len(df)} records to {args.output}")
    print(f"  Normal:   {len(df) - anomaly_count}")
    print(f"  Anomalies:{anomaly_count}")
    print(f"\nColumns: {list(df.columns)}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
