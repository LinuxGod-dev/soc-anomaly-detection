# SOC Anomaly Detection — Isolation Forest

> A production-ready anomaly detection system for Security Operations Centers (SOC) using the Isolation Forest algorithm, designed for direct SIEM integration.

![Python](https://img.shields.io/badge/python-3.9%2B-blue?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)
![SIEM](https://img.shields.io/badge/SIEM-Splunk%20%7C%20Elastic%20%7C%20Sentinel%20%7C%20QRadar-orange?style=flat-square)
![sklearn](https://img.shields.io/badge/scikit--learn-1.4%2B-f89939?style=flat-square)

---

## Overview

This project implements an unsupervised anomaly detection pipeline using scikit-learn's `IsolationForest` algorithm. It ingests network and auth logs, extracts behavioural features, scores events in real-time, and emits alerts in **CEF (Common Event Format)** for universal SIEM ingestion.

```
Log Source → Feature Extraction → Isolation Forest → Anomaly Score → SIEM Alert
```

## Features

- **Isolation Forest Model** — 100-tree ensemble, tunable contamination rate, parallel scoring
- **10 behavioural features** — bytes, auth failures, geo-distance, privilege escalations, DNS, lateral movement
- **Real-time REST API** — FastAPI endpoint scoring events at <20ms p99 latency
- **SIEM Connectors** — Splunk HEC, Elastic Bulk API, Microsoft Sentinel, IBM QRadar
- **CEF output** — Common Event Format for vendor-neutral ingestion
- **Interactive Dashboard** — single-file HTML SOC analyst interface
- **Auto-retraining** — scheduled baseline refresh with drift detection
- **Docker-ready** — production Dockerfile and docker-compose

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Log Sources                          │
│  Firewall │ IDS/IPS │ AD/LDAP │ Endpoint │ DNS │ Proxy  │
└──────────────────────┬──────────────────────────────────┘
                       │
              ┌────────▼────────┐
              │ Feature Engine  │  src/features/extractor.py
              │  10 features    │
              └────────┬────────┘
                       │
              ┌────────▼────────┐
              │ Isolation Forest│  src/model/isolation_forest.py
              │   100 trees     │
              └────────┬────────┘
                       │
           ┌───────────┼───────────┐
           │           │           │
    ┌──────▼──┐  ┌─────▼───┐ ┌───▼──────┐
    │REST API │  │CEF/Syslog│ │Dashboard │
    │ FastAPI │  │ Forwarder│ │   HTML   │
    └──────┬──┘  └─────┬───┘ └──────────┘
           │           │
    ┌──────▼───────────▼──────────────────┐
    │              SIEM                   │
    │  Splunk │ Elastic │ Sentinel │ QRadar│
    └─────────────────────────────────────┘
```

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/soc-anomaly-detection.git
cd soc-anomaly-detection

# 2. Create virtual environment and install dependencies
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Train on baseline logs
python scripts/train.py --data data/sample_logs.csv --output models/

# 4. Start the scoring API
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# 5. Open the SOC dashboard
open dashboard/index.html
```

## Docker Deployment

```bash
# Start all services
docker-compose up -d

# Check health
curl http://localhost:8000/health
```

Services started: `api` on `:8000`, `dashboard` on `:3000`.

## Project Structure

```
soc-anomaly-detection/
├── src/
│   ├── model/
│   │   ├── __init__.py
│   │   ├── isolation_forest.py   # Core model wrapper
│   │   ├── trainer.py            # Training pipeline
│   │   └── scorer.py             # Batch and stream scoring
│   ├── features/
│   │   ├── __init__.py
│   │   ├── extractor.py          # Feature engineering from raw logs
│   │   └── normalizer.py         # StandardScaler wrapper with persistence
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI application entry point
│   │   ├── routes.py             # /score /batch /health /model endpoints
│   │   └── schemas.py            # Pydantic request/response models
│   └── utils/
│       ├── __init__.py
│       ├── cef_formatter.py      # CEF 0 alert string builder
│       ├── siem_connector.py     # Splunk/Elastic/Sentinel/QRadar output
│       └── logger.py             # Structured JSON logging
├── dashboard/
│   └── index.html                # Interactive SOC analyst dashboard
├── config/
│   ├── model_config.yaml         # Model hyperparameters and thresholds
│   └── siem_config.yaml          # SIEM destinations and credentials
├── tests/
│   ├── conftest.py
│   ├── test_model.py
│   ├── test_features.py
│   └── test_api.py
├── scripts/
│   ├── train.py                  # CLI: train model on baseline data
│   ├── retrain.py                # CLI: scheduled retraining with drift check
│   └── generate_sample_data.py   # Generate synthetic log data for testing
├── notebooks/
│   └── exploration.ipynb         # EDA, feature analysis, threshold tuning
├── data/
│   └── sample_logs.csv           # Sample log data (100 rows, generated)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## SIEM Integration

| Platform | Method | Format | Config Key |
|---|---|---|---|
| Splunk | HTTP Event Collector (HEC) | JSON + CEF | `splunk` |
| Elastic SIEM | Bulk API / Logstash | ECS JSON | `elastic` |
| Microsoft Sentinel | Log Analytics REST API | CEF via Syslog | `sentinel` |
| IBM QRadar | Syslog / LEEF | CEF / LEEF | `qradar` |

Configure destinations in `config/siem_config.yaml`, then set credentials in `.env`.

## Model Parameters

| Parameter | Default | Notes |
|---|---|---|
| `n_estimators` | 100 | More trees = better accuracy, higher memory |
| `max_samples` | 256 | Subsampling per tree (256 is optimal for speed) |
| `contamination` | 0.023 | Expected anomaly fraction — tune per environment |
| `retrain_interval` | 24h | Baseline refresh frequency |
| `random_state` | 42 | Reproducibility seed |
| `n_jobs` | -1 | Use all CPU cores |

### Severity Thresholds

| Score Range | Severity | Action |
|---|---|---|
| ≥ 0.85 | CRITICAL | Immediate alert + block |
| 0.70 – 0.84 | HIGH | Alert + investigate |
| 0.55 – 0.69 | MEDIUM | Queue for review |
| 0.40 – 0.54 | LOW | Log only |
| < 0.40 | NORMAL | Baseline behaviour |

## API Reference

```
POST /score          Score a single event
POST /batch          Score multiple events (up to 1000)
GET  /health         Health check + model status
GET  /model/info     Model metadata and feature list
POST /model/retrain  Trigger manual retraining
```

Example scoring request:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "source_ip": "10.0.5.44",
    "bytes_sent": 98423,
    "bytes_recv": 1024,
    "conn_count": 847,
    "failed_auth_count": 12,
    "unique_dest_count": 34,
    "geo_distance_km": 8200,
    "hour_of_day": 3,
    "dns_query_count": 201,
    "process_count": 4,
    "privilege_escalations": 2
  }'
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/add-kmeans-ensemble`)
3. Commit changes (`git commit -m 'feat: add KMeans ensemble scoring'`)
4. Push and open a Pull Request

## License

MIT — see [LICENSE](LICENSE)
