# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into a prefix we can copy across
COPY requirements.txt .
RUN pip install --prefix=/install --no-cache-dir -r requirements.txt


# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="SOC Engineering"
LABEL description="SOC Anomaly Detection — Isolation Forest scoring service"
LABEL version="2.4.1"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY src/       ./src/
COPY config/    ./config/
COPY scripts/   ./scripts/

# Create directories for runtime artifacts
RUN mkdir -p models data logs

# Non-root user for security
RUN useradd -m -u 1001 socuser && chown -R socuser:socuser /app
USER socuser

# Environment defaults (override via docker-compose or helm values)
ENV MODEL_PATH=models/model.pkl \
    SCALER_PATH=models/scaler.pkl \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
