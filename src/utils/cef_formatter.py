"""
src/utils/cef_formatter.py
Build CEF 0 (Common Event Format) strings for universal SIEM ingestion.

CEF Format
----------
CEF:Version|Device Vendor|Device Product|Device Version|Signature ID|Name|Severity|Extension

Severity mapping (0–10 scale):
  CRITICAL → 10
  HIGH     → 7
  MEDIUM   → 5
  LOW      → 3
  NORMAL   → 1
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.model.isolation_forest import ScoringResult

_SEVERITY_MAP = {
    "CRITICAL": 10,
    "HIGH": 7,
    "MEDIUM": 5,
    "LOW": 3,
    "NORMAL": 1,
}

_VENDOR = "SOC-AnomalyDetect"
_PRODUCT = "IsolationForest"
_VERSION = "2.4"


def build_cef(event: dict[str, Any], result: ScoringResult) -> str:
    """
    Build a CEF 0 string from a log event dict and a ScoringResult.

    Parameters
    ----------
    event  : Raw log event dict (from LogEvent.model_dump())
    result : ScoringResult from SOCIsolationForest.score_event()

    Returns
    -------
    str — CEF-formatted alert string ready for syslog/HEC forwarding.
    """
    cef_sev = _SEVERITY_MAP.get(result.severity, 1)
    sig_id = f"IF-{result.severity[:3]}-{int(result.score * 100):03d}"
    name = event.get("event_type") or "AnomalyDetected"

    # Extension key-value pairs (space-separated, values must escape = and \)
    ext = _build_extension(event, result)

    return (
        f"CEF:0|{_VENDOR}|{_PRODUCT}|{_VERSION}|{sig_id}|{name}|{cef_sev}|{ext}"
    )


def _build_extension(event: dict, result: ScoringResult) -> str:
    """Build the CEF extension key=value string."""

    def esc(val: Any) -> str:
        """Escape = and \ in CEF extension values."""
        return str(val).replace("\\", "\\\\").replace("=", "\\=")

    now = datetime.utcnow().strftime("%b %d %Y %H:%M:%S")

    pairs: list[tuple[str, Any]] = [
        ("rt", now),
        ("src", event.get("source_ip", "unknown")),
        ("suser", event.get("user", "unknown")),
        ("cs1", round(result.score, 4)),          # Anomaly score
        ("cs1Label", "AnomalyScore"),
        ("cs2", result.severity),
        ("cs2Label", "Severity"),
        ("cn1", event.get("bytes_sent", 0)),
        ("cn1Label", "BytesSent"),
        ("cn2", event.get("failed_auth_count", 0)),
        ("cn2Label", "FailedAuths"),
        ("cn3", event.get("geo_distance_km", 0)),
        ("cn3Label", "GeoDistanceKm"),
        ("outcome", "anomaly" if result.is_anomaly else "normal"),
    ]

    return " ".join(f"{k}={esc(v)}" for k, v in pairs)


def parse_cef(cef_string: str) -> dict[str, Any]:
    """
    Parse a CEF string back into a structured dict.
    Useful for unit testing and SIEM ingestion validation.
    """
    try:
        header, _, ext_str = cef_string.partition("|")
        parts = cef_string.split("|", 8)
        if len(parts) < 8:
            return {"error": "invalid_cef", "raw": cef_string}

        ext_pairs: dict[str, str] = {}
        for kv in parts[7].split(" "):
            if "=" in kv:
                k, _, v = kv.partition("=")
                ext_pairs[k] = v.replace("\\=", "=").replace("\\\\", "\\")

        return {
            "version": parts[0].replace("CEF:", ""),
            "vendor": parts[1],
            "product": parts[2],
            "device_version": parts[3],
            "signature_id": parts[4],
            "name": parts[5],
            "severity": int(parts[6]),
            "extension": ext_pairs,
        }
    except Exception as exc:
        return {"error": str(exc), "raw": cef_string}
