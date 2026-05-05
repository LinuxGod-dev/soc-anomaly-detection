"""
src/utils/siem_connector.py
Output connectors for major SIEM platforms.

Supported targets
-----------------
- Splunk HEC (HTTP Event Collector)
- Elastic Bulk API / ECS JSON
- Microsoft Sentinel Log Analytics REST API
- IBM QRadar Syslog (CEF over TCP/UDP)

Usage
-----
    connector = SIEMConnector.from_config("config/siem_config.yaml")
    connector.forward(cef_string, event, result)
"""

from __future__ import annotations

import json
import socket
import logging
from pathlib import Path
from typing import Any

import requests
import yaml

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SIEMConnector:
    """
    Routes CEF alerts to one or more configured SIEM destinations.
    Failures are logged but do not raise — the scoring pipeline must
    remain available even when a downstream SIEM is unreachable.
    """

    def __init__(self, config: dict):
        self._config = config
        self._enabled = [k for k, v in config.items() if v.get("enabled", False)]
        logger.info("siem_connector.init", enabled=self._enabled)

    @classmethod
    def from_config(cls, path: str | Path) -> "SIEMConnector":
        path = Path(path)
        with open(path) as f:
            cfg = yaml.safe_load(f)
        return cls(cfg.get("siem_output", {}))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def forward(
        self,
        cef_string: str,
        event: dict[str, Any],
        result_score: float,
        result_severity: str,
    ) -> dict[str, bool]:
        """
        Forward an alert to all enabled SIEM destinations.

        Returns
        -------
        dict mapping destination name → success bool
        """
        outcomes: dict[str, bool] = {}
        for dest in self._enabled:
            cfg = self._config[dest]
            try:
                if dest == "splunk":
                    outcomes[dest] = self._splunk_hec(cfg, event, result_score, result_severity)
                elif dest == "elastic":
                    outcomes[dest] = self._elastic_bulk(cfg, event, result_score, result_severity)
                elif dest == "sentinel":
                    outcomes[dest] = self._sentinel(cfg, cef_string)
                elif dest == "qradar":
                    outcomes[dest] = self._qradar_syslog(cfg, cef_string)
                else:
                    logger.warning("siem_connector.unknown_dest", dest=dest)
                    outcomes[dest] = False
            except Exception as exc:
                logger.error("siem_connector.error", dest=dest, error=str(exc))
                outcomes[dest] = False

        return outcomes

    # ------------------------------------------------------------------
    # Splunk HEC
    # ------------------------------------------------------------------

    def _splunk_hec(
        self,
        cfg: dict,
        event: dict,
        score: float,
        severity: str,
    ) -> bool:
        payload = {
            "index": cfg.get("index", "security_anomalies"),
            "sourcetype": "soc:anomaly",
            "event": {
                **event,
                "anomaly_score": score,
                "severity": severity,
                "model": "IsolationForest",
            },
        }
        resp = requests.post(
            f"{cfg['url']}/services/collector/event",
            headers={"Authorization": f"Splunk {cfg['token']}"},
            json=payload,
            timeout=5,
            verify=cfg.get("ssl_verify", True),
        )
        resp.raise_for_status()
        logger.debug("splunk.hec.ok", status=resp.status_code)
        return True

    # ------------------------------------------------------------------
    # Elastic Bulk API (ECS-compatible)
    # ------------------------------------------------------------------

    def _elastic_bulk(
        self,
        cfg: dict,
        event: dict,
        score: float,
        severity: str,
    ) -> bool:
        index = cfg.get("index", "soc-anomalies")
        doc = {
            "@timestamp": event.get("timestamp"),
            "source": {"ip": event.get("source_ip")},
            "user": {"name": event.get("user")},
            "event": {"kind": "alert", "category": "intrusion_detection"},
            "threat": {"anomaly_score": score, "severity": severity},
            "network": {
                "bytes_sent": event.get("bytes_sent", 0),
                "bytes_recv": event.get("bytes_recv", 0),
            },
        }
        action = json.dumps({"index": {"_index": index}})
        body = f"{action}\n{json.dumps(doc)}\n"

        resp = requests.post(
            f"{cfg['url']}/_bulk",
            headers={"Content-Type": "application/x-ndjson"},
            auth=(cfg.get("username", ""), cfg.get("password", "")),
            data=body,
            timeout=5,
        )
        resp.raise_for_status()
        return True

    # ------------------------------------------------------------------
    # Microsoft Sentinel (Log Analytics REST API)
    # ------------------------------------------------------------------

    def _sentinel(self, cfg: dict, cef_string: str) -> bool:
        """
        Forward via the Azure Monitor HTTP Data Collector API.
        Requires workspace_id and shared_key in config.
        """
        import base64
        import hashlib
        import hmac
        from datetime import datetime, timezone

        workspace_id = cfg["workspace_id"]
        shared_key = cfg["shared_key"]
        log_type = cfg.get("log_type", "SOCAnomalyDetection")
        body = json.dumps([{"CEF": cef_string}])
        date = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
        content_length = len(body)

        string_to_hash = f"POST\n{content_length}\napplication/json\nx-ms-date:{date}\n/api/logs"
        bytes_to_hash = string_to_hash.encode("utf-8")
        decoded_key = base64.b64decode(shared_key)
        encoded_hash = base64.b64encode(
            hmac.new(decoded_key, bytes_to_hash, digestmod=hashlib.sha256).digest()
        ).decode("utf-8")
        signature = f"SharedKey {workspace_id}:{encoded_hash}"

        resp = requests.post(
            f"https://{workspace_id}.ods.opinsights.azure.com/api/logs?api-version=2016-04-01",
            headers={
                "Content-Type": "application/json",
                "Authorization": signature,
                "Log-Type": log_type,
                "x-ms-date": date,
            },
            data=body,
            timeout=10,
        )
        resp.raise_for_status()
        return True

    # ------------------------------------------------------------------
    # IBM QRadar — CEF over TCP syslog
    # ------------------------------------------------------------------

    def _qradar_syslog(self, cfg: dict, cef_string: str) -> bool:
        host = cfg["host"]
        port = int(cfg.get("port", 514))
        proto = cfg.get("protocol", "tcp").lower()
        msg = f"<14>{cef_string}\n".encode("utf-8")

        if proto == "tcp":
            with socket.create_connection((host, port), timeout=5) as sock:
                sock.sendall(msg)
        else:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.sendto(msg, (host, port))

        logger.debug("qradar.syslog.ok", host=host, port=port)
        return True
