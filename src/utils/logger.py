"""
src/utils/logger.py
Structured JSON logging using structlog.
All log output is machine-parseable for SIEM ingestion of the service itself.
"""

from __future__ import annotations

import logging
import sys

import structlog


def _add_module_name(logger, method_name, event_dict):
    """
    Custom processor: inject 'module' from the bound context key rather than
    relying on structlog.stdlib.add_logger_name, which requires a stdlib Logger
    and raises AttributeError when used with PrintLogger.
    """
    # 'module' is already bound via .bind(module=name) — nothing to do here.
    return event_dict


def get_logger(name: str) -> structlog.BoundLogger:
    """Return a structlog logger bound with the module name."""
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,       # adds "level" key
            _add_module_name,                     # safe no-op placeholder
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,          # allow reconfigure per module
    )
    # Bind module name into every log record emitted by this logger
    return structlog.get_logger().bind(module=name)  # type: ignore[return-value]
