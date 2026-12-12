"""Structured JSON logging correlated with OpenTelemetry trace IDs."""

import logging
from collections.abc import MutableMapping
from typing import Any, cast

import structlog

from app.observability.tracing import current_trace_id_hex


def _inject_trace_id(
    _logger: Any,
    _method: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    event_dict.setdefault("trace_id", current_trace_id_hex())
    return event_dict


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog for JSON structured output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", level=numeric_level)
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.add_log_level,
            _inject_trace_id,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "llm-agentic-graphrag") -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    return cast(structlog.stdlib.BoundLogger, structlog.get_logger(name))
