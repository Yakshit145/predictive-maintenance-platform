"""Structured JSON logging for the simulator service (matches backend log format)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any


class SimulatorJsonFormatter(logging.Formatter):
    _EXTRA_KEYS = (
        "event",
        "request_id",
        "machine_code",
        "session_id",
        "source_engine_id",
        "cycle",
        "status_code",
        "error_code",
        "duration_ms",
        "stats",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "service": "simulator",
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in self._EXTRA_KEYS:
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_simulator_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(SimulatorJsonFormatter())
    root.handlers = [handler]
