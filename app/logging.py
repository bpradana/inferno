"""Structured logging utilities for the Inferno services.

The module configures Python logging to emit JSON-formatted records that are
friendly to log aggregation systems such as Elasticsearch or Loki.
"""

import logging
import json
import sys
import time


class JsonFormatter(logging.Formatter):
    """A formatter that renders log records as structured JSON payloads."""

    def format(self, record: logging.LogRecord) -> str:
        """Render the provided ``LogRecord`` instance to a JSON string.

        Args:
            record: Log record to serialize.

        Returns:
            JSON-formatted string representation of the record.
        """
        base = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "msg": record.getMessage(),
            "logger": record.name,
        }
        if record.exc_info:
            base["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(base, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure the root logger with a JSON formatter on stdout.

    Args:
        level: Minimum logging level to emit. Defaults to ``logging.INFO``.
    """
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[h])
