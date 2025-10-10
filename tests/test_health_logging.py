import json
import logging
import sys

from app import health, logging as logging_module
from app.metrics import READY


def test_health_endpoints_reflect_ready_state():
    READY.set(0)
    assert health.live() == {"status": "ok"}
    assert health.ready() == {"ready": False}

    READY.set(1)
    assert health.ready() == {"ready": True}

    READY.set(0)


def test_json_formatter_includes_exception_details():
    formatter = logging_module.JsonFormatter()

    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.getLogger("json").makeRecord(
            name="json",
            level=logging.ERROR,
            fn=__file__,
            lno=42,
            msg="failure",
            args=(),
            exc_info=sys.exc_info(),
        )

    payload = json.loads(formatter.format(record))
    assert payload["level"] == "ERROR"
    assert payload["msg"] == "failure"
    assert "ValueError" in payload["exc_info"]


def test_configure_logging_installs_json_formatter():
    root = logging.getLogger()
    existing_handlers = list(root.handlers)
    for handler in existing_handlers:
        root.removeHandler(handler)

    logging_module.configure_logging(logging.DEBUG)
    assert root.handlers, "expected at least one handler"
    assert isinstance(root.handlers[0].formatter, logging_module.JsonFormatter)

    for handler in list(root.handlers):
        root.removeHandler(handler)
    for handler in existing_handlers:
        root.addHandler(handler)
