#!/usr/bin/env python3
"""Locust-based load testing for Inferno prediction endpoints."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from locust import HttpUser, between, events, task

DEFAULT_PAYLOAD_SHAPES: dict[str, Any] = {
    "inputs": {
        # Define the expected shapes; the runtime stacks requests to add the batch dim.
        "user_features": {"dtype": "float32", "shape": [1, 128]},
        "item_features": {"dtype": "float32", "shape": [1, 256]},
    },
    "outputs": ["scores"],
}

JSON_HEADERS = {"Content-Type": "application/json", "Accept": "application/json"}


@dataclass(slots=True)
class TestConfig:
    model_name: str = "session_ranker"
    model_version: int | None = None
    payload_bytes: bytes = b"{}"
    verify_response: bool = False
    load_model: bool = False
    warmup: int = 0
    timeout: float = 5.0
    payload_path: Path | None = None


CONFIG = TestConfig()


def random_vector(length: int) -> list[float]:
    # Generate floats in [0, 1); sufficient for load testing variability.
    return [random.random() for _ in range(length)]


def random_payload() -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    for name, meta in DEFAULT_PAYLOAD_SHAPES["inputs"].items():
        inputs[name] = {
            "dtype": meta["dtype"],
            "shape": list(meta["shape"]),
            "data": [random_vector(meta["shape"][1])],
        }
    return {"inputs": inputs, "outputs": list(DEFAULT_PAYLOAD_SHAPES["outputs"])}


def load_payload(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise SystemExit(f"failed to read payload file: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"payload file is not valid JSON: {exc}") from exc


def serialize_payload(payload: dict[str, Any]) -> bytes:
    try:
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"payload is not JSON serializable: {exc}") from exc


def next_payload_bytes() -> bytes:
    if CONFIG.payload_path is None:
        return serialize_payload(random_payload())
    return CONFIG.payload_bytes


def post_json(url: str, body: bytes, timeout: float) -> tuple[int | None, str | None]:
    req = Request(url, data=body, headers=JSON_HEADERS)
    try:
        with urlopen(req, timeout=timeout) as resp:
            resp.read()
            return resp.status, None
    except HTTPError as exc:
        payload = exc.read().decode("utf-8", errors="replace")[:240]
        return exc.code, payload
    except URLError as exc:
        reason = getattr(exc, "reason", exc)
        return None, str(reason)
    except Exception as exc:  # pragma: no cover - unexpected transport issues
        return None, str(exc)


@events.init_command_line_parser.add_listener
def _(parser) -> None:
    parser.add_argument(
        "--model-name",
        default="session_ranker",
        help="Target model name (default: %(default)s)",
    )
    parser.add_argument(
        "--model-version", type=int, help="Model version to load before testing"
    )
    parser.add_argument(
        "--payload-file",
        type=Path,
        help="Optional JSON file containing the request payload",
    )
    parser.add_argument(
        "--verify-response",
        action="store_true",
        help="Fail requests that do not include outputs",
    )
    parser.add_argument(
        "--load-model",
        action="store_true",
        help="Issue a model load call before the test starts",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Number of warmup requests to run before spawning users",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=5.0,
        help="Request timeout in seconds (default: %(default)s)",
    )


@events.init.add_listener
def _(environment, **_kwargs) -> None:
    options = environment.parsed_options
    CONFIG.model_name = options.model_name
    CONFIG.model_version = options.model_version
    CONFIG.verify_response = options.verify_response
    CONFIG.load_model = options.load_model
    CONFIG.warmup = max(0, options.warmup)
    CONFIG.timeout = options.request_timeout
    CONFIG.payload_path = options.payload_file

    if CONFIG.payload_path is not None:
        payload = load_payload(CONFIG.payload_path)
        CONFIG.payload_bytes = serialize_payload(payload)


@events.test_start.add_listener
def _(environment, **_kwargs) -> None:
    base_url = (environment.host or "").rstrip("/")
    if not base_url:
        print(
            "[locust] --host (or HttpUser.host) must be provided for warmup/model loading"
        )
        return

    predict_url = f"{base_url}/v1/models/{CONFIG.model_name}:predict"

    if CONFIG.load_model:
        if CONFIG.model_version is None:
            raise SystemExit("--model-version is required when using --load-model")
        load_url = f"{base_url}/v1/models:load"
        body = serialize_payload(
            {"name": CONFIG.model_name, "version": CONFIG.model_version}
        )
        print(
            f"[locust] Loading model '{CONFIG.model_name}' version {CONFIG.model_version}..."
        )
        status, detail = post_json(load_url, body, CONFIG.timeout)
        if status != 200:
            message = f"failed to load model: status={status} detail={detail}"
            print(f"[locust] {message}")
            environment.runner.quit()  # stop the test early
            raise SystemExit(message)
        print("[locust] Model load succeeded.")

    if CONFIG.warmup:
        print(f"[locust] Running {CONFIG.warmup} warmup request(s)...")
        for idx in range(1, CONFIG.warmup + 1):
            body = next_payload_bytes()
            status, detail = post_json(predict_url, body, CONFIG.timeout)
            marker = "ok" if status and 200 <= status < 300 else "fail"
            detail_text = "" if not detail else f" ({detail})"
            print(
                f"  warmup {idx}/{CONFIG.warmup}: {marker}"
                f" (status={status if status is not None else 'ERR'}){detail_text}"
            )
        print("[locust] Warmup phase complete.\n")


class InfernoUser(HttpUser):
    host = "http://127.0.0.1:8000"
    wait_time = between(0, 0)

    @task
    def predict(self) -> None:
        path = f"/v1/models/{CONFIG.model_name}:predict"
        body = next_payload_bytes()
        with self.client.post(
            path,
            data=body,
            headers=JSON_HEADERS,
            timeout=CONFIG.timeout,
            name="/v1/models:predict",
            catch_response=True,
        ) as response:
            if response.status_code >= 400:
                response.failure(f"HTTP {response.status_code}")
                return

            if not CONFIG.verify_response:
                response.success()
                return

            try:
                payload = response.json()
            except ValueError as exc:
                response.failure(f"invalid JSON: {exc}")
                return

            outputs = payload.get("outputs")
            if not isinstance(outputs, dict) or not outputs:
                response.failure("response missing outputs")
                return

            response.success()
