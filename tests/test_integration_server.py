from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.server import Server


@pytest.fixture
def integration_env(tmp_path):
    repo_root = tmp_path / "models"
    source_models = Path(__file__).resolve().parents[1] / "models"
    shutil.copytree(
        source_models,
        repo_root,
        dirs_exist_ok=False,
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    original_repo_root = settings.repo_root
    original_preload = settings.preload
    original_device = settings.device
    original_redis_url = settings.redis_url
    original_state_reconcile_enabled = settings.state_reconcile_enabled

    settings.repo_root = str(repo_root)
    settings.preload = False
    settings.device = "cpu"
    settings.redis_url = None
    settings.state_reconcile_enabled = False

    Server._inst = None

    yield

    Server._inst = None

    settings.repo_root = original_repo_root
    settings.preload = original_preload
    settings.device = original_device
    settings.redis_url = original_redis_url
    settings.state_reconcile_enabled = original_state_reconcile_enabled


@pytest.fixture
def integration_client(integration_env):
    with TestClient(app) as client:
        yield client


def _predict_payload():
    return {
        "inputs": {
            "tokens": {
                "dtype": "int64",
                "shape": [2, 4],
                "data": [[1, 2, 3, 4], [4, 3, 2, 1]],
            },
            "mask": {
                "dtype": "int64",
                "shape": [2, 4],
                "data": [[1, 1, 1, 1], [1, 1, 1, 1]],
            },
        },
        "outputs": ["probs", "total"],
    }


def test_model_lifecycle_load_infer_unload(integration_client):
    model_name = "torchscript"
    server = Server.instance()

    listing = integration_client.get("/v1/models")
    assert listing.status_code == 200
    models = listing.json()["models"]
    assert models[model_name]["active_version"] == 2
    assert models[model_name]["loaded_versions"] == []
    assert models[model_name]["is_active_loaded"] is False

    payload = _predict_payload()
    missing_runner = integration_client.post(
        f"/v1/models/{model_name}:predict", json=payload
    )
    assert missing_runner.status_code == 404

    loaded_v1 = integration_client.post(
        "/v1/models:load", json={"name": model_name, "version": 1}
    )
    assert loaded_v1.status_code == 200
    assert loaded_v1.json() == {"loaded": True}
    server = Server.instance()
    assert (model_name, 1) in server.runners

    listing = integration_client.get("/v1/models")
    models = listing.json()["models"]
    assert models[model_name]["active_version"] == 1
    assert models[model_name]["loaded_versions"] == [1]
    assert models[model_name]["is_active_loaded"] is True

    infer_v1 = integration_client.post(f"/v1/models/{model_name}:predict", json=payload)
    assert infer_v1.status_code == 200
    outputs_v1 = infer_v1.json()["outputs"]
    assert set(outputs_v1.keys()) == {"probs", "total"}
    assert outputs_v1["probs"]["dtype"] == "float32"
    assert outputs_v1["total"]["dtype"] == "float32"
    assert isinstance(outputs_v1["probs"]["data"], list)
    assert isinstance(outputs_v1["total"]["data"], list)

    loaded_v2 = integration_client.post(
        "/v1/models:load", json={"name": model_name, "version": 2}
    )
    assert loaded_v2.status_code == 200
    assert loaded_v2.json() == {"loaded": True}
    server = Server.instance()
    assert (model_name, 1) in server.runners
    assert (model_name, 2) in server.runners

    listing = integration_client.get("/v1/models")
    models = listing.json()["models"]
    assert models[model_name]["active_version"] == 2
    assert models[model_name]["loaded_versions"] == [2, 1]
    assert models[model_name]["is_active_loaded"] is True

    infer_v2 = integration_client.post(f"/v1/models/{model_name}:predict", json=payload)
    assert infer_v2.status_code == 200
    outputs_v2 = infer_v2.json()["outputs"]
    assert set(outputs_v2.keys()) == {"probs", "total"}
    assert outputs_v2["probs"]["dtype"] == "float32"
    assert outputs_v2["total"]["dtype"] == "float32"
    assert outputs_v2["probs"]["data"]
    assert outputs_v2["total"]["data"]

    explicit_v1_runner = server.get_runner(model_name, 1)
    active_runner = server.get_runner(model_name)
    assert explicit_v1_runner is not None
    assert active_runner is server.get_runner(model_name, 2)

    unloaded_v1 = integration_client.post(
        "/v1/models:unload", json={"name": model_name, "version": 1}
    )
    assert unloaded_v1.status_code == 200
    assert unloaded_v1.json() == {"unloaded": True}
    server = Server.instance()
    assert (model_name, 1) not in server.runners
    assert (model_name, 2) in server.runners

    listing = integration_client.get("/v1/models")
    models = listing.json()["models"]
    assert models[model_name]["active_version"] == 2
    assert models[model_name]["loaded_versions"] == [2]
    assert models[model_name]["is_active_loaded"] is True

    unloaded_v2 = integration_client.post(
        "/v1/models:unload", json={"name": model_name, "version": 2}
    )
    assert unloaded_v2.status_code == 200
    assert unloaded_v2.json() == {"unloaded": True}
    server = Server.instance()
    assert (model_name, 2) not in server.runners

    listing = integration_client.get("/v1/models")
    models = listing.json()["models"]
    assert models[model_name]["active_version"] == 2
    assert models[model_name]["loaded_versions"] == []
    assert models[model_name]["is_active_loaded"] is False

    missing_again = integration_client.post(
        f"/v1/models/{model_name}:predict", json=payload
    )
    assert missing_again.status_code == 404
