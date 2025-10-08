import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_predict_toy(client):
    body = {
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
    r = client.post("/v1/models/torchscript:predict", json=body)
    assert r.status_code == 200
    j = r.json()
    assert "outputs" in j and "probs" in j["outputs"]


def test_missing_required_input(client):
    body = {
        "inputs": {
            "mask": {
                "dtype": "int64",
                "shape": [2, 4],
                "data": [[1, 1, 1, 1], [1, 1, 1, 1]],
            }
        }
    }
    r = client.post("/v1/models/torchscript:predict", json=body)
    assert r.status_code == 422
    assert "Missing required input(s): tokens" in r.json()["detail"]


def test_unexpected_input_name(client):
    body = {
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
            "junk": {
                "dtype": "int64",
                "shape": [2, 4],
                "data": [[0, 0, 0, 0], [0, 0, 0, 0]],
            },
        }
    }
    r = client.post("/v1/models/torchscript:predict", json=body)
    assert r.status_code == 422
    assert "Unexpected input(s) provided: junk" in r.json()["detail"]


def test_invalid_dtype_message(client):
    body = {
        "inputs": {
            "tokens": {
                "dtype": "float16",
                "shape": [2, 4],
                "data": [[1, 2, 3, 4], [4, 3, 2, 1]],
            }
        }
    }
    r = client.post("/v1/models/torchscript:predict", json=body)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert any("unsupported dtype 'float16'" in err.get("msg", "") for err in detail)


def test_shape_mismatch_message(client):
    body = {
        "inputs": {
            "tokens": {
                "dtype": "int64",
                "shape": [2, 4],
                "data": [[1, 2, 3, 4]],  # only one row instead of two
            }
        }
    }
    r = client.post("/v1/models/torchscript:predict", json=body)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert any(
        "dimension 0 expects exactly 2 items" in err.get("msg", "") for err in detail
    )
