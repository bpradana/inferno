from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_predict_toy():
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
    r = client.post("/v1/models/toy:predict", json=body)
    assert r.status_code == 200
    j = r.json()
    assert "outputs" in j and "probs" in j["outputs"][0]
