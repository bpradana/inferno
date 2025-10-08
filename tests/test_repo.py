from pathlib import Path

import pytest
import yaml

from app.repo import ModelRepository


MODEL_TEMPLATE = {
    "format": "python",
    "entrypoint": "model:load_model",
    "signature": {
        "inputs": [
            {"name": "tokens", "dtype": "float32", "shape": [4]},
        ],
        "outputs": [
            {"name": "probs", "dtype": "float32", "shape": [2]},
        ],
    },
    "codecs": {"default": "json"},
}


PY_MODEL = """
from torch import nn


class Identity(nn.Module):
    def forward(self, tokens):
        return {"probs": tokens}


def load_model(*, device: str):
    return Identity().to(device)
"""


def make_model(tmp: Path, name: str, version: int) -> Path:
    base = tmp / name / str(version)
    base.mkdir(parents=True, exist_ok=True)
    cfg = MODEL_TEMPLATE | {"name": name, "version": version}
    (base / "model.yaml").write_text(yaml.safe_dump(cfg))
    (base / "model.py").write_text(PY_MODEL)
    return base


def test_model_repository_discover_sets_latest_active(tmp_path):
    make_model(tmp_path, "alpha", 1)
    make_model(tmp_path, "alpha", 2)
    make_model(tmp_path, "beta", 3)

    repo = ModelRepository(str(tmp_path), device="cpu")
    repo.discover()

    active = repo.active
    assert active["alpha"] == 2
    assert active["beta"] == 3


def test_model_repository_load_and_lifecycle(tmp_path):
    make_model(tmp_path, "alpha", 1)
    make_model(tmp_path, "alpha", 2)

    repo = ModelRepository(str(tmp_path), device="cpu")
    repo.discover()

    repo.load("alpha", 2)
    assert ("alpha", 2) in repo.models
    assert repo.state_store.get_loaded()["alpha"] == [2]

    listed = repo.list()
    assert listed["alpha"] == [2]

    repo.unload("alpha", 2)
    assert ("alpha", 2) not in repo.models
    assert "alpha" not in repo.state_store.get_loaded()

    lm = repo.get("alpha", 2)
    assert lm.cfg.version == 2
    assert ("alpha", 2) in repo.models

    repo.drop_local("alpha", 2)
    assert ("alpha", 2) not in repo.models
    assert repo.state_store.get_loaded()["alpha"] == [2]
