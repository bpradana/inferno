from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import api


class DummySignature:
    def model_dump(self):
        return {"inputs": [], "outputs": []}


class DummyRepo:
    def __init__(self):
        self.active: dict[str, int | None] = {}
        self._list_map: dict[str, list[int]] = {}
        self.get_calls: list[tuple[str, int | None]] = []

    def get(self, name: str, version: int | None = None):
        self.get_calls.append((name, version))
        return SimpleNamespace(
            cfg=SimpleNamespace(name=name, version=42, signature=DummySignature())
        )

    def list(self):
        return {name: list(versions) for name, versions in self._list_map.items()}


@pytest.fixture
def dummy_server(monkeypatch):
    repo = DummyRepo()
    server_obj = SimpleNamespace(repo=repo)

    class DummyServer:
        @classmethod
        def instance(cls):
            return server_obj

    monkeypatch.setattr(api, "Server", DummyServer)
    return server_obj


def test_model_info_uses_repo_get(dummy_server):
    result = api.model_info("alpha")
    assert result == {
        "name": "alpha",
        "version": 42,
        "signature": {"inputs": [], "outputs": []},
    }
    assert dummy_server.repo.get_calls == [("alpha", None)]


def test_active_model_version_success(dummy_server):
    repo = dummy_server.repo
    repo.active = {"alpha": 2}
    repo._list_map = {"alpha": [2, 1]}

    result = api.active_model_version("alpha")
    assert result == {
        "name": "alpha",
        "active_version": 2,
        "is_loaded": True,
        "loaded_versions": [2, 1],
    }


def test_active_model_version_missing(dummy_server):
    repo = dummy_server.repo
    repo.active = {}
    repo._list_map = {}

    with pytest.raises(HTTPException) as exc:
        api.active_model_version("ghost")

    assert exc.value.status_code == 404
    assert "active version" in exc.value.detail
