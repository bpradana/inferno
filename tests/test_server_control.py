from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app import server as server_module
from app.config import settings


class FakeSignature:
    def model_dump(self) -> dict[str, object]:
        return {"inputs": [], "outputs": []}


class FakeLoadedModel(SimpleNamespace):
    def __init__(self, name: str, version: int):
        super().__init__(
            cfg=SimpleNamespace(
                name=name,
                version=version,
                signature=FakeSignature(),
            )
        )


class FakeRepo:
    last_created: "FakeRepo | None" = None

    def __init__(
        self, root: str, device: str, state_store
    ):  # pragma: no cover - constructor wiring
        self.root = root
        self.device = device
        self.state_store = state_store
        self.discover_calls = 0
        self.active: dict[str, int | None] = {}
        self._list_map: dict[str, list[int]] = {}
        self.loaded_models: dict[tuple[str, int], FakeLoadedModel] = {}
        self.dropped: list[tuple[str, int]] = []
        FakeRepo.last_created = self

    def discover(self) -> None:
        self.discover_calls += 1

    def list(self) -> dict[str, list[int]]:
        return {k: list(v) for k, v in self._list_map.items()}

    def get(self, name: str, version: int | None = None) -> FakeLoadedModel:
        if version is None:
            version = self.active.get(name)
            if version is None:
                raise KeyError(name)
        return self.loaded_models[(name, version)]

    def drop_local(self, name: str, version: int) -> None:
        self.dropped.append((name, version))

    def load(
        self, name: str, version: int
    ) -> None:  # pragma: no cover - unused in assertions
        self.loaded_models.setdefault((name, version), FakeLoadedModel(name, version))

    def unload(
        self, name: str, version: int
    ) -> None:  # pragma: no cover - unused in assertions
        self.loaded_models.pop((name, version), None)


class DummyRunner:
    fail_versions: set[int] = set()

    def __init__(self, repo, cfg, model):  # pragma: no cover - init glue
        self.repo = repo
        self.cfg = cfg
        self.model = model
        self.started = False
        self.stopped = False
        self.predict_calls: list[tuple[dict[str, object], int | None]] = []

    async def start(self) -> None:
        if self.cfg.version in self.fail_versions:
            raise RuntimeError("boom")
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def predict(
        self, payload: dict[str, object], timeout_ms: int | None
    ):  # pragma: no cover - helper
        self.predict_calls.append((payload, timeout_ms))
        return payload


def test_server_reconcile_manages_runners(monkeypatch):
    monkeypatch.setattr(settings, "repo_root", "/tmp/repo")
    monkeypatch.setattr(settings, "preload", True)
    monkeypatch.setattr(settings, "redis_url", None)
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "state_reconcile_enabled", False)

    monkeypatch.setattr(server_module, "ModelRepository", FakeRepo)
    monkeypatch.setattr(server_module, "ModelRunner", DummyRunner)
    monkeypatch.setattr(server_module, "_device_for", lambda value: value)

    server_module.Server._inst = None
    server = server_module.Server.instance()
    repo = FakeRepo.last_created
    assert repo is not None

    repo.active = {"alpha": 2}
    repo._list_map = {"alpha": [3]}
    repo.loaded_models = {
        ("alpha", 2): FakeLoadedModel("alpha", 2),
        ("alpha", 3): FakeLoadedModel("alpha", 3),
    }

    async def exercise():
        await server.start()
        assert repo.discover_calls == 1
        runner_v2 = server.get_runner("alpha", 2)
        assert runner_v2 is not None and runner_v2.started

        await server._reconcile_once()
        runner_v3 = server.get_runner("alpha", 3)
        assert runner_v3 is not None and runner_v3.started

        repo._list_map = {"alpha": [3]}
        repo.active = {"alpha": 3}

        await server._reconcile_once()
        assert ("alpha", 2) not in server.runners
        assert runner_v2.stopped
        assert ("alpha", 2) in repo.dropped

        DummyRunner.fail_versions = {4}
        repo._list_map = {"alpha": [4]}
        repo.active = {}
        repo.loaded_models[("alpha", 4)] = FakeLoadedModel("alpha", 4)

        await server._reconcile_once()
        assert ("alpha", 4) not in server.runners
        assert ("alpha", 4) in repo.dropped

        await server.stop()

    asyncio.run(exercise())


def test_server_start_stop_respects_background(monkeypatch):
    monkeypatch.setattr(settings, "repo_root", "/tmp/repo")
    monkeypatch.setattr(settings, "preload", False)
    monkeypatch.setattr(settings, "redis_url", "redis://localhost")
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "state_reconcile_enabled", True)

    monkeypatch.setattr(server_module, "ModelRepository", FakeRepo)
    monkeypatch.setattr(server_module, "ModelRunner", DummyRunner)
    monkeypatch.setattr(server_module, "_device_for", lambda value: value)

    server_module.Server._inst = None
    server = server_module.Server.instance()
    repo = FakeRepo.last_created
    assert repo is not None
    repo._list_map = {}

    # prevent real asyncio task creation to keep test deterministic
    created_tasks = []

    async def fake_reconcile_once():
        return None

    async def fake_reconcile_loop():
        return None

    real_create_task = asyncio.create_task

    def fake_create_task(coro):
        task = real_create_task(coro)
        created_tasks.append(task)
        return task

    monkeypatch.setattr(server, "_reconcile_once", fake_reconcile_once)
    monkeypatch.setattr(server, "_reconcile_loop", fake_reconcile_loop)
    monkeypatch.setattr(server_module.asyncio, "create_task", fake_create_task)

    async def exercise():
        await server.start()
        assert created_tasks, "expected reconcile loop to be scheduled"

        await server.stop()
        assert not server.runners
        assert server._reconcile_task is None

    asyncio.run(exercise())
