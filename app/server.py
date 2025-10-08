from __future__ import annotations
import logging
from typing import Dict, Tuple
from app.config import settings
from app.repo import ModelRepository
from app.runtime import ModelRunner, _device_for
from app.state import InMemoryStateStore, RedisStateStore, ModelStateStore

log = logging.getLogger("server")


class Server:
    _inst = None

    @classmethod
    def instance(cls) -> "Server":
        if cls._inst is None:
            cls._inst = Server()
        return cls._inst

    def __init__(self):
        device = _device_for(settings.device)
        state_store = self._build_state_store()
        self.repo = ModelRepository(
            settings.repo_root, device=device, state_store=state_store
        )
        self.runners: Dict[Tuple[str, int], ModelRunner] = {}
        self.state_store = state_store

    async def start(self):
        self.repo.discover()
        if settings.preload:
            for name, version in list(self.repo.active.items()):
                self.register_runner(name, version)
        # start runners
        for r in self.runners.values():
            await r.start()

    async def stop(self):
        for r in self.runners.values():
            await r.stop()

    def register_runner(self, name: str, version: int):
        lm = self.repo.get(name, version)
        key = (name, version)
        if key not in self.runners:
            self.runners[key] = ModelRunner(self.repo, lm.cfg, lm)

    def unload_runner(self, name: str, version: int):
        key = (name, version)
        if key in self.runners:
            del self.runners[key]

    def get_runner(
        self, name: str, version: int | None = None
    ) -> ModelRunner | None:
        if version is None:
            version = self.repo.active.get(name)
        return self.runners.get((name, version))

    def _build_state_store(self) -> ModelStateStore:
        if settings.redis_url:
            return RedisStateStore(settings.redis_url, settings.redis_prefix)
        return InMemoryStateStore()
