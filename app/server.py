from __future__ import annotations
import asyncio
import logging
from contextlib import suppress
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
        self._reconcile_task: asyncio.Task | None = None

    async def start(self):
        self.repo.discover()
        if settings.preload:
            for name, version in list(self.repo.active.items()):
                self.register_runner(name, version)
        # start runners
        for r in self.runners.values():
            await r.start()
        if self._should_run_reconciler():
            await self._reconcile_once()
            self._reconcile_task = asyncio.create_task(self._reconcile_loop())

    async def stop(self):
        if self._reconcile_task:
            self._reconcile_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._reconcile_task
            self._reconcile_task = None
        for r in self.runners.values():
            await r.stop()

    def register_runner(self, name: str, version: int):
        lm = self.repo.get(name, version)
        key = (name, version)
        if key in self.runners:
            return False
        self.runners[key] = ModelRunner(self.repo, lm.cfg, lm)
        return True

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

    def _should_run_reconciler(self) -> bool:
        return bool(settings.redis_url) and settings.state_reconcile_enabled

    async def _reconcile_loop(self):
        interval = max(0.5, float(settings.state_reconcile_interval_s))
        while True:
            try:
                await self._reconcile_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("background reconciliation failed")
            await asyncio.sleep(interval)

    async def _reconcile_once(self):
        desired = self.repo.list()
        active_map = self.repo.active
        for name, version in active_map.items():
            if version is None:
                continue
            versions = desired.setdefault(name, [])
            if version not in versions:
                versions.append(version)
        canonical: Dict[str, list[int]] = {}
        for name, versions in desired.items():
            canonical[name] = sorted(set(versions), reverse=True)

        # ensure desired runners are present
        for name, versions in canonical.items():
            for version in versions:
                key = (name, version)
                if key not in self.runners:
                    try:
                        created = self.register_runner(name, version)
                        if created:
                            runner = self.runners.get(key)
                            if runner:
                                await runner.start()
                                log.info(
                                    "reconciled runner start model=%s version=%s",
                                    name,
                                    version,
                                )
                    except Exception:
                        log.exception(
                            "failed to start runner during reconciliation model=%s version=%s",
                            name,
                            version,
                        )
                        self.unload_runner(name, version)
                        self.repo.drop_local(name, version)

        # remove runners that are no longer desired
        for (name, version), runner in list(self.runners.items()):
            desired_versions = canonical.get(name, [])
            if version not in desired_versions:
                try:
                    await runner.stop()
                finally:
                    self.unload_runner(name, version)
                    self.repo.drop_local(name, version)
                    log.info(
                        "reconciled runner stop model=%s version=%s",
                        name,
                        version,
                    )
