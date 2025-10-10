"""Application server coordination layer managing runners and state.

The server encapsulates model repository management, runner lifecycle control,
and state reconciliation with optional Redis-backed persistence.
"""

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
    """Singleton service coordinator responsible for model runners.

    Attributes:
        repo: Model repository used to manage configurations and artifacts.
        runners: Mapping of ``(name, version)`` pairs to active runners.
        state_store: Persistence layer for active and loaded state tracking.
        _reconcile_task: Background task handle when reconciliation is enabled.
    """

    _inst = None

    @classmethod
    def instance(cls) -> "Server":
        """Return the singleton server instance, creating it on first use.

        Returns:
            Singleton ``Server`` instance.
        """
        if cls._inst is None:
            cls._inst = Server()
        return cls._inst

    def __init__(self):
        """Initialize the server with repository and state store instances."""
        device = _device_for(settings.device)
        state_store = self._build_state_store()
        self.repo = ModelRepository(
            settings.repo_root, device=device, state_store=state_store
        )
        self.runners: Dict[Tuple[str, int], ModelRunner] = {}
        self.state_store = state_store
        self._reconcile_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Start the repository runners and background reconciliation.

        Returns:
            None.
        """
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

    async def stop(self) -> None:
        """Gracefully stop reconciliation and all registered runners.

        Returns:
            None.
        """
        if self._reconcile_task:
            self._reconcile_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._reconcile_task
            self._reconcile_task = None
        for r in self.runners.values():
            await r.stop()

    def register_runner(self, name: str, version: int):
        """Ensure a runner exists for the provided model version.

        Args:
            name: Model identifier.
            version: Version number to register.

        Returns:
            ``True`` if a new runner was created, ``False`` if one already existed.
        """
        lm = self.repo.get(name, version)
        key = (name, version)
        if key in self.runners:
            return False
        self.runners[key] = ModelRunner(self.repo, lm.cfg, lm)
        return True

    def unload_runner(self, name: str, version: int):
        """Remove a runner from the server without changing repository state.

        Args:
            name: Model identifier.
            version: Version number associated with the runner to remove.
        """
        key = (name, version)
        if key in self.runners:
            del self.runners[key]

    def get_runner(self, name: str, version: int | None = None) -> ModelRunner | None:
        """Fetch a runner for the requested model, defaulting to the active version.

        Args:
            name: Model identifier.
            version: Specific version desired; defaults to the active version.

        Returns:
            ``ModelRunner`` instance or ``None`` if not available.
        """
        if version is None:
            version = self.repo.active.get(name)
        return self.runners.get((name, version))

    def _build_state_store(self) -> ModelStateStore:
        """Create an appropriate state store based on current settings.

        Returns:
            ``ModelStateStore`` implementation selected from configuration.
        """
        if settings.redis_url:
            return RedisStateStore(settings.redis_url, settings.redis_prefix)
        return InMemoryStateStore()

    def _should_run_reconciler(self) -> bool:
        """Return ``True`` when the background reconciler should be active.

        Returns:
            Boolean indicating whether reconciliation is enabled via settings.
        """
        return bool(settings.redis_url) and settings.state_reconcile_enabled

    async def _reconcile_loop(self):
        """Continuously reconcile the local runner state with external storage.

        Returns:
            None.
        """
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
        """Perform a single reconciliation pass of runners against desired state.

        Returns:
            None.
        """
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
