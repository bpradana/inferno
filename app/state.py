"""Persistence abstractions for tracking active and loaded model state."""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from typing import Dict, List

try:  # Optional dependency
    import redis  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - redis optional
    redis = None


class ModelStateStore(ABC):
    """Abstract contract for persisting active and loaded model information."""

    @abstractmethod
    def get_active(self) -> Dict[str, int]:
        """Return mapping of model names to active versions.

        Returns:
            Mapping where keys are model names and values are active version numbers.
        """

    @abstractmethod
    def set_active(self, name: str, version: int) -> None:
        """Persist the active version for the supplied model name.

        Args:
            name: Model identifier.
            version: Version number to mark as active.
        """

    @abstractmethod
    def get_loaded(self) -> Dict[str, List[int]]:
        """Return mapping of model names to loaded versions.

        Returns:
            Mapping where keys are model names and values are lists of loaded versions.
        """

    @abstractmethod
    def add_loaded(self, name: str, version: int) -> None:
        """Mark a model version as loaded in the backing store.

        Args:
            name: Model identifier.
            version: Version number to add to the loaded set.
        """

    @abstractmethod
    def remove_loaded(self, name: str, version: int) -> None:
        """Remove a model version from the loaded set.

        Args:
            name: Model identifier.
            version: Version number to remove from the loaded set.
        """


class InMemoryStateStore(ModelStateStore):
    """Thread-safe in-memory implementation of :class:`ModelStateStore`."""

    def __init__(self) -> None:
        self._active: Dict[str, int] = {}
        self._loaded: Dict[str, List[int]] = {}
        self._lock = threading.Lock()

    def get_active(self) -> Dict[str, int]:
        """Return a shallow copy of current active assignments.

        Returns:
            Mapping of model names to their active versions.
        """
        with self._lock:
            return dict(self._active)

    def set_active(self, name: str, version: int) -> None:
        """Set the active version for ``name``.

        Args:
            name: Model identifier being modified.
            version: Version number to mark as active.
        """
        with self._lock:
            self._active[name] = version

    def get_loaded(self) -> Dict[str, List[int]]:
        """Return loaded versions sorted in descending order per model.

        Returns:
            Mapping of model names to sorted lists of loaded versions.
        """
        with self._lock:
            return {k: sorted(v, reverse=True) for k, v in self._loaded.items()}

    def add_loaded(self, name: str, version: int) -> None:
        """Record that ``version`` is available for ``name``.

        Args:
            name: Model identifier being updated.
            version: Version number to add to the loaded list.
        """
        with self._lock:
            versions = self._loaded.setdefault(name, [])
            if version not in versions:
                versions.append(version)

    def remove_loaded(self, name: str, version: int) -> None:
        """Remove ``version`` for ``name`` if present.

        Args:
            name: Model identifier being updated.
            version: Version number to remove from the loaded list.
        """
        with self._lock:
            versions = self._loaded.get(name)
            if not versions:
                return
            try:
                versions.remove(version)
            except ValueError:
                return
            if not versions:
                del self._loaded[name]


class RedisStateStore(ModelStateStore):
    """Redis-backed implementation of :class:`ModelStateStore`."""

    def __init__(self, url: str, prefix: str) -> None:
        """Create a store that persists state under the provided key prefix.

        Args:
            url: Redis connection URL.
            prefix: Namespace prefix applied to Redis keys.

        Raises:
            RuntimeError: If the optional ``redis`` package is not installed.
        """
        if redis is None:
            raise RuntimeError(
                "redis package is not installed; install 'redis' to enable RedisStateStore"
            )
        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._active_key = f"{prefix}:active"
        self._loaded_key = f"{prefix}:loaded"

    def _load_json(self, key: str) -> Dict[str, int] | Dict[str, List[int]]:
        """Fetch and decode a JSON mapping from Redis, returning ``{}`` on error.

        Args:
            key: Redis key used to load the mapping.

        Returns:
            Mapping retrieved from Redis or an empty dict on failures.
        """
        data = self._client.get(key)
        if not data:
            return {}
        try:
            return json.loads(data)
        except json.JSONDecodeError:
            return {}

    def _dump_json(
        self, key: str, payload: Dict[str, int] | Dict[str, List[int]]
    ) -> None:
        """Serialize and store a mapping in Redis as JSON.

        Args:
            key: Redis key under which the mapping should be stored.
            payload: Mapping to serialize and persist.
        """
        self._client.set(key, json.dumps(payload))

    def get_active(self) -> Dict[str, int]:
        """Return active versions for each model from Redis.

        Returns:
            Mapping of model names to active version numbers.
        """
        raw = self._load_json(self._active_key)
        return {k: int(v) for k, v in raw.items()}

    def set_active(self, name: str, version: int) -> None:
        """Persist the active version for ``name`` into Redis.

        Args:
            name: Model identifier.
            version: Version number to mark as active.
        """
        active = self.get_active()
        active[name] = version
        self._dump_json(self._active_key, active)

    def get_loaded(self) -> Dict[str, List[int]]:
        """Return loaded versions from Redis sorted in descending order.

        Returns:
            Mapping of model names to sorted lists of loaded versions.
        """
        raw = self._load_json(self._loaded_key)
        return {
            k: sorted([int(v) for v in vals], reverse=True) for k, vals in raw.items()
        }

    def add_loaded(self, name: str, version: int) -> None:
        """Add ``version`` to the loaded set for ``name`` in Redis.

        Args:
            name: Model identifier.
            version: Version number to add to the loaded set.
        """
        loaded = self.get_loaded()
        versions = loaded.setdefault(name, [])
        if version not in versions:
            versions.append(version)
        self._dump_json(self._loaded_key, loaded)

    def remove_loaded(self, name: str, version: int) -> None:
        """Remove ``version`` from the loaded set for ``name`` in Redis.

        Args:
            name: Model identifier.
            version: Version number to remove from the loaded set.
        """
        loaded = self.get_loaded()
        versions = loaded.get(name)
        if not versions:
            return
        try:
            versions.remove(version)
        except ValueError:
            return
        if versions:
            loaded[name] = versions
        else:
            loaded.pop(name, None)
        self._dump_json(self._loaded_key, loaded)
