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
    @abstractmethod
    def get_active(self) -> Dict[str, int]:
        ...

    @abstractmethod
    def set_active(self, name: str, version: int) -> None:
        ...

    @abstractmethod
    def get_loaded(self) -> Dict[str, List[int]]:
        ...

    @abstractmethod
    def add_loaded(self, name: str, version: int) -> None:
        ...

    @abstractmethod
    def remove_loaded(self, name: str, version: int) -> None:
        ...


class InMemoryStateStore(ModelStateStore):
    def __init__(self) -> None:
        self._active: Dict[str, int] = {}
        self._loaded: Dict[str, List[int]] = {}
        self._lock = threading.Lock()

    def get_active(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._active)

    def set_active(self, name: str, version: int) -> None:
        with self._lock:
            self._active[name] = version

    def get_loaded(self) -> Dict[str, List[int]]:
        with self._lock:
            return {k: sorted(v, reverse=True) for k, v in self._loaded.items()}

    def add_loaded(self, name: str, version: int) -> None:
        with self._lock:
            versions = self._loaded.setdefault(name, [])
            if version not in versions:
                versions.append(version)

    def remove_loaded(self, name: str, version: int) -> None:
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
    def __init__(self, url: str, prefix: str) -> None:
        if redis is None:
            raise RuntimeError(
                "redis package is not installed; install 'redis' to enable RedisStateStore"
            )
        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._active_key = f"{prefix}:active"
        self._loaded_key = f"{prefix}:loaded"

    def _load_json(self, key: str) -> Dict[str, int] | Dict[str, List[int]]:
        data = self._client.get(key)
        if not data:
            return {}
        try:
            return json.loads(data)
        except json.JSONDecodeError:
            return {}

    def _dump_json(self, key: str, payload: Dict[str, int] | Dict[str, List[int]]) -> None:
        self._client.set(key, json.dumps(payload))

    def get_active(self) -> Dict[str, int]:
        raw = self._load_json(self._active_key)
        return {k: int(v) for k, v in raw.items()}

    def set_active(self, name: str, version: int) -> None:
        active = self.get_active()
        active[name] = version
        self._dump_json(self._active_key, active)

    def get_loaded(self) -> Dict[str, List[int]]:
        raw = self._load_json(self._loaded_key)
        return {k: sorted([int(v) for v in vals], reverse=True) for k, vals in raw.items()}

    def add_loaded(self, name: str, version: int) -> None:
        loaded = self.get_loaded()
        versions = loaded.setdefault(name, [])
        if version not in versions:
            versions.append(version)
        self._dump_json(self._loaded_key, loaded)

    def remove_loaded(self, name: str, version: int) -> None:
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

