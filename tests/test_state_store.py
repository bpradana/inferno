import pytest

from app import state


def test_inmemory_state_store_tracks_state():
    store = state.InMemoryStateStore()
    store.set_active("alpha", 1)
    store.add_loaded("alpha", 1)
    store.add_loaded("alpha", 2)

    assert store.get_active() == {"alpha": 1}
    assert store.get_loaded() == {"alpha": [2, 1]}

    store.remove_loaded("alpha", 1)
    assert store.get_loaded() == {"alpha": [2]}

    store.remove_loaded("alpha", 2)
    assert store.get_loaded() == {}


def test_redis_state_store_requires_redis(monkeypatch):
    monkeypatch.setattr(state, "redis", None)
    with pytest.raises(RuntimeError) as exc:
        state.RedisStateStore("redis://localhost:6379/0", "prefix")
    assert "redis package is not installed" in str(exc.value)


def test_redis_state_store_roundtrip(monkeypatch):
    class DummyRedis:
        def __init__(self):
            self.store: dict[str, str] = {}

        @classmethod
        def from_url(cls, url: str, decode_responses: bool = True):
            return cls()

        def get(self, key: str):
            return self.store.get(key)

        def set(self, key: str, value: str) -> None:
            self.store[key] = value

    monkeypatch.setattr(state, "redis", type("RedisModule", (), {"Redis": DummyRedis}))

    store = state.RedisStateStore("redis://localhost:6379/0", "prefix")

    assert store.get_active() == {}
    store.set_active("model", 3)
    assert store.get_active() == {"model": 3}

    assert store.get_loaded() == {}
    store.add_loaded("model", 3)
    store.add_loaded("model", 2)
    store.add_loaded("model", 3)
    assert store.get_loaded() == {"model": [3, 2]}

    store.remove_loaded("model", 2)
    assert store.get_loaded() == {"model": [3]}

    store.remove_loaded("model", 3)
    assert store.get_loaded() == {}

    store._client.set(store._loaded_key, "not json")
    assert store.get_loaded() == {}
