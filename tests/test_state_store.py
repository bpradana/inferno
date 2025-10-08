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
