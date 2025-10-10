import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI

from app import main


def test_lifespan_success_resets_ready(monkeypatch):
    start_mock = AsyncMock()
    stop_mock = AsyncMock()
    server_obj = SimpleNamespace(start=start_mock, stop=stop_mock)

    class DummyServer:
        @classmethod
        def instance(cls):
            return server_obj

    monkeypatch.setattr(main, "Server", DummyServer)
    main.READY.set(0)

    async def exercise():
        async with main.lifespan(FastAPI()):
            assert main.READY._value.get() == 1

    asyncio.run(exercise())

    assert start_mock.await_count == 1
    assert stop_mock.await_count == 1
    assert main.READY._value.get() == 0


def test_lifespan_failure_clears_ready(monkeypatch):
    start_mock = AsyncMock(side_effect=RuntimeError("boom"))
    stop_mock = AsyncMock()
    server_obj = SimpleNamespace(start=start_mock, stop=stop_mock)

    class DummyServer:
        @classmethod
        def instance(cls):
            return server_obj

    monkeypatch.setattr(main, "Server", DummyServer)
    main.READY.set(0)

    async def exercise():
        async with main.lifespan(FastAPI()):
            pass

    with pytest.raises(RuntimeError):
        asyncio.run(exercise())

    assert start_mock.await_count == 1
    stop_mock.assert_not_awaited()
    assert main.READY._value.get() == 0
