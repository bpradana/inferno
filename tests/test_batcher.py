import asyncio

import pytest

from app.batcher import AsyncBatcher

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_async_batcher_flushes_on_size():
    processed = []

    def handler(batch):
        processed.append(tuple(batch))
        return [item * 2 for item in batch]

    batcher = AsyncBatcher(max_batch_size=2, max_latency_ms=100, handler=handler)
    await batcher.start()
    try:
        results = await asyncio.gather(
            batcher.submit(1),
            batcher.submit(2),
        )
        assert processed == [(1, 2)]
        assert results == [2, 4]
    finally:
        await batcher.stop()


@pytest.mark.anyio
async def test_async_batcher_flushes_on_latency():
    def handler(batch):
        return [item + 1 for item in batch]

    batcher = AsyncBatcher(max_batch_size=10, max_latency_ms=10, handler=handler)
    await batcher.start()
    try:
        result = await asyncio.wait_for(batcher.submit(5), timeout=0.2)
        assert result == 6
    finally:
        await batcher.stop()


@pytest.mark.anyio
async def test_async_batcher_propagates_handler_exceptions():
    def handler(batch):
        raise RuntimeError("boom")

    batcher = AsyncBatcher(max_batch_size=4, max_latency_ms=10, handler=handler)
    await batcher.start()
    try:
        with pytest.raises(RuntimeError) as exc:
            await asyncio.wait_for(batcher.submit(1), timeout=0.2)
        assert "boom" in str(exc.value)
    finally:
        await batcher.stop()
