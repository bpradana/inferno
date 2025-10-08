import asyncio
import logging
from collections import deque
from contextlib import suppress
from typing import Any, Callable, List, Tuple

log = logging.getLogger("batcher")


class AsyncBatcher:
    def __init__(
        self,
        max_batch_size: int,
        max_latency_ms: int,
        handler: Callable[[List[Any]], List[Any]],
    ):
        self.max_batch_size = max_batch_size
        self.max_latency_ms = max_latency_ms
        self.handler = handler
        self._q: deque[Tuple[Any, asyncio.Future]] = deque()
        self._lock = asyncio.Lock()
        self._task = None

    async def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self):
        while True:
            await asyncio.sleep(self.max_latency_ms / 1000.0)
            await self.flush()

    async def flush(self):
        async with self._lock:
            if not self._q:
                return
            batch, futures = [], []
            while self._q and len(batch) < self.max_batch_size:
                item, fut = self._q.popleft()
                batch.append(item)
                futures.append(fut)
        try:
            result = self.handler(batch)
            for fut, r in zip(futures, result):
                if not fut.done():
                    fut.set_result(r)
        except Exception as e:
            for fut in futures:
                if not fut.done():
                    fut.set_exception(e)

    async def submit(self, item: Any) -> Any:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        should_flush = False
        async with self._lock:
            self._q.append((item, fut))
            if len(self._q) >= self.max_batch_size:
                should_flush = True
        if should_flush:
            await self.flush()
        return await fut
