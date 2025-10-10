"""Utilities for batching asynchronous inference requests.

The :class:`AsyncBatcher` collaborates with ``asyncio`` primitives to group
individual prediction payloads into batches that respect maximum size and
latency constraints. Handlers operate synchronously to simplify integration
with existing model runtimes while ensuring results are fanned back to the
awaiting callers.
"""

import asyncio
import logging
from collections import deque
from contextlib import suppress
from typing import Any, Callable, List, Tuple

log = logging.getLogger("batcher")


class AsyncBatcher:
    """Batch incoming items and dispatch them to a synchronous handler.

    The batcher guarantees ordering and fairness by using an ``asyncio`` lock
    and per-item futures. ``submit`` returns once the handler has produced a
    response for the corresponding input item.

    Args:
        max_batch_size: Upper bound on how many items are processed at once.
        max_latency_ms: Maximum time an item may wait in the queue before a
            flush is triggered, expressed in milliseconds.
        handler: Callable invoked with a list of input payloads. The handler
            must return a list of outputs with the same length and order as the
            inbound batch.
    """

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

    async def start(self) -> None:
        """Start the background task responsible for periodic flushing."""
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Stop the background flushing task and wait for completion."""
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        """Periodically flush the queue according to ``max_latency_ms``."""
        while True:
            await asyncio.sleep(self.max_latency_ms / 1000.0)
            await self.flush()

    async def flush(self) -> None:
        """Flush queued items and resolve their futures.

        A flush retrieves up to ``max_batch_size`` entries from the queue and
        invokes the handler. Results are propagated to waiting futures; any
        exception raised by the handler is broadcast to all pending futures.
        """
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
        """Enqueue a single item and return the handler result.

        The call awaits the future associated with the supplied item. When the
        queue reaches the configured batch size threshold the flush is triggered
        immediately; otherwise the background task eventually performs the
        flush based on the latency budget.

        Args:
            item: Arbitrary payload accepted by the handler.

        Returns:
            Result produced by the handler for the specific item.
        """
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
