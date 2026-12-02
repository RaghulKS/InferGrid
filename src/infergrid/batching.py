"""Bounded dynamic tensor microbatching with per-request result association."""

import asyncio
import time
from typing import Any

from prometheus_client import Histogram

BATCH_SIZE = Histogram(
    "infergrid_batch_size",
    "Actual requests per tensor batch",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128),
)
BATCH_WAIT = Histogram("infergrid_batch_formation_seconds", "Tensor batch formation time")
BATCH_EXECUTION = Histogram("infergrid_batch_execution_seconds", "Tensor batch execution time")
BATCH_QUEUE = Histogram("infergrid_batch_queue_seconds", "Per-request wait before tensor execution")
_STOP = object()


class DynamicBatcher:
    def __init__(self, runtime, max_size=8, wait_ms=5, capacity=64):
        if not 1 <= max_size <= 128 or not 0 <= wait_ms <= 1000 or capacity < max_size:
            raise ValueError("invalid batch size, wait window, or queue capacity")
        self.runtime = runtime
        self.max_size = max_size
        self.wait_s = wait_ms / 1000
        self.queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=capacity)
        self.task = None
        self.closed = False

    async def submit(self, payload, deadline):
        if self.closed:
            raise RuntimeError("batcher is closed")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request deadline expired")
        if self.task is None:
            self.task = asyncio.create_task(self._run())
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((payload, deadline, future, time.monotonic()))
        try:
            return await asyncio.wait_for(asyncio.shield(future), remaining)
        finally:
            if not future.done():
                future.cancel()

    async def _run(self):
        pending = None
        while not self.closed or not self.queue.empty() or pending is not None:
            first = pending if pending is not None else await self.queue.get()
            pending = None
            if first is _STOP:
                return
            batch = [first]
            rows = len(first[0].get("inputs", [None]))
            start = time.monotonic()
            stop = min(start + self.wait_s, first[1])
            while len(batch) < self.max_size and not self.closed:
                remaining = stop - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self.queue.get(), remaining)
                except TimeoutError:
                    break
                if item is _STOP:
                    break
                additional = len(item[0].get("inputs", [None]))
                if rows + additional > 16384:
                    pending = item
                    break
                batch.append(item)
                rows += additional
                stop = min(stop, item[1])
            active = [item for item in batch if not item[2].done() and item[1] > time.monotonic()]
            for _, _, future, _ in batch:
                if not future.done() and not any(future is item[2] for item in active):
                    future.set_exception(TimeoutError("request expired before execution"))
            if not active:
                continue
            BATCH_SIZE.observe(len(active))
            BATCH_WAIT.observe(time.monotonic() - start)
            for item in active:
                BATCH_QUEUE.observe(time.monotonic() - item[3])
            began = time.monotonic()
            try:
                payloads = [item[0] for item in active]
                if hasattr(self.runtime, "process"):
                    results = await asyncio.to_thread(
                        self.runtime.infer_batch,
                        payloads,
                        timeout_s=max(0, max(item[1] for item in active) - time.monotonic()),
                    )
                else:
                    results = await asyncio.to_thread(self.runtime.infer_batch, payloads)
                if len(results) != len(active):
                    raise ValueError("runtime result count does not match batch")
                for (_, deadline, future, _), result in zip(active, results, strict=True):
                    if not future.done():
                        if time.monotonic() >= deadline:
                            future.set_exception(TimeoutError("request expired during execution"))
                        else:
                            future.set_result(result)
            except Exception as exc:
                for _, _, future, _ in active:
                    if not future.done():
                        future.set_exception(exc)
            finally:
                BATCH_EXECUTION.observe(time.monotonic() - began)

    async def close(self):
        if self.closed:
            return
        self.closed = True
        while not self.queue.empty():
            item = self.queue.get_nowait()
            if item is not _STOP and not item[2].done():
                item[2].set_exception(RuntimeError("batcher closed before execution"))
        if self.task is not None:
            self.queue.put_nowait(_STOP)
            await self.task
        await asyncio.to_thread(self.runtime.close)
