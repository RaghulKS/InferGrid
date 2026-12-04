import asyncio
import time

import pytest

from infergrid.batching import DynamicBatcher


class Runtime:
    def __init__(self, fail=False):
        self.batches = []
        self.fail = fail
        self.closed = False

    def infer_batch(self, payloads):
        self.batches.append(payloads)
        if self.fail:
            raise ValueError("runtime failed")
        return [{"value": payload["value"] * 2} for payload in payloads]

    def close(self):
        self.closed = True


async def test_real_batch_and_ordering():
    runtime = Runtime()
    batcher = DynamicBatcher(runtime, max_size=4, wait_ms=30, capacity=8)
    result = await asyncio.gather(
        *[batcher.submit({"value": index}, time.monotonic() + 1) for index in range(4)]
    )
    assert [item["value"] for item in result] == [0, 2, 4, 6]
    assert len(runtime.batches) == 1
    assert len(runtime.batches[0]) == 4
    await batcher.close()
    assert runtime.closed


async def test_cancelled_request_does_not_shift_results():
    runtime = Runtime()
    batcher = DynamicBatcher(runtime, max_size=4, wait_ms=30)
    cancelled = asyncio.create_task(batcher.submit({"value": 99}, time.monotonic() + 1))
    valid = asyncio.create_task(batcher.submit({"value": 3}, time.monotonic() + 1))
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    assert await valid == {"value": 6}
    assert all(item["value"] != 99 for batch in runtime.batches for item in batch)
    await batcher.close()


async def test_deadline_and_bounded_queue():
    runtime = Runtime()
    batcher = DynamicBatcher(runtime, max_size=1, wait_ms=0, capacity=1)
    with pytest.raises(TimeoutError):
        await batcher.submit({"value": 1}, time.monotonic() - 1)
    first = asyncio.create_task(batcher.submit({"value": 1}, time.monotonic() + 1))
    second = asyncio.create_task(batcher.submit({"value": 2}, time.monotonic() + 1))
    await first
    with pytest.raises(asyncio.QueueFull):
        await second
    await batcher.close()


async def test_runtime_error_propagation_and_close_during_window():
    batcher = DynamicBatcher(Runtime(fail=True), max_size=2, wait_ms=50)
    with pytest.raises(ValueError, match="runtime failed"):
        await batcher.submit({"value": 1}, time.monotonic() + 1)
    task = asyncio.create_task(batcher.submit({"value": 2}, time.monotonic() + 1))
    await asyncio.sleep(0.005)
    await asyncio.wait_for(batcher.close(), 1)
    with pytest.raises(ValueError, match="runtime failed"):
        await task


async def test_expiration_during_execution_drops_result():
    class Slow(Runtime):
        def infer_batch(self, payloads):
            time.sleep(0.03)
            return super().infer_batch(payloads)

    runtime = Slow()
    batcher = DynamicBatcher(runtime, max_size=1, wait_ms=0)
    with pytest.raises(TimeoutError):
        await batcher.submit({"value": 1}, time.monotonic() + 0.005)
    await batcher.close()
    assert runtime.closed


async def test_batch_row_budget_splits_large_requests_without_losing_association():
    runtime = Runtime()
    batcher = DynamicBatcher(runtime, max_size=128, wait_ms=20, capacity=128)
    try:
        results = await asyncio.gather(
            *[
                batcher.submit({"value": i, "inputs": [[1]] * 256}, time.monotonic() + 5)
                for i in range(128)
            ]
        )
        assert [r["value"] for r in results] == [i * 2 for i in range(128)]
        assert len(runtime.batches) == 2
        assert all(sum(len(p["inputs"]) for p in batch) <= 16384 for batch in runtime.batches)
    finally:
        await batcher.close()
