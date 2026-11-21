"""Cancellation must not orphan a runtime constructed outside the event loop."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import infergrid.worker as worker_module


async def test_repeated_cancellation_closes_completed_cold_load(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    resources = []

    class OwnedRuntime:
        def __init__(self, *_args):
            self.closed = False
            entered.set()
            assert release.wait(1), "test constructor was not released"
            resources.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(worker_module, "RuntimeProcess", OwnedRuntime)
    worker = worker_module.Worker("unused", tmp_path, "test", capacity=1, batch_size=1)
    manifest = SimpleNamespace(id="model", version="1", runtime="reference")
    task = asyncio.create_task(worker.enter_runtime(manifest, time.time() + 2))
    assert await asyncio.to_thread(entered.wait, 1)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert len(resources) == 1 and resources[0].closed
    assert worker.runtime is None and worker.model_key is None and worker.users == 0


async def test_constructor_failure_after_cancel_preserves_cancellation(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def failed_constructor(*_args):
        entered.set()
        assert release.wait(1)
        raise RuntimeError("controlled model loading failure")

    monkeypatch.setattr(worker_module, "RuntimeProcess", failed_constructor)
    worker = worker_module.Worker("unused", tmp_path, "test", capacity=1, batch_size=1)
    task = asyncio.create_task(
        worker.enter_runtime(
            SimpleNamespace(id="model", version="1", runtime="reference"), time.time() + 2
        )
    )
    assert await asyncio.to_thread(entered.wait, 1)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert worker.runtime is None and worker.users == 0
