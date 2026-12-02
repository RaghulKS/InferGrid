import asyncio
import json
import time

from infergrid.contracts import JobRequest, ModelManifest
from infergrid.store import Store
from infergrid.transport import start_grpc
from infergrid.worker import Worker


async def test_graceful_drain_keeps_heartbeats_until_inflight_work_completes(tmp_path, monkeypatch):
    import infergrid.runtimes
    import infergrid.worker

    started = asyncio.Event()
    release = asyncio.Event()
    heartbeat_during_drain = asyncio.Event()

    class SlowRuntime:
        async def ainfer(self, payload, timeout_s):
            started.set()
            await release.wait()
            return {"text": "completed before shutdown"}

        def close(self):
            pass

    monkeypatch.setenv("INFERGRID_VLLM_URL", "http://127.0.0.1:18080/v1")
    monkeypatch.setenv("INFERGRID_HEALTH_FILE", str(tmp_path / "health"))
    monkeypatch.setattr(infergrid.runtimes, "load_runtime", lambda *_: SlowRuntime())
    now = time.time()
    store = Store(tmp_path / "db", heartbeat_s=0.3, lease_s=0.3, clock=lambda: now)
    manifest = ModelManifest(
        id="llm",
        version="1",
        runtime="vllm",
        precision="fp16",
        path="index.json",
        sha256="0" * 64,
        size_bytes=1,
        license="MIT",
        provenance="test-only",
    )
    store.register_model(manifest)
    job = store.submit(
        JobRequest(model="llm", version="1", payload={"prompt": "hello"}, precision="fp16")
    )
    server, port = await start_grpc(store, port=0)
    worker = Worker(f"127.0.0.1:{port}", tmp_path, "drain-worker", capacity=1, batch_size=1)
    heartbeat = store.heartbeat
    loop = asyncio.get_running_loop()

    def observe_heartbeat(*args, **kwargs):
        result = heartbeat(*args, **kwargs)
        if worker.stop.is_set():
            loop.call_soon_threadsafe(heartbeat_during_drain.set)
        return result

    monkeypatch.setattr(store, "heartbeat", observe_heartbeat)
    task = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(started.wait(), 3)
        worker.stop.set()
        await asyncio.wait_for(heartbeat_during_drain.wait(), 5)
        release.set()
        await asyncio.wait_for(task, 3)
        result = store.get(job["id"])
        assert result["state"] == "succeeded", json.dumps(result)
        assert heartbeat_during_drain.is_set()
    finally:
        worker.stop.set()
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop(0)
