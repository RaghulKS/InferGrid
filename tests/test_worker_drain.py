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

    class SlowRuntime:
        async def ainfer(self, payload, timeout_s):
            started.set()
            await asyncio.sleep(0.7)
            return {"text": "completed before shutdown"}

        def close(self):
            pass

    monkeypatch.setenv("INFERGRID_VLLM_URL", "http://127.0.0.1:18080/v1")
    monkeypatch.setenv("INFERGRID_HEALTH_FILE", str(tmp_path / "health"))
    monkeypatch.setattr(infergrid.runtimes, "load_runtime", lambda *_: SlowRuntime())
    store = Store(tmp_path / "db", heartbeat_s=0.3, lease_s=0.3)
    manifest = ModelManifest(
        id="llm",
        version="1",
        runtime="vllm",
        path="index.json",
        sha256="0" * 64,
        size_bytes=1,
        license="MIT",
        provenance="test-only",
    )
    store.register_model(manifest)
    job = store.submit(JobRequest(model="llm", version="1", payload={"prompt": "hello"}))
    server, port = await start_grpc(store, port=0)
    worker = Worker(f"127.0.0.1:{port}", tmp_path, "drain-worker", capacity=1, batch_size=1)
    task = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(started.wait(), 3)
        draining_at = time.time()
        worker.stop.set()
        await asyncio.wait_for(task, 3)
        result = store.get(job["id"])
        assert result["state"] == "succeeded", json.dumps(result)
        assert store.workers()[0]["heartbeat"] > draining_at + 0.3
    finally:
        worker.stop.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop(0)
