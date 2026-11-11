import asyncio
import json

import grpc
import httpx
import pytest

from infergrid.api import create_app
from infergrid.compression import prepare_models
from infergrid.proto import control_pb2 as pb
from infergrid.proto import control_pb2_grpc as rpc
from infergrid.store import Store
from infergrid.transport import start_grpc
from infergrid.worker import Worker


@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERGRID_HEALTH_FILE", str(tmp_path / "health"))
    root = tmp_path / "artifacts"
    prepare_models(root, reference_only=True)
    manifest = json.loads((root / "reference.manifest.json").read_text())
    store = Store(tmp_path / "state.db", heartbeat_s=2, lease_s=3)
    return root, manifest, store


async def test_api_and_real_grpc_worker_end_to_end(ready):
    root, manifest, store = ready
    app = create_app(store, root, grpc_enabled=False)
    server, port = await start_grpc(store, port=0)
    worker = Worker(f"127.0.0.1:{port}", root, "real-worker", capacity=4, batch_size=4)
    task = asyncio.create_task(worker.run())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/v1/models", json=manifest)
            assert response.status_code == 201, response.text
            request = {
                "model": manifest["id"],
                "version": manifest["version"],
                "payload": {"inputs": [[1, 2, 3, 4]]},
                "timeout_s": 30,
            }
            response = await client.post("/v1/infer", json=request)
            assert response.status_code == 200, response.text
            assert response.json()["state"] == "succeeded", response.json()
            assert len(response.json()["result"]["outputs"][0]) == manifest["output_width"]
            assert (await client.get("/metrics")).status_code == 200
            duplicate = await client.post(
                "/v1/jobs", json=request, headers={"Idempotency-Key": "key"}
            )
            again = await client.post("/v1/jobs", json=request, headers={"Idempotency-Key": "key"})
            assert duplicate.json()["id"] == again.json()["id"]
    finally:
        worker.stop.set()
        await asyncio.wait_for(task, 10)
        await server.stop(0)


async def test_http_and_grpc_auth_and_bad_payload(ready, monkeypatch):
    root, _, store = ready
    monkeypatch.setenv("INFERGRID_TOKEN", "s" * 40)
    app = create_app(store, root, grpc_enabled=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        assert (await c.get("/v1/workers")).status_code == 401
        assert (await c.get("/healthz")).status_code == 200
        assert (
            await c.get("/v1/workers", headers={"Authorization": "Bearer " + "s" * 40})
        ).status_code == 200
        assert (await c.post("/v1/jobs", content=b"x" * 600001)).status_code == 413
    server, port = await start_grpc(store, port=0)
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as connection:
            stub = rpc.ControlPlaneStub(connection)
            with pytest.raises(grpc.aio.AioRpcError) as exc:
                await stub.Register(pb.RegisterRequest(worker_id="bad"), timeout=2)
            assert exc.value.code() == grpc.StatusCode.UNAUTHENTICATED
    finally:
        await server.stop(0)
