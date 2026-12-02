import asyncio

import httpx
import numpy as np
import pytest

from infergrid.api import create_app
from infergrid.artifacts import input_payload, sha256_file
from infergrid.compression import prepare_models
from infergrid.contracts import InputArtifact, JobRequest, ModelManifest
from infergrid.store import Store
from infergrid.transport import start_grpc
from infergrid.worker import Worker


def setup(tmp_path):
    root = tmp_path / "artifacts"
    prepare_models(root, reference_only=True)
    manifest = ModelManifest.model_validate_json((root / "reference.manifest.json").read_text())
    store = Store(tmp_path / "queue.db")
    return root, manifest, store


def test_lifecycle_preserves_history_and_rejects_deprecated_work(tmp_path):
    root, manifest, store = setup(tmp_path)
    store.register_model(manifest)
    request = JobRequest(
        model=manifest.id, version=manifest.version, payload={"inputs": [[1, 2, 3, 4]]}
    )
    queued = store.submit(request)
    store.set_model_state(manifest.id, manifest.version, "deprecated")
    assert store.get(queued["id"])["state"] == "failed"
    with pytest.raises(ValueError, match="not deployable"):
        store.submit(request)
    store.register_model(manifest)
    assert store.model_registry()[0]["registry"]["state"] == "deprecated"
    store.reject_model(manifest, "actual rejected validation")
    reopened = Store(tmp_path / "queue.db")
    history = [e for e in reopened.events() if e["kind"] == "model_validated"]
    assert len(history) == 3 and history[-1]["detail"]["accepted"] is False
    reopened.set_model_state(manifest.id, manifest.version, "approved")
    assert reopened.submit(request)["state"] == "queued"
    metadata = reopened.model_registry()[0]["registry"]
    assert metadata["created"] <= metadata["validated"] and metadata["format"] == "npz"


def test_input_reference_integrity_shape_and_path(tmp_path):
    root, manifest, _ = setup(tmp_path)
    path = root / "inputs.npz"
    np.savez_compressed(path, inputs=np.asarray([[1, 2, 3, 4]], dtype=np.float32))
    spec = InputArtifact(path=path.name, sha256=sha256_file(path), size_bytes=path.stat().st_size)
    assert input_payload(spec, root, 4) == {"inputs": [[1, 2, 3, 4]]}
    with pytest.raises(ValueError, match="tensor"):
        input_payload(spec, root, 5)
    with pytest.raises(ValueError, match="traversal"):
        input_payload(spec.model_copy(update={"path": "../inputs.npz"}), root, 4)
    with pytest.raises(ValueError, match="integrity"):
        input_payload(spec.model_copy(update={"sha256": "0" * 64}), root, 4)
    path.write_bytes(b"corrupt")
    corrupt = spec.model_copy(
        update={"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    )
    with pytest.raises(ValueError, match="rejected"):
        input_payload(corrupt, root, 4)


async def test_real_worker_input_artifact_and_correlation(tmp_path, monkeypatch):
    root, manifest, store = setup(tmp_path)
    monkeypatch.setenv("INFERGRID_HEALTH_FILE", str(tmp_path / "health"))
    path = root / "inputs.npz"
    np.savez_compressed(path, inputs=np.asarray([[1, 2, 3, 4]], dtype=np.float32))
    spec = InputArtifact(path=path.name, sha256=sha256_file(path), size_bytes=path.stat().st_size)
    app = create_app(store, root, grpc_enabled=False)
    server, port = await start_grpc(store, port=0)
    worker = Worker(f"127.0.0.1:{port}", root, "artifact-worker")
    task = asyncio.create_task(worker.run())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=40
        ) as client:
            assert (await client.post("/v1/models", json=manifest.model_dump())).status_code == 201
            request = {
                "model": manifest.id,
                "version": manifest.version,
                "input_artifact": spec.model_dump(),
                "correlation_id": "batch:one",
            }
            response = await asyncio.wait_for(
                client.post("/v1/infer", json=request, headers={"Idempotency-Key": "artifact-one"}),
                40,
            )
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["state"] == "succeeded" and result["correlation_id"] == "batch:one"
            assert len(result["result"]["outputs"]) == 1
            replay = await client.post(
                "/v1/jobs", json=request, headers={"Idempotency-Key": "artifact-one"}
            )
            assert replay.json()["id"] == result["id"]
            assert all(
                e["detail"]["correlation_id"] == "batch:one" for e in store.events(result["id"])
            )
            rejected = manifest.model_dump() | {"sha256": "0" * 64, "version": "bad"}
            assert (await client.post("/v1/models", json=rejected)).status_code == 422
            validations = (await client.get("/v1/model-validations")).json()
            assert validations[-1]["detail"]["accepted"] is False
            assert len((await client.get("/v1/model-registry")).json()) == 1
    finally:
        worker.stop.set()
        await asyncio.wait_for(task, 10)
        await server.stop(0)


def test_untrusted_npy_header_rejected_before_array_allocation(tmp_path):
    import io
    from zipfile import ZipFile

    root, _, _ = setup(tmp_path)
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": "<f4", "fortran_order": False, "shape": (100000000, 4)}
    )
    path = root / "huge-header.npz"
    with ZipFile(path, "w") as archive:
        archive.writestr("inputs.npy", header.getvalue())
    spec = InputArtifact(path=path.name, sha256=sha256_file(path), size_bytes=path.stat().st_size)
    with pytest.raises(ValueError, match="header exceeds"):
        input_payload(spec, root, 4)
