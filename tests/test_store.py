import concurrent.futures
import json

import pytest

from infergrid.contracts import JobRequest, ModelManifest, WorkerInfo
from infergrid.store import Conflict, Overloaded, Store


@pytest.fixture
def setup(tmp_path):
    now = [1000.0]
    store = Store(tmp_path / "state.db", clock=lambda: now[0], heartbeat_s=10, lease_s=5)
    model = ModelManifest(
        id="test",
        version="1",
        runtime="reference",
        path="weights.json",
        sha256="a" * 64,
        size_bytes=100,
        license="MIT",
        provenance="test",
    )
    store.register_model(model)
    info = WorkerInfo(id="w1", runtimes=["reference"], memory_mb=100, capacity=2)
    session = store.register_worker(info)
    request = JobRequest(model="test", version="1", payload={"inputs": [[1, 2, 3, 4]]})
    return store, now, info, session, request


def test_restart_and_idempotency(setup):
    store, now, _, _, request = setup
    job = store.submit(request, "same")
    assert store.submit(request, "same")["id"] == job["id"]
    restarted = Store(store.path, clock=lambda: now[0])
    assert restarted.get(job["id"])["state"] == "queued"
    with pytest.raises(Conflict):
        store.submit(request.model_copy(update={"priority": 1}), "same")


def test_claim_is_atomic_and_reservations_bounded(setup):
    store, _, _, session, request = setup
    for _ in range(20):
        store.submit(request)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        leases = list(pool.map(lambda _: store.acquire("w1", session), range(20)))
    ids = [lease["job_id"] for lease in leases if lease]
    assert len(ids) == len(set(ids)) == 2


def test_recovery_fences_old_generation_and_session(setup):
    store, now, info, session, request = setup
    job = store.submit(request)
    lease = store.acquire("w1", session)
    store.start("w1", session, job["id"], lease["generation"])
    now[0] += 6
    store.recover()
    assert store.get(job["id"])["state"] == "retrying"
    with pytest.raises(Conflict):
        store.finish("w1", session, job["id"], lease["generation"], result={"outputs": []})
    session2 = store.register_worker(info)
    now[0] += 2
    second = store.acquire("w1", session2)
    assert second["generation"] == lease["generation"] + 1
    with pytest.raises(Conflict):
        store.heartbeat("w1", session)
    store.start("w1", session2, job["id"], second["generation"])
    store.finish("w1", session2, job["id"], second["generation"], result={"outputs": [[1]]})
    assert store.get(job["id"])["state"] == "succeeded"
    with pytest.raises(Conflict):
        store.finish("w1", session2, job["id"], second["generation"], result={"outputs": [[2]]})
    assert store.get(job["id"])["result"] == {"outputs": [[1]]}


def test_cancellation_fences_result_and_frees_reservation(setup):
    store, _, _, session, request = setup
    job = store.submit(request)
    lease = store.acquire("w1", session)
    store.start("w1", session, job["id"], lease["generation"])
    store.cancel(job["id"])
    assert store.heartbeat("w1", session, active_leases=[(job["id"], lease["generation"])]) == [
        job["id"]
    ]
    with pytest.raises(Conflict):
        store.finish("w1", session, job["id"], lease["generation"], result={"ok": True})
    assert store.workers()[0]["active_jobs"] == 0


def test_deadline_retry_exhaustion_and_overload(setup):
    store, now, _, session, request = setup
    store.queue_limit = 1
    job = store.submit(request.model_copy(update={"max_attempts": 1}))
    with pytest.raises(Overloaded):
        store.submit(request)
    lease = store.acquire("w1", session)
    store.start("w1", session, job["id"], lease["generation"])
    store.finish("w1", session, job["id"], lease["generation"], error="OOM")
    assert store.get(job["id"])["state"] == "failed"
    job2 = store.submit(request.model_copy(update={"timeout_s": 1}))
    now[0] += 2
    store.recover()
    assert store.get(job2["id"])["state"] == "expired"


def test_scheduler_constraints_and_drain(setup):
    store, _, info, session, request = setup
    store.drain("w1")
    assert store.acquire("w1", session) is None
    session = store.register_worker(info.model_copy(update={"memory_mb": 5}))
    store.submit(request.model_copy(update={"memory_mb": 6}))
    assert store.acquire("w1", session) is None
    assert store.workers()[0]["reserved_memory_mb"] == 0


def test_model_immutable_and_payload_validation(setup):
    store, _, _, _, request = setup
    model = ModelManifest.model_validate(store.models()[0])
    with pytest.raises(Conflict):
        store.register_model(model.model_copy(update={"sha256": "b" * 64}))
    for payload in ({"inputs": [[1]]}, {"inputs": [[float("nan")] * 4]}, {"prompt": "hi"}):
        with pytest.raises(ValueError):
            store.submit(request.model_copy(update={"payload": payload}))


def test_worker_restart_recovers_immediately(setup):
    store, _, info, session, request = setup
    job = store.submit(request)
    store.acquire("w1", session)
    store.register_worker(info)
    assert store.get(job["id"])["state"] == "retrying"


def test_gpu_allocation_cannot_be_registered_twice(setup):
    store, _, _, _, _ = setup
    gpu = WorkerInfo(
        id="gpu1",
        runtimes=["onnx"],
        accelerator="cuda",
        memory_mb=1000,
        inventory={"gpu_uuids": ["GPU-owned"]},
    )
    store.register_worker(gpu)
    with pytest.raises(Conflict):
        store.register_worker(gpu.model_copy(update={"id": "gpu2"}))


def test_priority_aging_and_placement_event(setup):
    store, _, _, session, request = setup
    first = store.submit(request)
    higher = store.submit(request.model_copy(update={"priority": 10}))
    assert store.acquire("w1", session)["job_id"] == higher["id"]
    event = store.events(higher["id"])[-1]
    assert event["detail"]["eligible"] == ["w1"]
    assert store.get(first["id"])["state"] == "queued"
    assert "session" not in json.dumps(store.get(higher["id"]))


def test_status_snapshot_does_not_block_job_claim(setup):
    store, _, _, session, request = setup
    job = store.submit(request)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        with store.tx(write=False) as snapshot:
            snapshot.execute("SELECT COUNT(*) FROM jobs").fetchone()
            lease = pool.submit(store.acquire, "w1", session).result(timeout=2)
            assert lease["job_id"] == job["id"]
            assert (
                snapshot.execute("SELECT state FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
                == "queued"
            )
    assert store.get(job["id"])["state"] == "scheduled"


def test_live_pressure_and_cached_model_headroom(setup):
    store, _, info, session, request = setup
    model = ModelManifest.model_validate(store.models()[0]).model_copy(
        update={"version": "resident", "memory_mb": 32}
    )
    store.register_model(model)
    request = request.model_copy(update={"version": "resident"})
    store.submit(request)
    store.heartbeat(info.id, session, [], {"ram_available_bytes": 8 * 2**20})
    assert store.acquire(info.id, session) is None
    assert store.workers()[0]["state"] == "degraded"
    store.heartbeat(info.id, session, ["test:resident"], {"ram_available_bytes": 20 * 2**20})
    assert store.acquire(info.id, session) is not None
    store.heartbeat(info.id, session, ["test:resident"], {"runtime_disk_free_bytes": 1})
    assert store.workers()[0]["health_reason"] == "disk-pressure"
    with pytest.raises(ValueError, match="telemetry requires an object"):
        store.heartbeat(info.id, session, inventory=["invalid"])


def test_deprecation_fences_retry_after_inflight_lease_expires(setup):
    store, now, _, session, request = setup
    job = store.submit(request)
    lease = store.acquire("w1", session)
    store.start("w1", session, job["id"], lease["generation"])
    store.set_model_state(request.model, request.version, "deprecated")
    now[0] += 6
    store.recover()
    now[0] += 3
    store.heartbeat("w1", session)
    assert store.acquire("w1", session) is None
    result = store.get(job["id"])
    assert result["state"] == "failed" and result["generation"] == 1


def test_idle_tensor_cache_is_reclaimable_but_external_vllm_is_not(setup):
    store, _, _, session, request = setup
    baseline = ModelManifest.model_validate(store.models()[0])
    old = baseline.model_copy(update={"version": "old", "memory_mb": 80})
    new = baseline.model_copy(update={"version": "new", "memory_mb": 70})
    store.register_model(old)
    store.register_model(new)
    store.heartbeat("w1", session, ["test:old"], {"ram_available_bytes": 20 * 2**20})
    job = store.submit(request.model_copy(update={"version": "new"}))
    lease = store.acquire("w1", session)
    assert lease is not None and lease["job_id"] == job["id"]
    store.cancel(job["id"])
    external = baseline.model_copy(
        update={"version": "external", "runtime": "vllm", "memory_mb": 80}
    )
    store.register_model(external)
    store.heartbeat("w1", session, ["test:external"], {"ram_available_bytes": 20 * 2**20})
    store.submit(request.model_copy(update={"version": "new"}))
    assert store.acquire("w1", session) is None


def test_runtime_precision_matrix_prevents_cross_runtime_placement(setup):
    store, _, info, _, request = setup
    manifest = ModelManifest.model_validate(store.models()[0]).model_copy(
        update={"runtime": "onnx", "version": "half", "precision": "fp16"}
    )
    store.register_model(manifest)
    info = info.model_copy(
        update={
            "runtimes": ["onnx", "vllm"],
            "precisions": ["fp32", "fp16"],
            "runtime_precisions": {"onnx": ["fp32"], "vllm": ["fp16"]},
        }
    )
    session = store.register_worker(info)
    store.submit(request.model_copy(update={"version": "half", "precision": "fp16"}))
    assert store.acquire(info.id, session) is None


def test_reference_runtime_cannot_claim_cuda_execution(setup):
    store, _, _, _, request = setup
    with pytest.raises(ValueError, match="reference runtime requires CPU"):
        store.submit(request.model_copy(update={"accelerator": "cuda"}))
