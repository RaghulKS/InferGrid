import json
import time
from types import SimpleNamespace

from infergrid.proto import control_pb2 as pb
from infergrid.worker import Worker


async def test_uncorrectable_device_failure_drains_worker_and_retries_job(tmp_path, monkeypatch):
    worker = Worker("unused", tmp_path, "faulty-device", capacity=1, batch_size=1)
    published = []

    class Stub:
        async def Start(self, *_args, **_kwargs):
            pass

        async def Finish(self, request, **_kwargs):
            published.append(request)

    async def fail_loading(*_args):
        raise RuntimeError("CUDA failure214: uncorrectable ECC error encountered")

    worker.stub = Stub()
    monkeypatch.setattr(worker, "enter_runtime", fail_loading)
    manifest = {
        "id": "gpu",
        "version": "1",
        "runtime": "onnx",
        "path": "model.onnx",
        "sha256": "0" * 64,
        "size_bytes": 1,
        "license": "MIT",
        "provenance": "test",
    }
    lease = SimpleNamespace(
        job_id="job",
        generation=1,
        model_manifest_json=json.dumps(manifest),
        deadline_unix=time.time() + 10,
    )
    await worker.execute(lease, pb.WorkerSession(worker_id="faulty-device", session="test"))
    assert worker.stop.is_set()
    assert len(published) == 1 and published[0].retryable
    assert "uncorrectable ECC" in published[0].error
