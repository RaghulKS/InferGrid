import json
import time
from types import SimpleNamespace

import httpx
import pytest

from infergrid.proto import control_pb2 as pb
from infergrid.worker import Worker


@pytest.mark.parametrize("status,retryable", [(400, False), (401, False), (429, True), (500, True)])
async def test_worker_classifies_generation_http_errors(tmp_path, monkeypatch, status, retryable):
    worker = Worker("unused", tmp_path, "worker", capacity=1, batch_size=1)
    published = []

    class Stub:
        async def Start(self, *_args, **_kwargs):
            pass

        async def Finish(self, request, **_kwargs):
            published.append(request)

    class Runtime:
        async def ainfer(self, *_args, **_kwargs):
            raise httpx.HTTPStatusError(
                "runtime rejected request",
                request=httpx.Request("POST", "http://127.0.0.1/v1/completions"),
                response=httpx.Response(status),
            )

    async def enter(*_args):
        worker.users += 1
        return Runtime(), None

    worker.stub = Stub()
    monkeypatch.setattr(worker, "enter_runtime", enter)
    manifest = {
        "id": "llm",
        "version": "1",
        "runtime": "vllm",
        "path": "index.json",
        "sha256": "0" * 64,
        "size_bytes": 1,
        "license": "MIT",
        "provenance": "test",
    }
    lease = SimpleNamespace(
        job_id="job",
        generation=1,
        model_manifest_json=json.dumps(manifest),
        payload_json='{"prompt":"hello"}',
        deadline_unix=time.time() + 10,
    )
    await worker.execute(lease, pb.WorkerSession(worker_id="worker", session="test"))
    assert len(published) == 1 and published[0].retryable is retryable
    assert worker.users == 0
