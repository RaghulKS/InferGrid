import asyncio
import hashlib

import httpx
import numpy as np
import pytest

from infergrid.artifacts import validate_manifest
from infergrid.contracts import ModelManifest
from infergrid.runtimes import VllmRuntime, load_runtime


def make_manifest(path, runtime):
    return ModelManifest(
        id="test",
        version="1",
        runtime=runtime,
        path=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        size_bytes=path.stat().st_size,
        input_width=2,
        output_width=2,
        license="MIT",
        provenance="test-generated",
    )


def test_reference_real_inference_and_demultiplexing(tmp_path):
    path = tmp_path / "linear.npz"
    np.savez(path, weights=np.eye(2, dtype=np.float32), bias=np.zeros(2, np.float32))
    runtime = load_runtime(make_manifest(path, "reference"), tmp_path)
    results = runtime.infer_batch([{"inputs": [[1, 0]]}, {"inputs": [[0, 1], [1, 1]]}])
    assert np.argmax(results[0]["outputs"][0]) == 0
    assert np.argmax(results[1]["outputs"][0]) == 1
    np.testing.assert_allclose(results[1]["outputs"][1], [0.5, 0.5])
    for invalid in [
        {"inputs": [[float("nan"), 1]]},
        {"inputs": [[1]]},
        {"inputs": []},
        {"inputs": [[1, 2]], "extra": 1},
    ]:
        with pytest.raises(ValueError):
            runtime.infer_batch([invalid])


def test_actual_onnx_cpu_and_provider_rejection(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Softmax", ["input"], ["output"], axis=1)],
        "softmax",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 2])],
    )
    path = tmp_path / "softmax.onnx"
    path.write_bytes(
        helper.make_model(
            graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
        ).SerializeToString()
    )
    manifest = make_manifest(path, "onnx")
    assert validate_manifest(manifest, tmp_path) == manifest
    runtime = load_runtime(manifest, tmp_path)
    assert np.argmax(runtime.infer_batch([{"inputs": [[0, 10]]}])[0]["outputs"][0]) == 1
    with pytest.raises(ValueError, match="provider unavailable"):
        load_runtime(manifest, tmp_path, "NonexistentProvider")
    with pytest.raises(ValueError, match="INT8 manifest"):
        load_runtime(manifest.model_copy(update={"precision": "int8"}), tmp_path)
    runtime.close()


async def test_vllm_async_parity_and_cancellation_cleanup(monkeypatch):
    runtime = object.__new__(VllmRuntime)
    runtime.model = "pinned-model"
    runtime.endpoint = "http://127.0.0.1/v1/"
    runtime.headers = {}
    started, closed = asyncio.Event(), asyncio.Event()

    class Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            import json

            payload = json.loads(request.content)
            if payload["prompt"] == "wait":
                started.set()
                await asyncio.Event().wait()
            return httpx.Response(
                200, json={"choices": [{"text": "Hi"}], "usage": {"completion_tokens": 1}}
            )

        async def aclose(self):
            closed.set()

    actual_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: actual_client(transport=Transport(), **kwargs)
    )
    assert await runtime.ainfer({"prompt": "hello", "max_tokens": 1}, 1) == {
        "text": "Hi",
        "usage": {"completion_tokens": 1},
    }
    assert closed.is_set()
    closed.clear()
    request = asyncio.create_task(runtime.ainfer({"prompt": "wait"}, 10))
    await asyncio.wait_for(started.wait(), 1)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert closed.is_set()
    closed.clear()
    with pytest.raises(TimeoutError):
        await runtime.ainfer({"prompt": "wait"}, 0.01)
    assert closed.is_set()


def test_vllm_adapter_request_contract_without_claiming_gpu():
    runtime = object.__new__(VllmRuntime)
    runtime.model = "pinned-model"
    requests = []

    def handler(request):
        import json

        requests.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"text": "Hi"}], "usage": {"completion_tokens": 1}}
        )

    runtime.client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://127.0.0.1/v1/"
    )
    assert runtime.infer_batch([{"prompt": "Hello", "max_tokens": 1}])[0]["text"] == "Hi"
    assert requests[0]["model"] == "pinned-model"
    for invalid in [
        {"prompt": "hello", "max_tokens": -1},
        {"prompt": "hello", "url": "http://evil"},
        {"prompt": ""},
    ]:
        with pytest.raises(ValueError):
            runtime.infer_batch([invalid])
    runtime.close()


@pytest.mark.parametrize("token", ["", "test-token"])
def test_vllm_constructor_omits_empty_authorization(tmp_path, monkeypatch, token):
    import infergrid.runtimes as runtimes

    monkeypatch.setenv("INFERGRID_VLLM_TOKEN", token)
    monkeypatch.setattr(runtimes, "validate_snapshot", lambda *_: {"model": "pinned"})
    actual_client = httpx.Client
    seen = []

    def handler(request):
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"data": [{"id": "pinned"}]})

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: actual_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    runtime = VllmRuntime(None, tmp_path / "index.json", tmp_path)
    assert seen == [f"Bearer {token}" if token else None]
    runtime.close()
