import pytest

from infergrid.contracts import JobRequest, ModelManifest
from infergrid.runtimes import VllmRuntime
from infergrid.store import Store


def setup_contract():
    model = ModelManifest(
        id="llm",
        version="1",
        runtime="vllm",
        path="index.json",
        sha256="0" * 64,
        size_bytes=1,
        license="MIT",
        provenance="test",
    )
    runtime = object.__new__(VllmRuntime)
    runtime.model = "pinned"
    return model, runtime


def test_seed_and_generation_limits_agree_at_admission_and_runtime():
    model, runtime = setup_contract()
    payload = {"prompt": "hello", "max_tokens": 2048, "seed": 42, "temperature": 0}
    Store.validate_payload(JobRequest(model="llm", version="1", payload=payload), model)
    assert runtime._request(payload) == {"model": "pinned", **payload}


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": ""},
        {"prompt": "x" * 32001},
        {"prompt": "x", "max_tokens": 2049},
        {"prompt": "x", "max_tokens": True},
        {"prompt": "x", "seed": -1},
        {"prompt": "x", "temperature": True},
        {"prompt": "x", "model": "untrusted"},
    ],
)
def test_invalid_generation_is_rejected_before_queueing(payload):
    model, runtime = setup_contract()
    request = JobRequest.model_construct(
        model="llm", version="1", payload=payload, precision="fp32", accelerator="cpu"
    )
    with pytest.raises(ValueError):
        Store.validate_payload(request, model)
    with pytest.raises(ValueError):
        runtime._request(payload)
