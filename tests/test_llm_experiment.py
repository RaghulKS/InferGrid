import importlib.util
import json
import os
import sys
from pathlib import Path

import httpx
import pytest

spec = importlib.util.spec_from_file_location(
    "llm_experiment", Path(__file__).parents[1] / "scripts" / "llm_experiment.py"
)
llm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(llm)


def test_llm_requires_authorized_allocation(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="authorized InferGrid SLURM"):
        llm.run(tmp_path, tmp_path / "report.json")


def test_venv_interpreter_preserves_its_entry_path(tmp_path, monkeypatch):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    if os.name == "nt":
        python.write_bytes(b"test interpreter path")
    else:
        python.symlink_to(sys.executable)
        assert python.resolve() != python.absolute()
    monkeypatch.setenv("INFERGRID_VLLM_PYTHON", str(python))
    assert llm.vllm_interpreter() == python.absolute()
    assert llm.server_command(llm.vllm_interpreter(), tmp_path)[0] == str(python.absolute())


def test_snapshot_is_immutable_and_binds_safe_file_bytes(tmp_path):
    model = tmp_path / "qwen"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 896}))
    (model / "model.safetensors").write_bytes(b"unit-test fixture, not a loadable model")
    root, manifest = llm.prepare_snapshot(model, "1" * 40, 2048)
    assert manifest.runtime == "vllm" and manifest.accelerator == "cuda"
    assert manifest.license == "Apache-2.0"
    assert llm.prepare_snapshot(model, "1" * 40, 2048)[1] == manifest
    (model / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot contents changed"):
        llm.prepare_snapshot(model, "1" * 40, 2048)


async def test_stream_measurements_use_server_token_usage():
    events = [
        {"choices": [{"text": "one "}]},
        {"choices": [{"text": "two"}]},
        {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}},
    ]
    body = "\n\n".join("data: " + json.dumps(event) for event in events) + "\n\ndata: [DONE]\n\n"

    async def handler(_request):
        return httpx.Response(200, text=body)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url=llm.ENDPOINT
    ) as client:
        result = await llm.stream_request(client, 0)
    assert result["ok"]
    assert result["text"] == "one two"
    assert result["usage"]["completion_tokens"] == 3
    assert len(result["chunks"]) == 2
    assert len(result["inter_chunk_seconds"]) == 1
    assert result["mean_inter_token_seconds_estimate"] >= 0


async def test_distributed_smoke_wiring_with_explicitly_mocked_gpu(tmp_path, monkeypatch):
    import infergrid.runtimes
    import infergrid.worker
    from infergrid.contracts import ModelManifest

    class MockRuntime:
        async def ainfer(self, payload, timeout_s):
            return {"text": "test-only", "usage": {"completion_tokens": 1}}

        def close(self):
            pass

    monkeypatch.setenv("INFERGRID_VLLM_URL", llm.ENDPOINT)
    monkeypatch.setattr(llm, "validate_manifest", lambda manifest, root: manifest)
    monkeypatch.setattr(infergrid.runtimes, "load_runtime", lambda *_: MockRuntime())
    monkeypatch.setattr(
        infergrid.worker,
        "discover",
        lambda *_: {
            "ram_available_bytes": 2**30,
            "gpu_uuids": ["mock-only"],
            "gpus": [{"used_bytes": 0, "free_bytes": 2**30}],
        },
    )
    manifest = ModelManifest(
        id="qwen",
        version="test",
        runtime="vllm",
        path="test.json",
        sha256="0" * 64,
        size_bytes=1,
        precision="fp16",
        accelerator="cuda",
        memory_mb=1,
        license="Apache-2.0",
        provenance="unit-test only, no GPU validation",
    )
    result = await llm.distributed_smoke(tmp_path, manifest, tmp_path)
    assert result["passed"]
    assert result["state"] == "succeeded"
    assert result["attempts"] == 1
    assert result["result"]["text"] == "test-only"
