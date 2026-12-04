import json

import pytest

from scripts.llm_experiment import prepare_snapshot, quality_suite
from scripts.multi_gpu_experiment import allocated_devices


def test_two_allocated_devices_only(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_NAME", "infergrid-test")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert allocated_devices() == ["0", "1"]
    for invalid in ("", "0", "0,0", "all,1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", invalid)
        with pytest.raises(ValueError, match="exactly two"):
            allocated_devices()


def test_quantized_manifest_requires_real_quantized_config(tmp_path):
    model = tmp_path / "qwen-gptq"
    model.mkdir()
    config = {
        "model_type": "qwen2",
        "hidden_size": 896,
        "quantization_config": {"quant_method": "gptq", "bits": 8},
    }
    (model / "config.json").write_text(json.dumps(config))
    (model / "model.safetensors").write_bytes(b"explicitly mocked artifact bytes")
    manifest = prepare_snapshot(model, "1" * 40, 2048, "gptq")[1]
    assert manifest.precision == "gptq"
    assert manifest.path == "qwen-gptq.snapshot.json"
    with pytest.raises(ValueError, match="precision must match"):
        prepare_snapshot(model, "1" * 40, 2048, "fp16")


def test_quality_rejects_unpinned_corpus(tmp_path):
    corpus = tmp_path / "untrusted.txt"
    corpus.write_text("x" * 40000)
    with pytest.raises(ValueError, match="pinned public corpus"):
        quality_suite({}, corpus)


def test_controlled_gpu_fault_validates_safely_on_single_row(tmp_path):
    import numpy as np

    from infergrid.artifacts import validate_manifest
    from infergrid.runtimes import load_runtime
    from scripts.gpu_worker_fault import fault_model

    manifest = fault_model(tmp_path, 2**30)
    validate_manifest(manifest, tmp_path)
    runtime = load_runtime(manifest, tmp_path)
    try:
        outputs = runtime.infer_batch([{"inputs": [[1, 2, 3, 4]]}])[0]["outputs"]
        assert np.allclose(outputs, [[1 / 3] * 3])
    finally:
        runtime.close()
