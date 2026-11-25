import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "gpu_experiment", Path(__file__).parents[1] / "scripts" / "gpu_experiment.py"
)
gpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu)


def test_gpu_experiment_requires_real_allocation(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="authorized InferGrid SLURM"):
        gpu.run(tmp_path)


def test_gpu_report_statistics_and_privacy(monkeypatch):
    result = gpu.summarize([1.0, 2.0, 3.0], 8)
    assert result["p50_seconds"] == 2
    assert result["rows_per_second"] == 4
    monkeypatch.setattr(
        gpu,
        "discover",
        lambda _: {
            "os": "Linux",
            "cpu_count": 4,
            "ram_available_bytes": 100,
            "gpus": [{"uuid": "private-device", "model": "test-only", "free_bytes": 50}],
        },
    )
    inventory = gpu.inventory()
    assert "uuid" not in inventory["gpus"][0]
    assert "gpu_uuids" not in inventory
    assert "hostname" not in inventory


def test_kernel_profiler_preloads_cuda_and_rejects_fallback(tmp_path, monkeypatch):
    calls = []
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps([{"cat": "Node", "args": {"provider": "CUDAExecutionProvider"}}]))

    class Session:
        def __init__(self, *_args, **_kwargs):
            assert calls == ["preloaded"]
            assert _kwargs["providers"] == [("CUDAExecutionProvider", {"use_tf32": "0"})]

        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def disable_fallback(self):
            pass

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, *_args):
            calls.append("inferred")

        def end_profiling(self):
            return str(profile)

    ort = SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider"],
        preload_dlls=lambda directory: calls.append("preloaded"),
        SessionOptions=SimpleNamespace,
        InferenceSession=Session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    result = gpu.kernel_evidence(tmp_path, SimpleNamespace(path="model.onnx"), np.zeros((1, 4)))
    assert result["gpu_kernel_observed"] and calls == ["preloaded", "inferred"]
    calls.clear()
    monkeypatch.setattr(Session, "get_providers", lambda _: ["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="failed to initialize"):
        gpu.kernel_evidence(tmp_path, SimpleNamespace(path="model.onnx"), np.zeros((1, 4)))
