import importlib.util
from pathlib import Path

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
