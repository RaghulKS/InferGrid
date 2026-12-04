import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "slurm_submit", Path(__file__).parents[1] / "scripts" / "amarel" / "submit.py"
)
slurm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slurm)


def test_status_reconciles_only_exact_owned_job(tmp_path, monkeypatch):
    manifest = tmp_path / "ownership.json"
    manifest.write_text(
        json.dumps({"jobs": [{"id": "123", "name": "infergrid-owned", "finished": False}]})
    )

    def run(command, **kwargs):
        assert command[:5] == ["sacct", "-n", "-P", "-j", "123"]
        return subprocess.CompletedProcess(
            command, 0, "123|infergrid-owned|COMPLETED|30|gres/gpu=1|\n"
        )

    monkeypatch.setattr(subprocess, "run", run)
    assert slurm.status("123", manifest)["finished"]
    assert json.loads(manifest.read_text())["jobs"][0]["elapsed_s"] == 30
    with pytest.raises(ValueError, match="not in"):
        slurm.status("124", manifest)
    assert not manifest.with_suffix(".lock").exists()


def test_cpu_submission_does_not_request_gpu(tmp_path, monkeypatch):
    script = tmp_path / "preflight.sh"
    script.write_text("#!/bin/sh\ntrue\n")

    def run(command, **kwargs):
        assert not any(arg.startswith("--gres=") for arg in command)
        assert "--partition=main" in command
        return subprocess.CompletedProcess(command, 0, "123\n")

    monkeypatch.setattr(subprocess, "run", run)
    assert slurm.submit(script, tmp_path / "owned.json", "main", 5, 0) == "123"
