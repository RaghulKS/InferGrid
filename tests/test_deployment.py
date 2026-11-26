"""Deployment safety contracts and owned SLURM resource handling."""

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_kubernetes_restricts_persistent_control_plane():
    control = next(yaml.safe_load_all((ROOT / "deploy/kubernetes/base/control.yaml").read_text()))
    assert control["spec"]["replicas"] == 1
    assert control["spec"]["strategy"]["type"] == "Recreate"
    pod = control["spec"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    container = pod["containers"][0]
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert container["readinessProbe"]["httpGet"]["path"] == "/readyz"
    service = list(yaml.safe_load_all((ROOT / "deploy/kubernetes/base/control.yaml").read_text()))[
        1
    ]
    assert service["spec"].get("type", "ClusterIP") == "ClusterIP"


def test_gpu_profile_reserves_exactly_one_visible_device():
    patch = yaml.safe_load((ROOT / "deploy/kubernetes/overlays/gpu/worker.yaml").read_text())
    assert patch["spec"]["replicas"] == 1
    worker = patch["spec"]["template"]["spec"]["containers"][0]
    assert worker["resources"]["requests"]["nvidia.com/gpu"] == "1"
    assert worker["resources"]["limits"]["nvidia.com/gpu"] == "1"
    assert "CUDAExecutionProvider" in worker["args"]


def test_worker_probe_checks_fresh_heartbeat_without_importing_worker(tmp_path):
    deployment = next(yaml.safe_load_all((ROOT / "deploy/kubernetes/base/worker.yaml").read_text()))
    worker = deployment["spec"]["template"]["spec"]["containers"][0]
    health = tmp_path / "worker-ready"
    for name in ("startupProbe", "readinessProbe", "livenessProbe"):
        command = worker[name]["exec"]["command"]
        assert command[:2] == ["python", "-c"]
        assert "infergrid" not in command[2].replace("infergrid-worker-ready", "worker-ready")
        script = command[2].replace("/tmp/infergrid-worker-ready", str(health).replace("\\", "/"))
        health.write_text(str(time.time()))
        assert subprocess.run([sys.executable, "-c", script]).returncode == 0
        health.write_text(str(time.time() - 120))
        assert subprocess.run([sys.executable, "-c", script], capture_output=True).returncode != 0


def test_dashboards_are_unique_and_query_actual_series_only():
    dashboards = list((ROOT / "deploy/monitoring/grafana/dashboards").glob("*.json"))
    assert len(dashboards) == 9
    uids = set()
    for path in dashboards:
        dashboard = json.loads(path.read_text())
        assert dashboard["uid"] not in uids
        uids.add(dashboard["uid"])
        for panel in dashboard["panels"]:
            assert panel["datasource"]["uid"] == "infergrid-prometheus"
            for target in panel["targets"]:
                assert "infergrid_" in target["expr"]
                assert "vector(" not in target["expr"]
                assert "job_id" not in target["expr"]


def test_compose_has_loopback_ports_and_private_secret_files():
    config = yaml.safe_load((ROOT / "deploy/docker/compose.yaml").read_text())
    assert config["networks"]["private"]["internal"] is True
    for service in config["services"].values():
        for port in service.get("ports", []):
            assert port.startswith("127.0.0.1:")
            assert "access" in service["networks"]
    assert config["services"]["worker"]["networks"] == ["private"]
    assert config["secrets"]["control_token"]["file"].endswith(".local/control-token")
    assert config["services"]["control"]["environment"]["INFERGRID_TOKEN_FILE"]
    for name in ("Dockerfile.dockerignore", "Dockerfile.gpu.dockerignore"):
        patterns = (ROOT / "deploy/docker" / name).read_text().splitlines()
        assert ".local" in patterns
        assert ".git" in patterns
        assert "*.key" in patterns


def test_optional_benchmark_overlay_uses_read_only_existing_evidence():
    overlay = yaml.safe_load((ROOT / "deploy/docker/compose.benchmarks.yaml").read_text())
    control = overlay["services"]["control"]
    assert control["environment"]["INFERGRID_BENCHMARK_REPORT"] == "/benchmarks/evaluation.json"
    mount = control["volumes"][0]
    assert mount["read_only"] is True
    assert mount["bind"]["create_host_path"] is False
    assert mount["source"].endswith("benchmarks/results/cpu/evaluation.json")


def test_slurm_submission_tracks_exact_id_and_rejects_duplicate(tmp_path, monkeypatch):
    module = load_script("infergrid_slurm_submit", "scripts/amarel/submit.py")
    script = tmp_path / "owned.sbatch"
    script.write_text("#!/bin/bash\ntrue\n")
    manifest = tmp_path / "ownership.json"
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "12345;cluster\n", "")

    monkeypatch.setattr(module.subprocess, "run", run)
    assert module.submit(script, manifest, "verified-gpu", 15, 1) == "12345"
    state = json.loads(manifest.read_text())
    assert state["jobs"][0]["id"] == "12345"
    assert state["jobs"][0]["name"].startswith("infergrid-")
    assert "--gres=gpu:1" in calls[0]
    with pytest.raises(ValueError, match="tracked active"):
        module.submit(script, manifest, "verified-gpu", 15, 1)
    assert len(calls) == 1


def test_slurm_cancellation_requires_manifest_and_scheduler_ownership(tmp_path, monkeypatch):
    module = load_script("infergrid_slurm_cancel", "scripts/amarel/submit.py")
    manifest = tmp_path / "ownership.json"
    manifest.write_text(json.dumps({"jobs": [{"id": "42", "name": "infergrid-owned"}]}))
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "unrelated-job\n", "")

    monkeypatch.setattr(module.subprocess, "run", run)
    with pytest.raises(ValueError, match="not in InferGrid"):
        module.cancel("999", manifest)
    assert not calls
    with pytest.raises(ValueError, match="ownership does not match"):
        module.cancel("42", manifest)
    assert calls == [["squeue", "-h", "-j", "42", "-o", "%j"]]


def test_slurm_cancels_only_verified_exact_job_id(tmp_path, monkeypatch):
    module = load_script("infergrid_slurm_cancel_owned", "scripts/amarel/submit.py")
    manifest = tmp_path / "ownership.json"
    manifest.write_text(json.dumps({"jobs": [{"id": "42", "name": "infergrid-owned"}]}))
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "infergrid-owned\n", "")

    monkeypatch.setattr(module.subprocess, "run", run)
    module.cancel("42", manifest)
    assert calls[-1] == ["scancel", "42"]


def test_uncertain_slurm_submission_cannot_be_repeated(tmp_path, monkeypatch):
    module = load_script("infergrid_slurm_uncertain", "scripts/amarel/submit.py")
    script = tmp_path / "owned.sbatch"
    script.write_text("#!/bin/bash\ntrue\n")
    manifest = tmp_path / "ownership.json"
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda args, **kw: subprocess.CompletedProcess(args, 0, "malformed response", ""),
    )
    with pytest.raises(RuntimeError, match="inspect SLURM before retry"):
        module.submit(script, manifest, "gpu", 15, 1)
    assert json.loads(manifest.read_text())["jobs"][0]["id"] is None
    with pytest.raises(ValueError, match="tracked active"):
        module.submit(script, manifest, "gpu", 15, 1)


def test_concurrent_slurm_submission_is_locked(tmp_path):
    module = load_script("infergrid_slurm_locked", "scripts/amarel/submit.py")
    script = tmp_path / "owned.sbatch"
    script.write_text("#!/bin/bash\ntrue\n")
    manifest = tmp_path / "ownership.json"
    manifest.with_suffix(".lock").write_text("")
    with pytest.raises(FileExistsError):
        module.submit(script, manifest, "gpu", 15, 1)
