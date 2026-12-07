"""GPU validation guards use fixtures; these tests do not validate real hardware."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "gpu_validate", ROOT / "scripts/kubernetes/gpu_validate.py"
)
gpu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gpu)


def owned():
    namespace = {
        "metadata": {
            "name": "infergrid",
            "uid": "namespace-1",
            "labels": {"app.kubernetes.io/part-of": "infergrid"},
        }
    }
    deployment = {"metadata": {"name": "infergrid-worker", "uid": "deployment-1"}}
    owner = {
        "context": "gpu-test",
        "namespace": "infergrid",
        "namespace_uid": "namespace-1",
        "worker_deployment_uid": "deployment-1",
    }
    return owner, namespace, deployment


@pytest.mark.parametrize("key", ["context", "namespace", "namespace_uid", "worker_deployment_uid"])
def test_rejects_mismatched_ownership(key):
    owner, namespace, deployment = owned()
    gpu.validate_ownership(owner, "gpu-test", namespace, deployment)
    owner[key] = "another-resource"
    with pytest.raises(ValueError, match="ownership"):
        gpu.validate_ownership(owner, "gpu-test", namespace, deployment)


def worker():
    pod = {
        "metadata": {"ownerReferences": [{"uid": "replicaset-1", "controller": True}]},
        "spec": {
            "containers": [
                {
                    "name": "worker",
                    "args": ["--provider", "CUDAExecutionProvider"],
                    "resources": {
                        "requests": {"nvidia.com/gpu": "1"},
                        "limits": {"nvidia.com/gpu": "1"},
                    },
                }
            ]
        },
        "status": {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}]},
    }
    sets = {
        "items": [
            {
                "metadata": {
                    "uid": "replicaset-1",
                    "ownerReferences": [{"uid": "deployment-1", "controller": True}],
                }
            }
        ]
    }
    return pod, sets


def test_worker_requires_gpu_reservation_and_controller_chain():
    pod, sets = worker()
    gpu.validate_worker(pod, sets, "deployment-1")
    with pytest.raises(ValueError, match="controlled"):
        gpu.validate_worker(pod, sets, "unrelated-deployment")
    pod["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] = "0"
    with pytest.raises(ValueError, match="exactly one"):
        gpu.validate_worker(pod, sets, "deployment-1")


def probe():
    return {
        "manifest": {
            "id": "test",
            "version": "fp32-cuda",
            "runtime": "onnx",
            "path": "test.onnx",
            "sha256": "0" * 64,
            "size_bytes": 1,
            "license": "MIT",
            "provenance": "fixture",
            "accelerator": "cuda",
        },
        "gpu_count": 1,
        "kernel_events_by_provider": {"CUDAExecutionProvider": 2},
        "runtime_output": {"outputs": [[0.2, 0.3, 0.5]]},
        "expected": {"outputs": [[0.2, 0.3, 0.5]]},
    }


def test_provider_registration_is_insufficient_without_cuda_kernel():
    data = probe()
    gpu.validate_probe(data)
    data["kernel_events_by_provider"] = {"CPUExecutionProvider": 2}
    with pytest.raises(ValueError, match="CUDA kernel"):
        gpu.validate_probe(data)


def test_probe_rejects_incorrect_cuda_results():
    data = probe()
    data["runtime_output"]["outputs"] = [[0.5, 0.3, 0.2]]
    with pytest.raises(ValueError, match="CPU baseline"):
        gpu.validate_probe(data)


def test_gpu_overlay_provisions_actual_onnx_artifacts():
    patch = yaml.safe_load((ROOT / "deploy/kubernetes/overlays/gpu/control.yaml").read_text())
    init = patch["spec"]["template"]["spec"]["initContainers"][0]
    assert "--reference-only" not in init["command"]
    assert "prepare_models.py" in " ".join(init["command"])
    assert init["resources"]["limits"]["memory"] == "2Gi"


@pytest.mark.parametrize("mismatch", [None, "pod", "container", "pid", "cgroup"])
def test_local_fault_requires_matching_cri_identity_and_cgroup(monkeypatch, mismatch):
    pod = {
        "metadata": {"uid": "owned-pod"},
        "status": {"containerStatuses": [{"name": "worker", "containerID": "containerd://abc"}]},
    }
    inspected = {
        "status": {
            "id": "abc",
            "metadata": {"name": "worker"},
            "labels": {"io.kubernetes.pod.uid": "owned-pod"},
        },
        "info": {"pid": 22},
    }
    if mismatch == "pod":
        inspected["status"]["labels"]["io.kubernetes.pod.uid"] = "another-pod"
    if mismatch == "container":
        inspected["status"]["id"] = "another-container"
    if mismatch == "pid":
        inspected["info"]["pid"] = 1
    monkeypatch.setattr(
        gpu.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(inspected))
    )
    monkeypatch.setattr(
        Path, "read_text", lambda *a, **kw: "other" if mismatch == "cgroup" else "/abc"
    )
    if mismatch:
        with pytest.raises(ValueError, match="UID-verified"):
            gpu.local_worker_pid(pod, "unix:///owned/socket")
    else:
        assert gpu.local_worker_pid(pod, "unix:///owned/socket") == (22, "abc")
