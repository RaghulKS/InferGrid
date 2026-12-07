"""Validate real CUDA Kubernetes inference in an explicitly owned namespace.

Does not provision a cluster, GPU driver, device plugin, or paid resource.
"""

import argparse
import json
import os
import subprocess
import time
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

from infergrid.contracts import ModelManifest

POD_PROBE = r"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import onnxruntime as ort
from infergrid.contracts import ModelManifest
from infergrid.inventory import discover
from infergrid.runtimes import load_runtime
root = Path('/artifacts')
manifest = ModelManifest.model_validate_json((root / 'iris-fp32.manifest.json').read_text())
gpu = manifest.model_copy(update={'accelerator': 'cuda', 'version': 'fp32-cuda'})
payload = {'inputs': [[5.1, 3.5, 1.4, 0.2], [6.4, 3.2, 4.5, 1.5]]}
cpu = load_runtime(manifest, root)
try:
    expected = cpu.infer_batch([payload])[0]
finally:
    cpu.close()
runtime = load_runtime(gpu, root, 'CUDAExecutionProvider')
try:
    output = runtime.infer_batch([payload])[0]
finally:
    runtime.close()
options = ort.SessionOptions()
options.enable_profiling = True
options.profile_file_prefix = '/tmp/infergrid-cuda-kernel'
options.intra_op_num_threads = options.inter_op_num_threads = 1
session = ort.InferenceSession(str(root / gpu.path), options,
    providers=[('CUDAExecutionProvider', {'use_tf32': '0'})])
session.disable_fallback()
assert session.get_providers()[0] == 'CUDAExecutionProvider', 'CUDA provider fell back'
session.run(None, {session.get_inputs()[0].name: np.asarray(payload['inputs'], dtype=np.float32)})
profile = Path(session.end_profiling())
events = json.loads(profile.read_text())
counts = Counter(e['args']['provider'] for e in events
    if e.get('cat') == 'Node' and 'provider' in e.get('args', {}))
info = discover('CUDAExecutionProvider')
assert len(info['gpus']) == 1, 'expected exactly one allocated visible GPU'
devices = [{k: v for k, v in g.items() if k != 'uuid'} for g in info['gpus']]
print(json.dumps({'manifest': gpu.model_dump(), 'payload': payload, 'expected': expected,
    'runtime_output': output, 'kernel_events_by_provider': dict(counts),
    'gpu_count': len(devices), 'devices': devices, 'driver': str(info.get('driver', '')),
    'profile_scope': 'separate ORT session in the InferGrid worker pod',
    'runtime_versions': {'onnxruntime': ort.__version__, 'numpy': np.__version__},
    'raw_profile': events}))
profile.unlink()
"""


def local_worker_pid(pod: dict, endpoint: str) -> tuple[int, str]:
    """Resolve a host-local CRI task only after validating its pod UID and cgroup."""
    container = next(c for c in pod["status"]["containerStatuses"] if c["name"] == "worker")
    container_id = container["containerID"].removeprefix("containerd://")
    inspected = json.loads(
        subprocess.run(
            ["crictl", "--runtime-endpoint", endpoint, "inspect", container_id],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    )
    status = inspected["status"]
    pid = int(inspected["info"]["pid"])
    if (
        status["id"] != container_id
        or status["metadata"]["name"] != "worker"
        or status["labels"].get("io.kubernetes.pod.uid") != pod["metadata"]["uid"]
        or pid <= 1
        or container_id not in Path(f"/proc/{pid}/cgroup").read_text()
    ):
        raise ValueError("local CRI task does not match the UID-verified worker")
    return pid, container_id


def kubectl(context: str, namespace: str, *args: str) -> str:
    return subprocess.run(
        ["kubectl", "--context", context, "-n", namespace, *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    ).stdout


def validate_ownership(owner: dict, context: str, namespace: dict, deployment: dict) -> None:
    meta = namespace["metadata"]
    if (
        owner.get("context") != context
        or owner.get("namespace") != meta["name"]
        or owner.get("namespace_uid") != meta["uid"]
        or owner.get("worker_deployment_uid") != deployment["metadata"]["uid"]
        or meta.get("labels", {}).get("app.kubernetes.io/part-of") != "infergrid"
        or deployment["metadata"]["name"] != "infergrid-worker"
    ):
        raise ValueError("context, namespace UID, or deployment ownership does not match")


def validate_worker(pod: dict, replica_sets: dict, deployment_uid: str) -> dict:
    owned_sets = {
        item["metadata"]["uid"]
        for item in replica_sets["items"]
        if any(
            ref.get("controller") and ref["uid"] == deployment_uid
            for ref in item["metadata"].get("ownerReferences", [])
        )
    }
    if not any(
        ref.get("controller") and ref["uid"] in owned_sets
        for ref in pod["metadata"].get("ownerReferences", [])
    ):
        raise ValueError("worker pod is not controlled by the owned deployment")
    worker = next(c for c in pod["spec"]["containers"] if c["name"] == "worker")
    args = worker.get("args", [])
    if "--provider" not in args or args[args.index("--provider") + 1] != "CUDAExecutionProvider":
        raise ValueError("worker does not use CUDAExecutionProvider")
    resources = worker.get("resources", {})
    if any(
        str(resources.get(key, {}).get("nvidia.com/gpu")) != "1" for key in ("requests", "limits")
    ):
        raise ValueError("worker must reserve and limit exactly one NVIDIA GPU")
    if pod.get("status", {}).get("phase") != "Running" or not any(
        status["type"] == "Ready" and status["status"] == "True"
        for status in pod.get("status", {}).get("conditions", [])
    ):
        raise ValueError("GPU worker pod is not running and ready")
    return worker


def validate_probe(probe: dict) -> ModelManifest:
    manifest = ModelManifest.model_validate(probe["manifest"])
    if manifest.runtime != "onnx" or manifest.accelerator != "cuda":
        raise ValueError("probe must use an ONNX CUDA manifest")
    if (
        probe["gpu_count"] != 1
        or probe["kernel_events_by_provider"].get("CUDAExecutionProvider", 0) < 1
    ):
        raise ValueError("no actual allocated-device CUDA kernel evidence")
    if not np.allclose(
        probe["runtime_output"]["outputs"], probe["expected"]["outputs"], atol=0.0001, rtol=0
    ):
        raise ValueError("pod CUDA output differs from the CPU baseline")
    return manifest


@contextmanager
def forward(context: str, namespace: str, port: int, log_path: Path):
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                "kubectl",
                "--context",
                context,
                "-n",
                namespace,
                "port-forward",
                "--address",
                "127.0.0.1",
                "service/infergrid-control",
                f"{port}:8080",
            ],
            stdout=log,
            stderr=log,
        )
        try:
            until = time.monotonic() + 30
            while time.monotonic() < until:
                if process.poll() is not None:
                    raise RuntimeError("owned port-forward exited")
                try:
                    if httpx.get(
                        f"http://127.0.0.1:{port}/readyz", timeout=1, trust_env=False
                    ).is_success:
                        yield f"http://127.0.0.1:{port}"
                        return
                except httpx.TransportError:
                    pass
                time.sleep(0.2)
            raise TimeoutError("control plane did not become ready")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def submit(client: httpx.Client, manifest: ModelManifest, probe: dict) -> str:
    response = client.post(
        "/v1/jobs",
        json={
            "model": manifest.id,
            "version": manifest.version,
            "payload": probe["payload"],
            "accelerator": "cuda",
            "precision": manifest.precision,
            "timeout_s": 120,
        },
    )
    response.raise_for_status()
    return response.json()["id"]


def infer(client: httpx.Client, manifest: ModelManifest, probe: dict, job_id=None) -> dict:
    job_id = job_id or submit(client, manifest, probe)
    until = time.monotonic() + 130
    while time.monotonic() < until:
        response = client.get(f"/v1/jobs/{job_id}")
        response.raise_for_status()
        job = response.json()
        if job["state"] == "succeeded":
            if not np.allclose(
                job["result"]["outputs"], probe["expected"]["outputs"], atol=0.0001, rtol=0
            ):
                raise ValueError("API inference differs from the CPU baseline")
            return job
        if job["state"] in {"failed", "expired", "cancelled"}:
            raise RuntimeError(f"GPU job ended in {job['state']}")
        time.sleep(0.2)
    raise TimeoutError("GPU API job did not complete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", default="infergrid")
    parser.add_argument(
        "--ownership", type=Path, default=Path(".local/gpu-kubernetes-ownership.json")
    )
    parser.add_argument("--output", type=Path, default=Path(".local/gpu-kubernetes-evidence.json"))
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--restart-worker", action="store_true")
    parser.add_argument("--interrupt-worker", action="store_true")
    parser.add_argument("--local-cri-endpoint")
    args = parser.parse_args()
    if args.interrupt_worker and not args.local_cri_endpoint:
        parser.error("--interrupt-worker requires an explicit host-local --local-cri-endpoint")
    if args.interrupt_worker and not args.restart_worker:
        parser.error("--interrupt-worker requires --restart-worker")
    owner = json.loads(args.ownership.read_text())

    def kube(*parts):
        return kubectl(args.context, args.namespace, *parts)

    namespace = json.loads(kube("get", "namespace", args.namespace, "-o", "json"))
    deployment = json.loads(kube("get", "deployment/infergrid-worker", "-o", "json"))
    validate_ownership(owner, args.context, namespace, deployment)
    sets = json.loads(kube("get", "replicasets", "-o", "json"))
    pods = json.loads(kube("get", "pods", "-l", "app=infergrid-worker", "-o", "json"))["items"]
    if len(pods) != 1:
        raise ValueError("validate the single-worker GPU overlay without terminating pods")
    pod = pods[0]
    worker = validate_worker(pod, sets, deployment["metadata"]["uid"])
    if args.interrupt_worker:
        worker_args = worker.get("args", [])
        if (
            "--batch-wait-ms" not in worker_args
            or float(worker_args[worker_args.index("--batch-wait-ms") + 1]) < 1000
        ):
            raise ValueError("interrupt test requires an explicit >=1000ms test batch window")
    probe = json.loads(
        kube("exec", pod["metadata"]["name"], "-c", "worker", "--", "python", "-c", POD_PROBE)
    )
    manifest = validate_probe(probe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    token = (
        os.environ.get("INFERGRID_TOKEN")
        or Path(os.environ.get("INFERGRID_TOKEN_FILE", ".local/control-token")).read_text().strip()
    )
    report = {
        "started_at": datetime.now(UTC).isoformat(),
        "gpu_validation": False,
        "pod_uid": pod["metadata"]["uid"],
        "resources": worker["resources"],
        "worker_args": worker["args"],
        "images": [
            {"name": status["name"], "image_id": status.get("imageID", "")}
            for status in pod.get("status", {}).get("containerStatuses", [])
        ],
        "probe": probe,
        "pod_recovery": "not requested",
    }
    with forward(args.context, args.namespace, args.port, args.output.with_suffix(".log")) as url:
        with httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=15, trust_env=False
        ) as client:
            response = client.post("/v1/models", json=manifest.model_dump())
            response.raise_for_status()
            job = infer(client, manifest, probe)
            if job["worker_id"] != pod["metadata"]["name"]:
                raise ValueError("job was not executed by the verified GPU pod")
            report["job"] = job
            if args.restart_worker:
                interrupted = None
                if args.interrupt_worker:
                    import signal

                    pid, container_id = local_worker_pid(pod, args.local_cri_endpoint)
                    interrupted_id = submit(client, manifest, probe)
                    until = time.monotonic() + 20
                    while time.monotonic() < until:
                        response = client.get(f"/v1/jobs/{interrupted_id}")
                        response.raise_for_status()
                        candidate = response.json()
                        if candidate["state"] in {"scheduled", "running"}:
                            interrupted = candidate
                            break
                        if candidate["state"] in {"succeeded", "failed", "expired", "cancelled"}:
                            raise RuntimeError("job finished before fault; no interruption claimed")
                        time.sleep(0.01)
                    if not interrupted or interrupted["worker_id"] != pod["metadata"]["name"]:
                        raise RuntimeError("no active job on the UID-verified GPU worker")
                    if container_id not in Path(f"/proc/{pid}/cgroup").read_text():
                        raise ValueError("owned worker PID changed before fault")
                    os.kill(pid, signal.SIGSTOP)
                    report["active_at_deletion"] = {
                        key: interrupted[key]
                        for key in ("id", "state", "worker_id", "generation", "attempts")
                    }
                delete_args = ["--grace-period=0", "--force"] if interrupted else []
                try:
                    kube(
                        "delete",
                        "pod",
                        pod["metadata"]["name"],
                        "--wait=true",
                        "--timeout=120s",
                        *delete_args,
                    )
                except BaseException:
                    if interrupted:
                        with suppress(OSError):
                            if container_id in Path(f"/proc/{pid}/cgroup").read_text():
                                os.kill(pid, signal.SIGCONT)
                    raise
                kube("rollout", "status", "deployment/infergrid-worker", "--timeout=150s")
                replacements = json.loads(
                    kube("get", "pods", "-l", "app=infergrid-worker", "-o", "json")
                )["items"]
                replacement = next(
                    p for p in replacements if p["metadata"]["uid"] != pod["metadata"]["uid"]
                )
                sets = json.loads(kube("get", "replicasets", "-o", "json"))
                validate_worker(replacement, sets, deployment["metadata"]["uid"])
                replacement_probe = json.loads(
                    kube(
                        "exec",
                        replacement["metadata"]["name"],
                        "-c",
                        "worker",
                        "--",
                        "python",
                        "-c",
                        POD_PROBE,
                    )
                )
                if validate_probe(replacement_probe) != manifest:
                    raise ValueError("replacement GPU pod artifact identity changed")
                recovered = infer(client, manifest, probe)
                if recovered["worker_id"] != replacement["metadata"]["name"]:
                    raise ValueError("replacement GPU pod did not execute recovery job")
                report["pod_recovery"] = {
                    "new_pod_uid": replacement["metadata"]["uid"],
                    "job": recovered,
                    "probe": replacement_probe,
                    "scope": "post-restart inference; no in-flight retry claim",
                }
                if interrupted:
                    retried = infer(client, manifest, probe, interrupted["id"])
                    report["interrupted_job_recovery"] = retried
                    if (
                        retried["attempts"] <= interrupted["attempts"]
                        or retried["generation"] <= interrupted["generation"]
                        or retried["worker_id"] != replacement["metadata"]["name"]
                    ):
                        args.output.with_suffix(".failed.json").write_text(
                            json.dumps(report, indent=2) + "\n"
                        )
                        raise ValueError("interrupted GPU job did not recover with a newer lease")
                    report["pod_recovery"]["scope"] = (
                        "verified worker PID 1 paused during controlled batching window, "
                        "then its pod deleted; "
                        "newer-generation retry and post-restart CUDA inference; "
                        "not GPU kernel preemption"
                    )
    report.update(gpu_validation=True, finished_at=datetime.now(UTC).isoformat())
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"gpu_validation": True, "evidence": str(args.output)}))


if __name__ == "__main__":
    main()
