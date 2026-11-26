"""CPU Kubernetes smoke and owned-pod restart checks; requires a deployed namespace."""

import argparse
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import httpx


def kubectl(context: str, *args: str) -> str:
    return subprocess.run(
        ["kubectl", "--context", context, "-n", "infergrid", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def wait_job(client: httpx.Client, job_id: str, timeout: float = 90) -> dict:
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        response = client.get(f"/v1/jobs/{job_id}")
        response.raise_for_status()
        job = response.json()
        if job["state"] in {"succeeded", "failed", "cancelled", "expired"}:
            if job["state"] != "succeeded":
                raise RuntimeError(f"job ended in {job['state']}: {job}")
            return job
        time.sleep(0.1)
    raise TimeoutError(f"job {job_id} did not finish")


@contextmanager
def port_forward(context: str, port: int, log_path: Path):
    """Own the forward handle so restart tests can reconnect to the replacement pod."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        process = subprocess.Popen(
            [
                "kubectl",
                "--context",
                context,
                "-n",
                "infergrid",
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
            until = time.monotonic() + 20
            while time.monotonic() < until:
                if process.poll() is not None:
                    raise RuntimeError(f"owned port-forward failed; inspect {log_path}")
                try:
                    response = httpx.get(
                        f"http://127.0.0.1:{port}/readyz", timeout=1, trust_env=False
                    )
                    if response.status_code == 200:
                        yield f"http://127.0.0.1:{port}"
                        return
                except httpx.TransportError:
                    pass
                time.sleep(0.2)
            raise TimeoutError("owned Kubernetes port-forward did not become ready")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main() -> None:
    started_at = datetime.now(UTC).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/reference.manifest.json"))
    parser.add_argument("--output", type=Path, default=Path(".local/kubernetes-evidence.json"))
    parser.add_argument("--require-retry", action="store_true")
    args = parser.parse_args()
    if args.context != "kind-infergrid":
        parser.error("this destructive pod test is restricted to context kind-infergrid")
    token = os.environ.get("INFERGRID_TOKEN")
    if not token:
        token = (
            Path(os.environ.get("INFERGRID_TOKEN_FILE", ".local/control-token")).read_text().strip()
        )
    namespace = json.loads(kubectl(args.context, "get", "namespace", "infergrid", "-o", "json"))
    if namespace["metadata"].get("labels", {}).get("app.kubernetes.io/part-of") != "infergrid":
        raise RuntimeError("namespace ownership label is missing")
    deployment = json.loads(
        kubectl(args.context, "get", "deployment/infergrid-worker", "-o", "json")
    )
    worker_args = deployment["spec"]["template"]["spec"]["containers"][0]["args"]
    batch_wait_ms = (
        float(worker_args[worker_args.index("--batch-wait-ms") + 1])
        if "--batch-wait-ms" in worker_args
        else 5.0
    )
    expected_manifest = json.loads(args.manifest.read_text())
    # NPZ ZIP timestamps can differ: validate the bytes actually provisioned in the pod.
    manifest = json.loads(
        kubectl(
            args.context,
            "exec",
            "deployment/infergrid-control",
            "--",
            "cat",
            f"/artifacts/{args.manifest.name}",
        )
    )
    if (manifest["id"], manifest["version"]) != (
        expected_manifest["id"],
        expected_manifest["version"],
    ):
        raise RuntimeError("deployed artifact identity differs from the requested manifest")
    workload = {
        "model": manifest["id"],
        "version": manifest["version"],
        "payload": {"inputs": [[1.0] * manifest["input_width"]]},
    }
    forward_log = args.output.with_suffix(".port-forward.log")
    headers = {"Authorization": f"Bearer {token}"}
    with (
        port_forward(args.context, args.port, forward_log) as url,
        httpx.Client(base_url=url, headers=headers, timeout=15, trust_env=False) as client,
    ):
        response = client.post("/v1/models", json=manifest)
        if response.status_code not in {200, 201, 409}:
            response.raise_for_status()
        pods = json.loads(
            kubectl(args.context, "get", "pods", "-l", "app=infergrid-worker", "-o", "json")
        )
        pod_names = {pod["metadata"]["name"] for pod in pods["items"]}
        if not pod_names:
            raise RuntimeError("no owned worker pod exists")
        victim, active_at_deletion = None, None
        jobs = []
        for index in range(10):
            response = client.post("/v1/jobs", json=workload)
            response.raise_for_status()
            jobs.append(response.json()["id"])
            if index == 0 and args.require_retry:
                until = time.monotonic() + 10
                while time.monotonic() < until:
                    response = client.get(f"/v1/jobs/{jobs[0]}")
                    response.raise_for_status()
                    job = response.json()
                    if job["state"] in {"scheduled", "running"}:
                        victim = job["worker_id"]
                        active_at_deletion = {
                            name: job[name]
                            for name in ("id", "state", "worker_id", "generation", "attempts")
                        }
                        break
                    if job["state"] in {"succeeded", "failed", "expired"}:
                        raise RuntimeError(
                            "job finished before fault; use a 1000ms test batch window"
                        )
                    time.sleep(0.01)
                if not isinstance(victim, str) or victim not in pod_names:
                    raise RuntimeError("active job has no verified owned worker pod")
                kubectl(
                    args.context,
                    "delete",
                    "pod",
                    victim,
                    "--wait=false",
                    "--grace-period=0",
                    "--force",
                )
        if victim is None:
            victim = sorted(pod_names)[0]
            kubectl(
                args.context, "delete", "pod", victim, "--wait=false", "--grace-period=0", "--force"
            )
        completed = [wait_job(client, job_id) for job_id in jobs]
        if args.require_retry and not any(job["attempts"] > 1 for job in completed):
            raise RuntimeError("fault did not interrupt execution; no retry was observed")
        kubectl(args.context, "scale", "deployment/infergrid-worker", "--replicas=3")
        kubectl(args.context, "rollout", "status", "deployment/infergrid-worker", "--timeout=120s")
    kubectl(args.context, "rollout", "restart", "deployment/infergrid-control")
    kubectl(args.context, "rollout", "status", "deployment/infergrid-control", "--timeout=120s")
    with (
        port_forward(args.context, args.port, forward_log) as url,
        httpx.Client(base_url=url, headers=headers, timeout=15, trust_env=False) as client,
    ):
        # A control-plane restart preserves previously completed job results.
        for job_id in jobs:
            response = client.get(f"/v1/jobs/{job_id}")
            response.raise_for_status()
            assert response.json()["state"] == "succeeded"
        kubectl(args.context, "rollout", "restart", "deployment/infergrid-worker")
        kubectl(args.context, "rollout", "status", "deployment/infergrid-worker", "--timeout=120s")
        response = client.post("/v1/jobs", json=workload)
        response.raise_for_status()
        post_restart = wait_job(client, response.json()["id"])
        metrics = client.get("/metrics")
        metrics.raise_for_status()
        assert "infergrid_jobs" in metrics.text
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pods = json.loads(kubectl(args.context, "get", "pods", "-o", "json"))
    images = [
        {"role": pod["metadata"]["labels"].get("app"), "image_id": status["imageID"]}
        for pod in pods["items"]
        if not pod["metadata"].get("deletionTimestamp")
        for status in pod.get("status", {}).get("containerStatuses", [])
    ]
    args.output.write_text(
        json.dumps(
            {
                "started_at": started_at,
                "finished_at": datetime.now(UTC).isoformat(),
                "git_commit": subprocess.run(
                    ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
                ).stdout.strip(),
                "working_tree_dirty": bool(
                    subprocess.run(
                        ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
                    ).stdout
                ),
                "environment": {
                    "platform": platform.system(),
                    "python": platform.python_version(),
                    "gpu_count": 0,
                    "runtime": manifest["runtime"],
                },
                "context": args.context,
                "model_manifest": manifest,
                "scenario": [
                    "10 asynchronous jobs",
                    "delete one worker pod",
                    "scale to 3 workers",
                    "restart control plane",
                    "verify persisted results",
                    "restart workers",
                    "fresh cold-load inference",
                ],
                "images": images,
                "deleted_pod": victim,
                "active_at_deletion": active_at_deletion,
                "configured_batch_wait_ms": batch_wait_ms,
                "retry_required": args.require_retry,
                "completed_jobs": completed,
                "post_restart_job": post_restart,
                "retried_jobs": sum(job["attempts"] > 1 for job in completed),
                "metrics_observed": True,
            },
            indent=2,
        )
    )
    args.output.with_suffix(".prom").write_text(metrics.text)
    print(f"Kubernetes CPU smoke passed; evidence: {args.output}")


if __name__ == "__main__":
    main()
