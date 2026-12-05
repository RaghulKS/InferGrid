"""Compare one and two independent allocated CUDA workers through real HTTP/gRPC."""

import argparse
import asyncio
import json
import os
import platform
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

from infergrid.contracts import ModelManifest


def allocated_devices():
    devices = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
    if (
        not os.getenv("SLURM_JOB_ID")
        or not os.getenv("SLURM_JOB_NAME", "").startswith("infergrid-")
        or len(devices) != 2
        or len(set(devices)) != 2
        or any(not d or d in {"all", "none", "void", "-1"} for d in devices)
    ):
        raise ValueError("requires exactly two explicitly allocated devices in an owned SLURM job")
    return devices


def free_port():
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        return connection.getsockname()[1]


async def workload(url, headers, manifest, count, expected):
    semaphore = asyncio.Semaphore(32)
    async with httpx.AsyncClient(
        base_url=url, headers=headers, timeout=120, trust_env=False
    ) as client:

        async def one(index):
            submitted = time.perf_counter()
            async with semaphore:
                response = await client.post(
                    "/v1/infer",
                    json={
                        "model": manifest.id,
                        "version": manifest.version,
                        "payload": {"inputs": [[5.1, 3.5, 1.4, 0.2]] * 256},
                        "accelerator": "cuda",
                        "precision": "fp32",
                        "timeout_s": 100,
                    },
                )
                response.raise_for_status()
                row = response.json()
                if row["state"] != "succeeded":
                    raise RuntimeError(f"GPU job failed: {row['state']}")
                values = np.asarray(row["result"]["outputs"])
                if (
                    values.shape != (256, 3)
                    or not np.isfinite(values).all()
                    or not np.allclose(values.sum(axis=1), 1, atol=1e-5)
                    or not np.allclose(values, expected, atol=1e-4, rtol=0)
                ):
                    raise ValueError("invalid GPU inference outputs")
                return {
                    "index": index,
                    "job_id": row["id"],
                    "worker": row["worker_id"],
                    "attempts": row["attempts"],
                    "started": row["started"],
                    "completed": row["completed"],
                    "output_first_row": values[0].tolist(),
                    "max_abs_error": float(np.max(np.abs(values - expected))),
                    "latency_seconds_including_client_wait": time.perf_counter() - submitted,
                }

        began = time.perf_counter()
        rows = await asyncio.gather(*(one(i) for i in range(count)))
        elapsed = time.perf_counter() - began
    timings = [r["latency_seconds_including_client_wait"] for r in rows]
    overlaps = any(
        a["worker"] != b["worker"]
        and a["started"] < b["completed"]
        and b["started"] < a["completed"]
        for a in rows
        for b in rows
    )
    return {
        "requests": count,
        "elapsed_seconds": elapsed,
        "requests_per_second": count / elapsed,
        "rows_per_second": count * 256 / elapsed,
        "placement_counts": dict(Counter(r["worker"] for r in rows)),
        "concurrent_worker_execution_intervals": overlaps,
        "latency_seconds": {f"p{p}": float(np.percentile(timings, p)) for p in (50, 95, 99)},
        "raw": rows,
    }


def probe(root, manifest_path):
    from infergrid.inventory import discover
    from scripts.gpu_experiment import kernel_evidence

    manifest = ModelManifest.model_validate_json(manifest_path.read_text())
    info = discover("CUDAExecutionProvider")
    evidence = kernel_evidence(root, manifest, np.asarray([[5.1, 3.5, 1.4, 0.2]], dtype=np.float32))
    # UUID is consumed only by the private parent; public results retain equality evidence.
    return {
        "uuid": info["gpu_uuids"][0],
        "device": {k: v for k, v in info["gpus"][0].items() if k != "uuid"},
        "driver": str(info["driver"]),
        "kernels": evidence,
    }


def run(root, output, count=128):
    devices = allocated_devices()
    if not 32 <= count <= 10000:
        raise ValueError("request count must be 32..10000")
    root = root.resolve(strict=True)
    manifest_path = root / "iris-fp32.manifest.json"
    manifest = ModelManifest.model_validate_json(manifest_path.read_text())
    import onnxruntime as ort

    from infergrid.runtimes import load_runtime

    reference = load_runtime(manifest, root)
    try:
        expected = np.asarray(
            reference.infer_batch([{"inputs": [[5.1, 3.5, 1.4, 0.2]]}])[0]["outputs"]
        )
    finally:
        reference.close()
    environment = os.environ.copy()
    report = {
        "commit": os.getenv("INFERGRID_COMMIT", "unavailable"),
        "source_archive_sha256": os.getenv("INFERGRID_SOURCE_SHA256", "unavailable"),
        "gpu_count": 2,
        "model_manifest": manifest.model_dump(),
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
        },
        "input_row": [5.1, 3.5, 1.4, 0.2],
        "expected_cpu_output": expected[0].tolist(),
        "configuration": {
            "concurrency": 32,
            "rows_per_request": 256,
            "batch_size": 8,
            "capacity_per_worker": 16,
            "policy": "least-loaded",
            "max_abs_error": 1e-4,
        },
        "limits": [
            "Two physical devices within one owned allocation; no tensor parallelism.",
            "Tiny ONNX model: transport/scheduler bottlenecks may dominate.",
            "Latency includes client waiting; separate kernel probe per device.",
        ],
    }
    processes, handles, private_probes = [], [], []
    with tempfile.TemporaryDirectory(prefix="infergrid-multi-gpu-") as temporary:
        state = Path(temporary)
        environment["INFERGRID_TOKEN"] = secrets.token_urlsafe(32)
        headers = {"Authorization": "Bearer " + environment["INFERGRID_TOKEN"]}
        http_port, grpc_port = free_port(), free_port()
        url = f"http://127.0.0.1:{http_port}"

        def launch(arguments, env, name):
            log = (state / (name + ".log")).open("w")
            handles.append(log)
            process = subprocess.Popen(
                [sys.executable, "-m", "infergrid.cli", *arguments],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(process)
            return process

        try:
            for device in devices:
                env = dict(environment, CUDA_VISIBLE_DEVICES=device)
                result = subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "scripts.multi_gpu_experiment",
                        "--probe",
                        "--artifacts",
                        str(root),
                    ],
                    env=env,
                    text=True,
                    timeout=180,
                )
                private_probes.append(json.loads(result))
            report["physical_devices_distinct"] = len({p["uuid"] for p in private_probes}) == 2
            report["devices"] = [
                {k: v for k, v in p.items() if k != "uuid"} for p in private_probes
            ]
            if not report["physical_devices_distinct"] or not all(
                p["kernels"]["gpu_kernel_observed"] for p in private_probes
            ):
                raise ValueError(
                    "two distinct CUDA-executing allocated devices were not established"
                )
            launch(
                [
                    "serve",
                    "--db",
                    str(state / "queue.db"),
                    "--artifacts",
                    str(root),
                    "--port",
                    str(http_port),
                    "--grpc-port",
                    str(grpc_port),
                    "--lease-s",
                    "15",
                    "--heartbeat-s",
                    "10",
                    "--policy",
                    "least-loaded",
                ],
                environment,
                "control",
            )
            with httpx.Client(base_url=url, headers=headers, timeout=5, trust_env=False) as client:
                until = time.monotonic() + 60
                while True:
                    try:
                        client.get("/readyz").raise_for_status()
                        break
                    except httpx.HTTPError:
                        if time.monotonic() > until:
                            raise TimeoutError("control readiness timeout") from None
                        time.sleep(0.2)
                client.post("/v1/models", json=manifest.model_dump()).raise_for_status()
                report["suites"] = []
                for size in (1, 2):
                    index = size - 1
                    env = dict(
                        environment,
                        CUDA_VISIBLE_DEVICES=devices[index],
                        INFERGRID_HEALTH_FILE=str(state / f"health-{index}"),
                    )
                    launch(
                        [
                            "worker",
                            "--target",
                            f"127.0.0.1:{grpc_port}",
                            "--id",
                            f"gpu-{index}",
                            "--artifacts",
                            str(root),
                            "--provider",
                            "CUDAExecutionProvider",
                            "--capacity",
                            "16",
                        ],
                        env,
                        f"worker-{index}",
                    )
                    until = time.monotonic() + 90
                    while len(client.get("/v1/workers").json()) < size:
                        if time.monotonic() > until:
                            raise TimeoutError("GPU worker registration timeout")
                        time.sleep(0.2)
                    # Exclude context/model cold-start from the measured repeated workload.
                    warmup = asyncio.run(workload(url, headers, manifest, 32, expected))
                    measured = asyncio.run(workload(url, headers, manifest, count, expected))
                    measured["worker_count"] = size
                    measured["warmup_placement_counts"] = warmup["placement_counts"]
                    measured["worker_resources"] = [
                        {
                            "worker": w["id"],
                            "state": w["state"],
                            "capacity": w["capacity"],
                            "memory_budget_mb": w["memory_mb"],
                            "loaded_models": w["loaded_models"],
                            "gpu_telemetry": [
                                {k: v for k, v in d.items() if k != "uuid"}
                                for d in w["inventory"]
                                .get("telemetry", w["inventory"])
                                .get("gpus", [])
                            ],
                        }
                        for w in client.get("/v1/workers").json()
                    ]
                    report["suites"].append(measured)
            report["passed"] = (
                len(report["suites"][1]["placement_counts"]) == 2
                and report["suites"][1]["concurrent_worker_execution_intervals"]
            )
        except Exception as exc:
            report.update(passed=False, error=f"{type(exc).__name__}: {exc}"[:1500])
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
            for handle in handles:
                handle.close()
            report["cleanup"] = {
                "owned_processes_stopped": all(p.poll() is not None for p in processes)
            }
            if not report.get("passed"):
                output.parent.mkdir(parents=True, exist_ok=True)
                for log in state.glob("*.log"):
                    # Failure logs stay private beside the remote report.
                    (output.parent / (output.stem + "-" + log.name)).write_bytes(log.read_bytes())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/multi-gpu.json"))
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe(args.artifacts, args.artifacts / "iris-fp32.manifest.json")))
    else:
        result = run(args.artifacts, args.output, args.requests)
        print(json.dumps({"passed": result["passed"]}))
        raise SystemExit(0 if result["passed"] else 1)
