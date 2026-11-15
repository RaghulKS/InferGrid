"""Measured HTTP load, owned-process failure experiments, and portable evidence reports."""

import asyncio
import html
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx
import numpy as np

from infergrid.security import service_token


def provenance():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "unavailable", None
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "commit": commit,
        "dirty_tree": dirty,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "httpx", "grpcio")},
    }


def summarize(records, elapsed):
    successful = [r["latency_s"] for r in records if r["state"] == "succeeded"]
    return {
        "requests": len(records),
        "succeeded": len(successful),
        "failed": len(records) - len(successful),
        "elapsed_s": elapsed,
        "throughput_rps": len(successful) / elapsed if elapsed > 0 else 0,
        "latency_s": {
            str(q): float(np.percentile(successful, q)) if successful else None
            for q in (50, 90, 95, 99)
        },
        "tail_estimate_warning": len(successful) < 1000,
    }


async def run_benchmark(url, config, output):
    count = config.get("requests", 100)
    concurrency = config.get("concurrency", 8)
    warmup = config.get("warmup", 5)
    arrival_rate = config.get("arrival_rate", 0)
    if (
        type(count) is not int
        or not 1 <= count <= 100000
        or type(concurrency) is not int
        or not 1 <= concurrency <= 256
        or not 0 <= warmup <= 1000
        or arrival_rate < 0
    ):
        raise ValueError("invalid benchmark count, concurrency, warmup or arrival rate")
    request = config["job"]
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)
    token = service_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(
        base_url=url, timeout=request.get("timeout_s", 60) + 10, headers=headers, trust_env=False
    ) as client:

        async def one(index, offered_at):
            async with semaphore:
                began = time.perf_counter()
                state, error = "failed", None
                try:
                    response = await client.post("/v1/infer", json=request)
                    response.raise_for_status()
                    data = response.json()
                    state, error = data["state"], data.get("error")
                except (httpx.HTTPError, ValueError) as exc:
                    error = str(exc)[:256]
                return {
                    "index": index,
                    "state": state,
                    "error": error,
                    "latency_s": time.perf_counter() - (offered_at if arrival_rate else began),
                    "client_queue_s": began - offered_at,
                }

        for index in range(warmup):
            result = await one(-index - 1, time.perf_counter())
            if result["state"] != "succeeded":
                raise RuntimeError(f"warmup failed: {result}")
        start = time.perf_counter()
        tasks = []
        for index in range(count):
            if arrival_rate:
                await asyncio.sleep(max(0, start + index / arrival_rate - time.perf_counter()))
            tasks.append(asyncio.create_task(one(index, time.perf_counter())))
        records = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start
    result = {"provenance": provenance(), "config": config, "summary": summarize(records, elapsed)}
    (path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (path / "summary.json").write_text(json.dumps(result, indent=2))
    return result


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_until(predicate, timeout=30):
    start = time.monotonic()
    error = None
    while time.monotonic() - start < timeout:
        try:
            value = predicate()
            if value:
                return value
        except (httpx.HTTPError, KeyError) as exc:
            error = exc
        time.sleep(0.02)
    raise TimeoutError(f"condition did not become true before deadline: {error}")


def local_demo(output, requests=100):
    """Two real worker processes; a third owned worker is killed during execution."""
    from infergrid.compression import prepare_models

    root = Path(output).resolve()
    runtime_dir = root / ".runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    artifacts = runtime_dir / "artifacts"
    prepare_models(artifacts, reference_only=True)
    manifest = json.loads((artifacts / "reference.manifest.json").read_text())
    port, grpc_port = free_port(), free_port()
    url = f"http://127.0.0.1:{port}"
    processes, streams = [], []
    exporters = {}
    ownership = runtime_dir / "ownership.json"

    def spawn(name, arguments):
        stream = (runtime_dir / f"{name}.log").open("w")
        streams.append(stream)
        env = dict(os.environ, INFERGRID_HEALTH_FILE=str(runtime_dir / f"{name}.ready"))
        command = [sys.executable, "-m", "infergrid.cli", *arguments]
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        processes.append(process)
        ownership.write_text(
            json.dumps(
                {"processes": [{"pid": p.pid, "command": p.args} for p in processes]}, indent=2
            )
        )
        return process

    def worker(name, batch_size=8, wait=5):
        metrics_port = free_port()
        exporters[name] = f"http://127.0.0.1:{metrics_port}/metrics"
        return spawn(
            name,
            [
                "worker",
                "--target",
                f"127.0.0.1:{grpc_port}",
                "--id",
                name,
                "--artifacts",
                str(artifacts),
                "--capacity",
                "8",
                "--batch-size",
                str(batch_size),
                "--batch-wait-ms",
                str(wait),
                "--metrics-port",
                str(metrics_port),
            ],
        )

    job = {
        "model": manifest["id"],
        "version": manifest["version"],
        "timeout_s": 60,
        "payload": {"inputs": [[5.1, 3.5, 1.4, 0.2]]},
    }
    token = service_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        spawn(
            "control",
            [
                "serve",
                "--db",
                str(runtime_dir / "state.db"),
                "--artifacts",
                str(artifacts),
                "--port",
                str(port),
                "--grpc-port",
                str(grpc_port),
                "--heartbeat-s",
                "2",
                "--lease-s",
                "3",
            ],
        )
        with httpx.Client(base_url=url, headers=headers, timeout=10, trust_env=False) as client:
            wait_until(lambda: client.get("/readyz").is_success)
            response = client.post("/v1/models", json=manifest)
            response.raise_for_status()
            response = client.post("/v1/jobs", json=job)
            response.raise_for_status()
            job_id = response.json()["id"]
            victim = worker("fault-victim")
            wait_until(lambda: client.get(f"/v1/jobs/{job_id}").json()["state"] == "running")
            killed_at = time.perf_counter()
            victim.kill()
            victim.wait(5)
            retrying = wait_until(
                lambda: (
                    j
                    if (j := client.get(f"/v1/jobs/{job_id}").json())["state"] == "retrying"
                    else None
                ),
                10,
            )
            detection_s = time.perf_counter() - killed_at
            recovery_worker = worker("recovery-worker")
            recovered = wait_until(
                lambda: (
                    j
                    if (j := client.get(f"/v1/jobs/{job_id}").json())["state"] == "succeeded"
                    else None
                ),
                30,
            )
            recovery = {
                "provenance": provenance(),
                "scenario": "owned_worker_process_killed",
                "state_at_kill": "running",
                "detection_s": detection_s,
                "recovery_s": time.perf_counter() - killed_at,
                "attempts": recovered["attempts"],
                "generation": recovered["generation"],
                "retry_state": retrying["state"],
                "result": recovered["result"],
                "events": client.get(f"/v1/jobs/{job_id}/events").json(),
            }
            (root / "recovery.json").write_text(json.dumps(recovery, indent=2))
            recovery_worker.terminate()
            recovery_worker.wait(10)
            results = []
            for batch_size, wait_ms in ((1, 0), (8, 5)):
                active = [
                    worker(f"worker-{batch_size}-{index}", batch_size, wait_ms)
                    for index in range(2)
                ]
                wait_until(
                    lambda: (
                        sum(w["state"] == "ready" for w in client.get("/v1/workers").json()) >= 2
                    )
                )
                for concurrency in (1, 8, 16):
                    config = {
                        "requests": requests,
                        "concurrency": concurrency,
                        "warmup": 5,
                        "job": job,
                        "batch_size": batch_size,
                        "batch_wait_ms": wait_ms,
                        "workers": 2,
                        "hardware": "CPU reference, two actual processes",
                    }
                    results.append(
                        asyncio.run(
                            run_benchmark(
                                url, config, root / f"batch-{batch_size}-concurrency-{concurrency}"
                            )
                        )
                    )
                for process in active:
                    name = process.args[process.args.index("--id") + 1]
                    with httpx.Client(trust_env=False) as metrics_client:
                        (root / f"{name}-metrics.prom").write_text(
                            metrics_client.get(exporters[name]).text
                        )
                    process.terminate()
                    process.wait(10)
                time.sleep(2.2)
            (root / "metrics.prom").write_text(client.get("/metrics").text)
        summary = {
            "provenance": provenance(),
            "recovery": recovery,
            "experiments": results,
            "physical_gpus": 0,
            "limitations": [
                "CPU reference workload only",
                "Short-run tail estimates",
                "Model-load phase interrupted; not a long GPU kernel failure",
            ],
        }
        (root / "demo.json").write_text(json.dumps(summary, indent=2))
        make_report(root, root / "report.html")
        return summary
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(5)
        for stream in streams:
            stream.close()
        ownership.write_text(
            json.dumps({"processes": [], "cleanup": "all owned processes stopped"})
        )


def make_report(results, output):
    root = Path(results)
    summaries = sorted(root.rglob("summary.json"))
    rows = []
    for path in summaries:
        data = json.loads(path.read_text())
        s, config = data["summary"], data["config"]
        rows.append(
            (
                str(path.relative_to(root)),
                config.get("concurrency"),
                config.get("batch_size"),
                s["throughput_rps"],
                s["latency_s"]["50"],
                s["latency_s"]["95"],
                s["latency_s"]["99"],
                s["failed"],
            )
        )
    table = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    bars = "".join(
        f'<text x="0" y="{i * 30 + 20}">{html.escape(row[0])}</text>'
        f'<rect x="350" y="{i * 30 + 5}" height="20" width="{row[3] * 2:.1f}" fill="#196b80"/>'
        for i, row in enumerate(rows)
    )
    document = f"""<!doctype html><meta charset="utf-8"><title>InferGrid measured evidence</title>
    <style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;color:#17252a}}
    table{{border-collapse:collapse}}td,th{{padding:8px;border-bottom:1px solid #ccc}}
    svg{{max-width:100%;overflow:visible}}code{{background:#eee}}</style>
    <h1>InferGrid measured evidence</h1><p>Raw request samples accompany every summary.
    Results below are actual CPU/service experiments. Short-run P99 estimates are uncertain;
    no physical GPU, production availability, or performance improvement is inferred.</p>
    <h2>Successful throughput (requests/second)</h2>
    <svg role="img" aria-label="Measured request throughput by configuration" width="1100"
    height="{max(50, len(rows) * 30)}">{bars}</svg><table><tr><th>Experiment</th>
    <th>Concurrency</th><th>Batch cap</th><th>RPS</th><th>P50 seconds</th><th>P95 seconds</th>
    <th>P99 seconds</th><th>Failures</th></tr>{table}</table>
    <p>Recovery evidence: <code>recovery.json</code>. Provenance: each summary JSON.
    Tensor batching is application-level; vLLM continuous batching is runtime-provided.</p>"""
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(document, encoding="utf-8")
