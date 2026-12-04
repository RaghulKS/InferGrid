"""Reproducible real HTTP/gRPC CPU experiments; no simulated service delays."""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import numpy as np
import psutil
from pydantic import BaseModel, ConfigDict, Field

from infergrid.artifacts import sha256_file, validate_manifest
from infergrid.benchmarks import free_port, make_report, provenance, run_benchmark, wait_until
from infergrid.compression import manifest_for
from infergrid.contracts import NumericalGate
from infergrid.runtimes import load_runtime
from infergrid.security import service_token


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    requests: int = Field(default=48, ge=8, le=2000)
    repetitions: int = Field(default=2, ge=1, le=5)
    concurrency: int = Field(default=8, ge=1, le=128)
    workers: list[int] = Field(default=[1, 2, 3], min_length=1, max_length=3)
    policies: list[str] = Field(default=["fifo", "least-loaded", "best-fit", "locality"])
    arrival_rates: list[float] = Field(default=[5.0, 50.0, 300.0])
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    ort_threads: int = Field(default=1, ge=1, le=8)
    edge_only: bool = False
    sections: list[str] = Field(default=["scaling", "policies", "locality", "overload"])

    def checked(self):
        if set(self.workers) - {1, 2, 3} or len(set(self.workers)) != len(self.workers):
            raise ValueError("workers must be unique counts from 1, 2, 3")
        if not self.policies or set(self.policies) - {
            "fifo",
            "least-loaded",
            "best-fit",
            "locality",
        }:
            raise ValueError("unsupported policy")
        if not self.arrival_rates or any(not 0 < rate <= 10000 for rate in self.arrival_rates):
            raise ValueError("arrival rates must be finite and in (0, 10000]")
        if not self.sections or set(self.sections) - {
            "scaling",
            "policies",
            "locality",
            "overload",
        }:
            raise ValueError("unsupported experiment section")
        return self


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def prepare(root, seed):
    """Two actual trained ONNX classifiers; holdout bytes explicitly identify the dataset."""
    from skl2onnx import to_onnx
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier

    root.mkdir(parents=True)
    dataset = load_iris()
    train_x, test_x, train_y, test_y = train_test_split(
        dataset.data.astype(np.float32),
        dataset.target,
        test_size=0.2,
        stratify=dataset.target,
        random_state=seed,
    )
    identity = {
        "name": "sklearn.datasets.load_iris",
        "content_sha256": hashlib.sha256(
            dataset.data.astype("<f8").tobytes() + dataset.target.astype("<i8").tobytes()
        ).hexdigest(),
        "test_sha256": hashlib.sha256(test_x.tobytes() + test_y.tobytes()).hexdigest(),
        "seed": seed,
        "train_samples": len(train_x),
        "test_samples": len(test_x),
        "license": "CC-BY-4.0",
    }
    manifests, expected = [], {}
    for width in (32, 64):
        classifier = MLPClassifier(
            hidden_layer_sizes=(width,),
            activation="relu",
            solver="lbfgs",
            random_state=seed,
            max_iter=2000,
        ).fit(train_x, train_y)
        graph = to_onnx(
            classifier, train_x[:1], target_opset=17, options={id(classifier): {"zipmap": False}}
        )
        graph.ir_version = 9
        path = root / f"iris-{width}.onnx"
        path.write_bytes(graph.SerializeToString())
        reference = classifier.predict_proba(test_x)
        manifest = manifest_for(path, model_id=f"iris-{width}", version="1").model_copy(
            update={
                "provenance": json.dumps(identity, sort_keys=True),
                "numerical_gate": NumericalGate(
                    inputs=test_x.tolist(), expected=reference.tolist(), max_abs_error=0.001
                ),
            }
        )
        validate_manifest(manifest, root)
        manifests.append(manifest)
        expected[manifest.id] = reference
    return manifests, test_x, test_y, expected, identity


def evaluation(root, manifests, inputs, labels, expected):
    records = []
    for manifest in manifests:
        before = psutil.Process().memory_info().rss
        began = time.perf_counter()
        runtime = load_runtime(manifest, root)
        load_s = time.perf_counter() - began
        try:
            payload = {"inputs": inputs.tolist()}
            began = time.perf_counter()
            first = runtime.infer_batch([payload])[0]["outputs"]
            first_s = time.perf_counter() - began
            timings = []
            for _ in range(100):
                began = time.perf_counter()
                output = runtime.infer_batch([payload])[0]["outputs"]
                timings.append(time.perf_counter() - began)
            np.testing.assert_allclose(output, expected[manifest.id], atol=0.001, rtol=0)
            records.append(
                {
                    "manifest": manifest.model_dump(),
                    "load_s": load_s,
                    "first_inference_s": first_s,
                    "warm_inference_s": timings,
                    "accuracy": float(np.mean(np.argmax(first, axis=1) == labels)),
                    "max_abs_error": float(
                        np.max(np.abs(np.asarray(output) - expected[manifest.id]))
                    ),
                    "rss_before_bytes": before,
                    "rss_loaded_bytes": psutil.Process().memory_info().rss,
                    "failures": 0,
                }
            )
        finally:
            runtime.close()
    rejected = manifests[0].model_copy(
        update={
            "id": "iris-rejected",
            "numerical_gate": NumericalGate(
                inputs=inputs.tolist(),
                expected=np.zeros((len(inputs), 3)).tolist(),
                max_abs_error=0,
            ),
        }
    )
    try:
        validate_manifest(rejected, root)
    except ValueError as exc:
        rejection = {"manifest": rejected.model_dump(), "rejected": True, "error": str(exc)}
    else:
        raise AssertionError("invalid golden outputs were accepted")
    return {"configurations": records, "failed_numerical_gate": rejection}


class Service:
    """Only exact owned child handles are stopped; mutable state stays under .runtime."""

    def __init__(self, root, artifacts, source, policy, workers, *, queue_limit=1000):
        self.root, self.artifacts, self.source = root, artifacts, source
        self.policy, self.worker_count, self.queue_limit = policy, workers, queue_limit
        self.private = root / ".runtime"
        self.private.mkdir(parents=True)
        self.processes, self.streams = [], []
        self.port, self.grpc_port = free_port(), free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        token = service_token()
        self.client = httpx.Client(
            base_url=self.url,
            timeout=90,
            trust_env=False,
            headers={"Authorization": f"Bearer {token}"} if token else {},
        )
        self.stopped = threading.Event()
        self.samples = []

    def spawn(self, name, arguments):
        stream = (self.private / f"{name}.log").open("w", encoding="utf-8")
        self.streams.append(stream)
        env = dict(
            os.environ,
            PYTHONPATH=str(self.source),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            INFERGRID_HEALTH_FILE=str(self.private / f"{name}.ready"),
        )
        process = subprocess.Popen(
            [sys.executable, "-m", "infergrid.cli", *arguments],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
        )
        self.processes.append(process)
        write_json(self.private / "ownership.json", {"pids": [p.pid for p in self.processes]})
        return process

    def __enter__(self):
        try:
            self.spawn(
                "control",
                [
                    "serve",
                    "--db",
                    str(self.private / "state.db"),
                    "--artifacts",
                    str(self.artifacts),
                    "--port",
                    str(self.port),
                    "--grpc-port",
                    str(self.grpc_port),
                    "--heartbeat-s",
                    "6",
                    "--lease-s",
                    "10",
                    "--policy",
                    self.policy,
                    "--queue-limit",
                    str(self.queue_limit),
                ],
            )
            wait_until(lambda: self.client.get("/readyz").is_success, 60)
            for index in range(self.worker_count):
                self.spawn(
                    f"worker-{index}",
                    [
                        "worker",
                        "--target",
                        f"127.0.0.1:{self.grpc_port}",
                        "--artifacts",
                        str(self.artifacts),
                        "--id",
                        f"cpu-{index}",
                        "--capacity",
                        "1",
                        "--batch-size",
                        "1",
                        "--batch-wait-ms",
                        "0",
                    ],
                )
            wait_until(lambda: len(self.client.get("/v1/workers").json()) == self.worker_count, 60)
            self.sampler = threading.Thread(target=self.sample, daemon=True)
            self.sampler.start()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def sample(self):
        while not self.stopped.is_set():
            try:
                with sqlite3.connect(self.private / "state.db", timeout=2) as db:
                    counts = dict(db.execute("SELECT state,COUNT(*) FROM jobs GROUP BY state"))
                rss, cpu = 0, 0.0
                for child in self.processes:
                    try:
                        for process in [
                            psutil.Process(child.pid),
                            *psutil.Process(child.pid).children(recursive=True),
                        ]:
                            rss += process.memory_info().rss
                            cpu += sum(process.cpu_times()[:2])
                    except psutil.Error:
                        pass
                self.samples.append(
                    {"at": time.time(), "jobs": counts, "rss_bytes": rss, "cpu_s": cpu}
                )
            except sqlite3.Error:
                pass
            self.stopped.wait(0.2)

    def register(self, manifests):
        for manifest in manifests:
            self.client.post("/v1/models", json=manifest.model_dump()).raise_for_status()

    def collect(self, directory, expected):
        records = [
            json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()
        ]
        observations = []
        for record in records:
            if not record["job_id"]:
                continue
            job = self.client.get(f"/v1/jobs/{record['job_id']}").json()
            events = self.client.get(f"/v1/jobs/{record['job_id']}/events").json()
            if job["state"] == "succeeded":
                np.testing.assert_allclose(
                    job["result"]["outputs"], expected[record["model"]], atol=0.001, rtol=0
                )
            observations.append(
                {
                    "id": job["id"],
                    "state": job["state"],
                    "model": record["model"],
                    "worker": job["worker_id"],
                    "attempts": job["attempts"],
                    "created": job["created"],
                    "started": job["started"],
                    "completed": job["completed"],
                    "output_verified": job["state"] == "succeeded",
                    "events": events,
                }
            )
        scheduled = [e for row in observations for e in row["events"] if e["kind"] == "scheduled"]
        queues = [e["detail"]["queue_wait_s"] for e in scheduled]
        result = {
            "jobs": observations,
            "placement": dict(Counter(row["worker"] for row in observations)),
            "queue_wait_s": {
                str(q): float(np.percentile(queues, q)) if queues else None for q in (50, 95, 99)
            },
            "worker_inventory": self.client.get("/v1/workers").json(),
        }
        # Sessions and raw worker identity remain private; public inventory needs no secrets.
        for worker in result["worker_inventory"]:
            worker.pop("session", None)
        write_json(directory / "execution.json", result)
        return result

    def __exit__(self, *_):
        self.stopped.set()
        if hasattr(self, "sampler"):
            self.sampler.join(5)
        descendants = []
        for process in self.processes:
            if process.poll() is None:
                try:
                    descendants.extend(psutil.Process(process.pid).children(recursive=True))
                except psutil.Error:
                    pass
        for process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(5)
        # Windows TerminateProcess does not run the parent's Python finally blocks.
        # These Process objects were obtained only from our exact live child handles.
        for child in descendants:
            try:
                if child.is_running():
                    child.terminate()
            except psutil.NoSuchProcess:
                pass
        _, remaining = psutil.wait_procs(descendants, timeout=5)
        for child in remaining:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        _, remaining = psutil.wait_procs(remaining, timeout=5)
        if remaining:
            raise RuntimeError("owned runtime descendant cleanup did not complete")
        for stream in self.streams:
            stream.close()
        self.client.close()
        write_json(self.root / "resource-samples.json", self.samples)
        write_json(
            self.private / "ownership.json",
            {"pids": [], "cleanup": "all exact owned handles stopped"},
        )


def constraints():
    result = {
        "ort_threads": os.environ.get("INFERGRID_ORT_THREADS", "1"),
        "cpu_count": os.cpu_count(),
    }
    for name in (
        "memory.max",
        "memory.current",
        "memory.peak",
        "memory.events",
        "memory.swap.max",
        "memory.swap.current",
        "cpu.max",
        "cpu.stat",
    ):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            result[name] = path.read_text().strip()
    return result


def run(config, output):
    config = ExperimentConfig.model_validate(config).checked()
    root = Path(output).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("output must be empty; preserve previous evidence with a new directory")
    root.mkdir(parents=True, exist_ok=True)
    private = root / ".runtime"
    private.mkdir()
    frozen = private / "source"
    shutil.copytree(Path(__file__).resolve().parents[1] / "src", frozen)
    source_manifest = {
        str(path.relative_to(frozen)).replace("\\", "/"): sha256_file(path)
        for path in sorted(frozen.rglob("*.py"))
    }
    write_json(
        root / "source-manifest.json",
        {"files_sha256": source_manifest, "runner_sha256": sha256_file(Path(__file__))},
    )
    before = provenance()
    write_json(root / "config.json", config.model_dump())
    os.environ["INFERGRID_ORT_THREADS"] = str(config.ort_threads)
    artifacts = private / "artifacts"
    manifests, inputs, labels, expected, dataset = prepare(artifacts, config.seed)
    write_json(root / "manifests.json", [m.model_dump() for m in manifests])
    write_json(root / "dataset.json", dataset)
    write_json(root / "evaluation.json", evaluation(artifacts, manifests, inputs, labels, expected))
    jobs = [
        {
            "model": m.id,
            "version": m.version,
            "payload": {"inputs": inputs.tolist()},
            "timeout_s": 90,
        }
        for m in manifests
    ]
    experiments = []

    def scenario(
        name,
        workers,
        policy,
        jobs_to_run,
        *,
        requests=None,
        arrival_rate=0,
        queue_limit=1000,
        warmup=4,
    ):
        directory = root / name
        with Service(
            directory, artifacts, frozen, policy, workers, queue_limit=queue_limit
        ) as service:
            service.register(manifests)
            benchmark = {
                "requests": requests or config.requests,
                "concurrency": config.concurrency,
                "warmup": warmup,
                "arrival_rate": arrival_rate,
                "jobs": jobs_to_run,
                "worker_count": workers,
                "policy": policy,
                "runtime": "onnx",
                "provider": "CPUExecutionProvider",
                "ort_threads": config.ort_threads,
                "dataset": dataset,
                "manifests_sha256": [m.sha256 for m in manifests],
                "batch_size": 1,
                "batch_wait_ms": 0,
                "queue_limit": queue_limit,
            }
            result = asyncio.run(run_benchmark(service.url, benchmark, directory))
            execution = service.collect(directory, expected)
            if queue_limit < config.concurrency:
                recovery = service.client.post("/v1/infer", json=jobs[0])
                recovery.raise_for_status()
                recovered = recovery.json()
                if recovered["state"] != "succeeded":
                    raise AssertionError("service did not recover after overload")
                np.testing.assert_allclose(
                    recovered["result"]["outputs"], expected[jobs[0]["model"]], atol=0.001, rtol=0
                )
                write_json(
                    directory / "post-overload.json",
                    {"state": recovered["state"], "verified": True},
                )
            experiments.append(
                {
                    "name": name,
                    "summary": result["summary"],
                    "queue_wait_s": execution["queue_wait_s"],
                    "placement": execution["placement"],
                    "workers": workers,
                    "policy": policy,
                }
            )
            (directory / "metrics.prom").write_text(service.client.get("/metrics").text)
        write_json(
            root / "execution-progress.json", {"completed": [e["name"] for e in experiments]}
        )

    if config.edge_only:
        scenario("edge-service", 1, "locality", [jobs[0]])
    else:
        for repetition in range(config.repetitions):
            for count in config.workers if "scaling" in config.sections else []:
                scenario(f"scaling-{count}-r{repetition}", count, "least-loaded", [jobs[0]])
            for policy in config.policies if "policies" in config.sections else []:
                scenario(f"policy-{policy}-r{repetition}", 2, policy, jobs, requests=16)
            for policy in ("least-loaded", "locality") if "locality" in config.sections else []:
                scenario(f"locality-{policy}-r{repetition}", 2, policy, jobs, requests=16)
        for rate in config.arrival_rates if "overload" in config.sections else []:
            scenario(f"overload-{rate:g}", 1, "fifo", [jobs[0]], arrival_rate=rate, queue_limit=2)
    summary = {
        "provenance": before,
        "config": config.model_dump(),
        "dataset": dataset,
        "constraints_after_run": constraints(),
        "experiments": experiments,
        "physical_gpus": 0,
        "limitations": [
            "Shared CPU host and tiny Iris models; actual service overhead, no GPU measurements.",
            "Short runs and small tails; no production SLO or scaling speedup is presumed.",
            "Capacity one, no batching; model switches include actual process initialization.",
            "CPU/memory samples include child processes; RSS can double-count shared pages.",
            "No simulated inference delays. Offered load is bounded by client concurrency.",
        ],
    }
    write_json(root / "suite.json", summary)
    make_report(root, root / "report.html")
    return summary


def analyze(root):
    """Derive comparisons only from the retained measured observations."""
    root = Path(root)
    frozen = root / ".runtime/source"
    if frozen.is_dir():
        manifest = json.loads((root / "source-manifest.json").read_text())["files_sha256"]
        with ZipFile(root / "source-snapshot.zip", "w", compression=ZIP_DEFLATED) as archive:
            for name, digest in manifest.items():
                path = frozen / name
                if sha256_file(path) != digest:
                    raise ValueError("frozen source differs from its captured manifest")
                archive.write(path, name)
    rows = []
    for path in sorted(root.glob("*/summary.json")):
        result = json.loads(path.read_text())
        execution = json.loads((path.parent / "execution.json").read_text())
        samples = json.loads((path.parent / "resource-samples.json").read_text())
        workers = result["config"]["worker_count"]
        counts = [execution["placement"].get(f"cpu-{index}", 0) for index in range(workers)]
        transitions, previous = 0, {}
        decisions = sorted(
            (event["seq"], job["worker"], job["model"])
            for job in execution["jobs"]
            for event in job["events"]
            if event["kind"] == "scheduled"
        )
        for _, worker, model in decisions:
            transitions += worker in previous and previous[worker] != model
            previous[worker] = model
        durations = [
            job["completed"] - job["started"]
            for job in execution["jobs"]
            if job["completed"] is not None and job["started"] is not None
        ]
        warmup_path = path.parent / "warmup-jobs.json"
        warmup_jobs = json.loads(warmup_path.read_text()) if warmup_path.exists() else []
        database = path.parent / ".runtime/state.db"
        if database.is_file() and execution["jobs"]:
            warmup_jobs = []
            first_measured = min(job["created"] for job in execution["jobs"])
            with sqlite3.connect(database) as db:
                for identifier, request, created, started, completed in db.execute(
                    "SELECT id,request,created,started,completed FROM jobs "
                    "WHERE created<? ORDER BY created",
                    (first_measured,),
                ):
                    warmup_jobs.append(
                        {
                            "job_id": identifier,
                            "model": json.loads(request)["model"],
                            "admission_to_completion_s": completed - created if completed else None,
                            "start_to_completion_s": completed - started
                            if completed and started
                            else None,
                        }
                    )
            write_json(warmup_path, warmup_jobs)
        rows.append(
            {
                "name": path.parent.name,
                "config": result["config"],
                "summary": result["summary"],
                "queue_wait_s": execution["queue_wait_s"],
                "placement": execution["placement"],
                "placement_jain_fairness": sum(counts) ** 2 / (workers * sum(c * c for c in counts))
                if any(counts)
                else None,
                "consecutive_measured_model_transitions": transitions,
                "started_to_completed_s": {
                    str(q): float(np.percentile(durations, q)) if durations else None
                    for q in (50, 95, 99)
                },
                "peak_sampled_process_rss_bytes": max(
                    (s["rss_bytes"] for s in samples), default=None
                ),
                "peak_sampled_queue_depth": max(
                    (s["jobs"].get("queued", 0) for s in samples), default=0
                ),
                "warmup_jobs": warmup_jobs,
            }
        )
    result = {
        "experiments": rows,
        "limitations": [
            "Placement fairness compares job counts, not resource-time fairness.",
            "Model transitions exclude warmup and initial loads; actual load count can differ.",
            "Started-to-completed includes loading and execution; it is not kernel-only latency.",
            "RSS can include shared pages; queue peaks between 200 ms samples can be missed.",
        ],
    }
    write_json(root / "analysis.json", result)
    return result


def plot(root):
    """Standard static plots, preserving repetitions and small-sample limitations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    output = root / "figures"
    output.mkdir(exist_ok=True)
    experiments = []
    for directory in root.iterdir():
        if (directory / "suite.json").is_file():
            experiments.extend(analyze(directory)["experiments"])

    def save(figure, name, title):
        figure.suptitle(title + "\nShared host; short runs; uncertain tail estimates")
        figure.tight_layout()
        figure.savefig(output / name)
        plt.close(figure)

    rows = [r for r in experiments if r["name"].startswith("scaling-")]
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for repetition in sorted({r["name"].split("-r")[-1] for r in rows}):
            selected = sorted(
                (r for r in rows if r["name"].endswith(f"-r{repetition}")),
                key=lambda r: r["config"]["worker_count"],
            )
            x = [r["config"]["worker_count"] for r in selected]
            axes[0].plot(
                x,
                [r["summary"]["throughput_rps"] for r in selected],
                "o-",
                label=f"run {repetition}",
            )
            axes[1].plot(x, [r["summary"]["latency_s"]["95"] for r in selected], "o-")
        axes[0].set_ylabel("Successful requests / second")
        axes[1].set_ylabel("P95 client latency (seconds)")
        axes[0].legend()
        for axis in axes:
            axis.set_xlabel("Actual independent CPU workers")
            axis.set_xticks([1, 2, 3])
            axis.grid(alpha=0.2)
        save(fig, "cpu-worker-scaling.svg", "Measured 1/2/3-worker ONNX service")
    rows = [r for r in experiments if r["name"].startswith("policy-")]
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        policies = ["fifo", "least-loaded", "best-fit", "locality"]
        for index, policy in enumerate(policies):
            selected = [r for r in rows if r["config"]["policy"] == policy]
            axes[0].scatter(
                [index] * len(selected), [r["summary"]["throughput_rps"] for r in selected]
            )
            axes[1].scatter([index] * len(selected), [r["queue_wait_s"]["95"] for r in selected])
        for axis in axes:
            axis.set_xticks(range(len(policies)), policies, rotation=20)
            axis.grid(alpha=0.2)
        axes[0].set_ylabel("Successful requests / second")
        axes[1].set_ylabel("P95 measured queue wait (seconds)")
        save(fig, "cpu-policies.svg", "Four actual policies, two real ONNX models")
    rows = [r for r in experiments if r["name"].startswith("locality-")]
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        labels = [r["name"].replace("locality-", "") for r in rows]
        axes[0].bar(labels, [r["consecutive_measured_model_transitions"] for r in rows])
        axes[0].set_ylabel("Observed consecutive model changes per worker")
        axes[1].bar(labels, [r["summary"]["mean_latency_s"] for r in rows])
        axes[1].set_ylabel("Mean actual request latency (seconds)")
        for axis in axes:
            axis.tick_params(axis="x", rotation=30)
        save(fig, "cpu-locality.svg", "Measured locality outcomes; no presumed improvement")
    evaluation_path = next(
        (p / "evaluation.json" for p in root.iterdir() if (p / "suite.json").is_file()), None
    )
    if evaluation_path:
        configurations = json.loads(evaluation_path.read_text())["configurations"]
        fig, axis = plt.subplots(figsize=(8, 4))
        for row in configurations:
            axis.plot(
                ["Runtime construction", "First inference", "Median warm inference"],
                [
                    row["load_s"],
                    row["first_inference_s"],
                    float(np.median(row["warm_inference_s"])),
                ],
                "o-",
                label=row["manifest"]["id"],
            )
        axis.set_yscale("log")
        axis.set_ylabel("Seconds, direct CPU ONNX runtime")
        axis.legend()
        save(fig, "cpu-cold-warm.svg", "Actual load, first-use and warm inference timings")
    rows = sorted(
        [r for r in experiments if r["name"].startswith("overload-")],
        key=lambda r: r["summary"]["offered_request_rate"],
    )
    if rows:
        rates = [r["summary"]["offered_request_rate"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].plot(rates, [r["summary"]["throughput_rps"] for r in rows], "o-")
        axes[0].set_ylabel("Successful requests / second")
        for quantile in ("50", "95", "99"):
            axes[1].plot(
                rates,
                [r["summary"]["latency_s"][quantile] for r in rows],
                "o-",
                label=f"P{quantile}",
            )
        axes[1].set_ylabel("Successful request latency (seconds)")
        axes[1].legend()
        axes[2].plot(rates, [r["summary"]["rejection_rate"] for r in rows], "o-", label="rejected")
        axes[2].plot(rates, [r["summary"]["timeout_rate"] for r in rows], "o-", label="timed out")
        axes[2].set_ylabel("Fraction of offered requests")
        axes[2].legend()
        for axis in axes:
            axis.set_xscale("log")
            axis.set_xlabel("Measured offered requests / second")
            axis.grid(alpha=0.2)
        save(fig, "cpu-offered-load.svg", "Actual overload, bounded queue and rejection behavior")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(rates, [r["queue_wait_s"]["95"] for r in rows], "o-")
        axes[0].set_ylabel("P95 admitted-job queue wait (seconds)")
        axes[1].plot(rates, [r["peak_sampled_queue_depth"] for r in rows], "o-")
        axes[1].set_ylabel("Peak sampled queued jobs")
        for axis in axes:
            axis.set_xscale("log")
            axis.set_xlabel("Measured offered requests / second")
        save(fig, "cpu-overload-queue.svg", "Queue observations during bounded overload")
    return [str(path) for path in sorted(output.glob("*.svg"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--analyze", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.plot:
        print(json.dumps({"figures": plot(args.plot)}))
        return
    if args.analyze:
        result = analyze(args.analyze)
        print(json.dumps({"experiments_analyzed": len(result["experiments"])}))
        return
    if not args.config or not args.output:
        parser.error("--config and --output are required to execute experiments")
    result = run(json.loads(args.config.read_text()), args.output)
    print(json.dumps({"output": str(args.output), "experiments": len(result["experiments"])}))


if __name__ == "__main__":
    main()
