"""Exercise actual CPU exporters and Prometheus; test alerts on labeled virtual time."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import httpx
from prometheus_client.parser import text_string_to_metric_families

from infergrid.benchmarks import free_port, provenance, wait_until
from infergrid.compression import prepare_models
from infergrid.contracts import ModelManifest
from infergrid.proto import control_pb2 as pb
from infergrid.proto import control_pb2_grpc as rpc
from infergrid.runtimes import load_runtime

ROOT = Path(__file__).resolve().parents[1]


def samples(text):
    return [sample for family in text_string_to_metric_families(text) for sample in family.samples]


def value(text, name, labels=None):
    return sum(
        sample.value
        for sample in samples(text)
        if sample.name == name and all(sample.labels.get(k) == v for k, v in (labels or {}).items())
    )


def fault_helpers():
    spec = importlib.util.spec_from_file_location(
        "infergrid_fault_helpers", ROOT / "scripts/fault_experiments.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rules_metadata(path):
    """Read the deliberately simple maintained alert metadata without a YAML dependency."""
    result, row = [], None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith("- alert: "):
            row = {"name": line.split(": ", 1)[1]}
            result.append(row)
        elif row is not None and line.startswith("labels: {severity: "):
            row["severity"] = line.removeprefix("labels: {severity: ").removesuffix("}")
        elif row is not None and line.startswith("annotations: {summary: "):
            row["summary"] = json.loads(
                line.removeprefix("annotations: {summary: ").removesuffix("}")
            )
    return result


def dashboard_queries(client, directory):
    result = []
    for path in sorted(directory.glob("*.json")):
        dashboard = json.loads(path.read_text())
        for panel in dashboard["panels"]:
            for target in panel["targets"]:
                response = client.get("/api/v1/query", params={"query": target["expr"]})
                response.raise_for_status()
                data = response.json()
                if data.get("status") != "success":
                    raise ValueError(f"dashboard query rejected: {path.name}/{panel['title']}")
                result.append(
                    {
                        "dashboard": path.name,
                        "panel": panel["title"],
                        "expression": target["expr"],
                        "returned_series": len(data["data"]["result"]),
                        "status": "success",
                    }
                )
    return result


def gpu_trace_sample(path):
    document = json.loads(path.read_text())
    found = []

    def visit(node):
        if isinstance(node, dict):
            if {"used_bytes", "free_bytes"} <= node.keys():
                used, free = float(node["used_bytes"]), float(node["free_bytes"])
                if used >= 0 and free >= 0 and used + free > 0:
                    found.append((used / (used + free), used, free))
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(document)
    if document.get("gpu_count") != 1 or not found:
        raise ValueError("GPU alert source requires actual one-device telemetry samples")
    ratio, used, free = max(found)
    return {
        "pressure_ratio": ratio,
        "used_bytes": used,
        "free_bytes": free,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": str(path),
        "sample_count": len(found),
    }


def recorded_gpu_metrics(path, metadata_path):
    text = path.read_text()
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("gpu_count") != 1:
        raise ValueError("recorded metrics require actual one-device allocation metadata")
    names = (
        "infergrid_gpu_memory_used_bytes",
        "infergrid_gpu_memory_free_bytes",
        "infergrid_gpu_temperature_celsius",
        "infergrid_gpu_power_watts",
        "infergrid_output_tokens_total",
        "infergrid_generation_seconds_count",
        "infergrid_generation_ttft_seconds_count",
        "infergrid_generation_itl_estimate_seconds_count",
    )
    observed = {name: value(text, name) for name in names}
    if not all(v > 0 for v in observed.values()):
        raise ValueError("actual GPU/generation metric observations are missing")
    declared = metadata["hardware"]["gpus"][0]["total_bytes"]
    if (
        observed["infergrid_gpu_memory_used_bytes"] + observed["infergrid_gpu_memory_free_bytes"]
        != declared
    ):
        raise ValueError("recorded allocation memory does not match hardware metadata")
    return {
        "scope": "retained actual GPU worker/adapter snapshot; separate from the CPU host",
        "source": path.as_posix(),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "metadata_source": metadata_path.as_posix(),
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "source_archive_sha256": metadata.get("source_archive_sha256"),
        "gpu_count": 1,
        "observed": observed,
        "memory_pressure_ratio": observed["infergrid_gpu_memory_used_bytes"] / declared,
        "positive_sustained_gpu_pressure_alert_observed": False,
    }


def alert_fixture(output, snapshots, rules_path, gpu_source=None):
    all_samples = [sample for snapshot in snapshots.values() for sample in samples(snapshot)]

    def maximum(name, labels=None):
        return max(
            (
                s.value
                for s in all_samples
                if s.name == name and all(s.labels.get(k) == v for k, v in (labels or {}).items())
            ),
            default=0,
        )

    inputs = [
        {"series": 'up{job="infergrid-control"}', "values": "0+0x10"},
        {
            "series": 'infergrid_workers{state="unavailable"}',
            "values": f"{maximum('infergrid_workers', {'state': 'unavailable'})}+0x10",
        },
        {
            "series": 'infergrid_jobs{state="queued"}',
            "values": f"{maximum('infergrid_jobs', {'state': 'queued'})}+0x10",
        },
    ]
    for outcome in ("succeeded", "failed", "expired", "cancelled"):
        count = maximum("infergrid_job_completions_total", {"outcome": outcome})
        inputs.append(
            {
                "series": f'infergrid_job_completions_total{{outcome="{outcome}"}}',
                "values": f"0 {count}+0x9",
            }
        )
    for name in ("infergrid_lease_expirations_total", "infergrid_model_load_failures_total"):
        inputs.append({"series": name, "values": f"0 {maximum(name)}+0x9"})
    buckets = {
        s.labels["le"] for s in all_samples if s.name == "infergrid_job_duration_seconds_bucket"
    }
    for bucket in sorted(buckets):
        inputs.append(
            {
                "series": f'infergrid_job_duration_seconds_bucket{{le="{bucket}"}}',
                "values": "0 "
                + str(maximum("infergrid_job_duration_seconds_bucket", {"le": bucket}))
                + "+0x9",
            }
        )
    gpu = (
        gpu_trace_sample(gpu_source)
        if gpu_source
        else {
            "used_bytes": 0,
            "free_bytes": 0,
            "pressure_ratio": 0,
            "source": "synthetic absent-device negative control",
        }
    )
    inputs.extend(
        [
            {"series": "infergrid_gpu_memory_used_bytes", "values": f"{gpu['used_bytes']}+0x10"},
            {"series": "infergrid_gpu_memory_free_bytes", "values": f"{gpu['free_bytes']}+0x10"},
        ]
    )
    tests = []
    for rule in rules_metadata(rules_path):
        labels = {"severity": rule["severity"]}
        if rule["name"] == "InferGridControlUnavailable":
            labels["job"] = "infergrid-control"
        tests.append(
            {
                "eval_time": "3m",
                "alertname": rule["name"],
                "exp_alerts": []
                if rule["name"] == "InferGridGpuMemoryPressure" and gpu["pressure_ratio"] <= 0.9
                else [{"exp_labels": labels, "exp_annotations": {"summary": rule["summary"]}}],
            }
        )
    fixture = {
        "rule_files": ["alerts.yaml"],
        "evaluation_interval": "1m",
        "tests": [
            {
                "name": "real CPU values and optional external GPU trace on synthetic virtual time",
                "interval": "1m",
                "input_series": inputs,
                "alert_rule_test": tests,
            }
        ],
    }
    shutil.copyfile(rules_path, output / "alerts.yaml")
    (output / "alert-tests.json").write_text(json.dumps(fixture, indent=2) + "\n")
    return {
        "source": "observed source-series maxima/deltas from the real controlled CPU experiment",
        "timing": "synthetic sample spacing and sustained gauges; no real alert-duration claim",
        "gpu": gpu,
        "expected_cpu_alerts": 7,
        "expected_gpu_alerts": int(gpu["pressure_ratio"] > 0.9),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/observability/current")
    )
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--prometheus-bin", type=Path, required=True)
    parser.add_argument("--promtool-bin", type=Path, required=True)
    parser.add_argument(
        "--gpu-source",
        type=Path,
        help="Actual retained one-GPU experiment JSON; used only for alert-source fixture",
    )
    parser.add_argument("--gpu-worker-metrics", type=Path)
    parser.add_argument("--gpu-metadata", type=Path)
    args = parser.parse_args()
    if bool(args.gpu_worker_metrics) != bool(args.gpu_metadata):
        parser.error("GPU worker metrics and metadata must be supplied together")
    output, runtime = args.output.resolve(), args.runtime_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(parents=True, exist_ok=True)
    artifacts = runtime / "artifacts"
    prepare_models(artifacts, reference_only=True)
    manifest = json.loads((artifacts / "reference.manifest.json").read_text())
    snapshot = runtime / f"source-{time.time_ns()}"
    shutil.copytree(ROOT / "src", snapshot / "src", ignore=shutil.ignore_patterns("__pycache__"))
    source = provenance()
    source["executed_service_snapshot_files"] = {
        str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(snapshot.rglob("*"))
        if p.is_file()
    }
    source["executed_service_snapshot_sha256"] = hashlib.sha256(
        json.dumps(source["executed_service_snapshot_files"], sort_keys=True).encode()
    ).hexdigest()
    helpers = fault_helpers()
    lab = helpers.Lab(
        runtime / f"service-{time.time_ns()}",
        artifacts,
        [manifest],
        queue_limit=200,
        source_root=snapshot,
    )
    snapshots, exporters = {}, {}
    worker_ports = {name: free_port() for name in ("bad", "primary", "replacement")}
    prom_port = free_port()
    prom = httpx.Client(base_url=f"http://127.0.0.1:{prom_port}", timeout=5, trust_env=False)

    def query(expression):
        response = prom.get("/api/v1/query", params={"query": expression})
        response.raise_for_status()
        return response.json()["data"]["result"]

    def capture(name, port=None):
        response = (
            lab.client.get("/metrics")
            if port is None
            else httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=5, trust_env=False)
        )
        response.raise_for_status()
        snapshots[name] = response.text
        (output / f"{name}.prom").write_text(response.text)
        return response.text

    def worker(name, role, empty=False, proxy=False):
        root = runtime / "empty-artifacts" if empty else artifacts
        root.mkdir(exist_ok=True)
        process = lab.spawn(
            role,
            [
                "worker",
                "--id",
                name,
                "--target",
                f"127.0.0.1:{lab.proxy.port if proxy else lab.grpc_port}",
                "--artifacts",
                str(root),
                "--capacity",
                "1" if empty else "8",
                "--batch-size",
                "1" if empty else "8",
                "--batch-wait-ms",
                "5",
                "--metrics-port",
                str(worker_ports[role]),
            ],
        )
        exporters[role] = process
        wait_until(
            lambda: any(
                w["id"] == name and w["state"] == "ready"
                for w in lab.client.get("/v1/workers").json()
            ),
            30,
        )
        return process

    report = {
        "provenance": source,
        "physical_gpus": 0,
        "passed": False,
        "scope": "actual local CPU HTTP/gRPC workers and native Prometheus; no GPU execution",
    }
    try:
        config = {
            "global": {"scrape_interval": "250ms", "evaluation_interval": "1s"},
            "scrape_configs": [
                {
                    "job_name": "infergrid-control",
                    "authorization": {"type": "Bearer", "credentials": lab.token},
                    "static_configs": [{"targets": [f"127.0.0.1:{lab.port}"]}],
                }
            ]
            + [
                {
                    "job_name": f"infergrid-worker-{role}",
                    "static_configs": [{"targets": [f"127.0.0.1:{port}"]}],
                }
                for role, port in worker_ports.items()
            ],
        }
        config_path = runtime / "prometheus.json"
        config_path.write_text(json.dumps(config))
        config_path.chmod(0o600)
        log = (runtime / "prometheus.log").open("w")
        lab.logs.append(log)
        process = subprocess.Popen(
            [
                str(args.prometheus_bin),
                f"--config.file={config_path}",
                f"--storage.tsdb.path={runtime / 'tsdb'}",
                f"--web.listen-address=127.0.0.1:{prom_port}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        lab.processes.append(process)
        wait_until(lambda: prom.get("/-/ready").is_success, 30)
        queued = [lab.submit() for _ in range(101)]
        wait_until(
            lambda: (
                query('infergrid_jobs{state="queued"}')
                and float(query('infergrid_jobs{state="queued"}')[0]["value"][1]) == 101
            ),
            10,
        )
        capture("control-queue-pressure")
        for job_id in queued:
            lab.client.post(f"/v1/jobs/{job_id}/cancel").raise_for_status()
        worker("bad-load", "bad", empty=True)
        for _ in range(8):
            assert lab.terminal(lab.submit())["state"] == "failed"
        capture("worker-load-failures", worker_ports["bad"])
        lab.client.post("/v1/workers/bad-load/drain").raise_for_status()
        primary = worker("metrics-worker", "primary", proxy=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            ids = list(pool.map(lambda _: lab.submit(), range(16)))
        assert all(lab.terminal(job_id)["state"] == "succeeded" for job_id in ids)
        capture("worker-batching-resources", worker_ports["primary"])
        incompatible = lab.submit(memory_mb=999999, timeout_s=0.3)
        assert lab.terminal(incompatible)["state"] == "expired"
        lab.proxy.block_finish = True
        held = lab.submit(memory_mb=64)
        wait_until(
            lambda: any(
                c["method"] == "Finish" and c["outcome"] == "injected_unavailable"
                for c in lab.proxy.calls
            ),
            10,
        )
        capture("control-active-reservation")
        injected = time.time()
        lab.kill(primary)
        wait_until(lambda: lab.job(held)["state"] == "retrying", 10)
        wait_until(
            lambda: any(
                w["id"] == "metrics-worker" and w["state"] == "unavailable"
                for w in lab.client.get("/v1/workers").json()
            ),
            10,
        )
        capture("control-worker-loss")
        worker_up = wait_until(
            lambda: (
                query('up{job="infergrid-worker-primary"}')
                and float(query('up{job="infergrid-worker-primary"}')[0]["value"][1]) == 0
            ),
            10,
        )
        # A real worker outage is held for six seconds; inference itself is never replaced by sleep.
        wait_until(lambda: time.time() - injected >= 6, 8)
        lab.proxy.block_finish = False
        worker("metrics-worker", "replacement")
        assert lab.terminal(held)["state"] == "succeeded"
        capture("control-recovery")
        capture("worker-recovered", worker_ports["replacement"])
        lab.client.post("/v1/workers/metrics-worker/drain").raise_for_status()
        helpers.execute("stale_publication", lab)
        for worker_id in ("metrics-worker", "new-owner"):
            lab.client.post(f"/v1/workers/{worker_id}/drain").raise_for_status()
        connection = grpc.insecure_channel(f"127.0.0.1:{lab.grpc_port}")
        stub, metadata = (
            rpc.ControlPlaneStub(connection),
            (("authorization", f"Bearer {lab.token}"),),
        )
        real = load_runtime(ModelManifest.model_validate(manifest), artifacts)
        try:
            for index in range(11):
                registered = stub.Register(
                    pb.RegisterRequest(
                        worker_id="lease-probe",
                        runtimes=["reference"],
                        capacity=1,
                        memory_mb=512,
                        accelerator="cpu",
                        precisions=["fp32"],
                    ),
                    metadata=metadata,
                )
                identity = pb.WorkerSession(worker_id="lease-probe", session=registered.session)
                job_id = lab.submit()
                lease = stub.Acquire(identity, metadata=metadata)
                owner = pb.LeaseOwner(
                    worker=identity, job_id=lease.job_id, generation=lease.generation
                )
                stub.Start(owner, metadata=metadata)
                real.infer_batch([json.loads(lease.payload_json)])
                lab.mark(
                    "actual_cpu_inference_publication_withheld", job_id=job_id, iteration=index
                )
                wait_until(lambda job_id=job_id: lab.job(job_id)["state"] == "retrying", 10)
                lab.client.post(f"/v1/jobs/{job_id}/cancel").raise_for_status()
        finally:
            real.close()
            connection.close()
        capture("control-all-outcomes")
        worker_final = capture("worker-final", worker_ports["replacement"])
        wait_until(lambda: query("infergrid_scheduling_seconds_count"), 10)
        prom_observed = {
            name: query(name)
            for name in (
                "infergrid_scheduling_seconds_count",
                "infergrid_batch_queue_seconds_count",
                "infergrid_job_completions_total",
                "infergrid_worker_process_rss_bytes",
                "infergrid_reschedule_seconds_count",
                "infergrid_worker_transitions_total",
            )
        }
        report["dashboard_queries"] = dashboard_queries(
            prom, ROOT / "deploy/monitoring/grafana/dashboards"
        )
        lab.kill(lab.control)
        wait_until(
            lambda: (
                query('up{job="infergrid-control"}')
                and float(query('up{job="infergrid-control"}')[0]["value"][1]) == 0
            ),
            10,
        )
        report["actual_control_scrape_failure"] = query('up{job="infergrid-control"}')
        lab.control = lab.spawn("control-restarted", lab.control_args)
        wait_until(lambda: lab.client.get("/readyz").is_success, 30)
        report.update(
            actual_worker_scrape_failure=bool(worker_up), prometheus_queries=prom_observed
        )
        positive = [
            "infergrid_scheduling_seconds_count",
            "infergrid_scheduling_decisions_total",
            "infergrid_http_request_seconds_count",
            "infergrid_model_load_seconds_count",
            "infergrid_model_load_failures_total",
            "infergrid_loaded_models",
            "infergrid_active_jobs",
            "infergrid_reserved_memory_bytes",
            "infergrid_batch_queue_seconds_count",
            "infergrid_batch_execution_seconds_count",
            "infergrid_worker_process_rss_bytes",
            "infergrid_ram_available_bytes",
            "infergrid_runtime_disk_free_bytes",
            "infergrid_reschedule_seconds_count",
            "infergrid_worker_transitions_total",
            "infergrid_stale_results_total",
            "infergrid_lease_expirations_total",
        ]
        report["observed_positive_series"] = {
            name: max(value(text, name) for text in snapshots.values()) for name in positive
        }
        assert all(report["observed_positive_series"].values()), report["observed_positive_series"]
        assert value(worker_final, "infergrid_cpu_utilization_ratio") >= 0
        if args.gpu_worker_metrics:
            report["recorded_gpu_worker"] = recorded_gpu_metrics(
                args.gpu_worker_metrics, args.gpu_metadata
            )
        report["alert_fixture_provenance"] = alert_fixture(
            output, snapshots, ROOT / "deploy/monitoring/alerts.yaml", args.gpu_source
        )
        checked = subprocess.run(
            [str(args.promtool_bin), "check", "rules", str(output / "alerts.yaml")],
            check=True,
            capture_output=True,
            text=True,
        )
        tested = subprocess.run(
            [str(args.promtool_bin), "test", "rules", str(output / "alert-tests.json")],
            cwd=output,
            capture_output=True,
            text=True,
        )
        (output / "promtool.txt").write_text(checked.stdout + tested.stdout + tested.stderr)
        report["promtool_exit_code"] = tested.returncode
        assert tested.returncode == 0, tested.stdout + tested.stderr
        report["passed"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        lab.stop_observer.set()
        lab.observer.join(2)
        jobs = []
        try:
            for job_id in sorted(set(lab.ids)):
                jobs.append(
                    helpers.job_summary(
                        lab.job(job_id), lab.client.get(f"/v1/jobs/{job_id}/events").json()
                    )
                )
            report.update(
                jobs=jobs,
                timeline=lab.timeline,
                metrics=helpers.measurements(lab.ids, jobs, lab.probes),
                source_after=provenance(),
            )
        except Exception as exc:
            report["collection_error"] = str(exc)
        finally:
            report["cleanup"] = lab.close()
        prom.close()
        (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"passed": report["passed"], "output": str(output)}))


if __name__ == "__main__":
    main()
