"""Validate a running local InferGrid Compose stack against real inference telemetry."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx


def wait_until(check, seconds=90):
    until = time.monotonic() + seconds
    last_error = None
    while time.monotonic() < until:
        try:
            result = check()
            if result:
                return result
        except (httpx.HTTPError, KeyError, ValueError, AssertionError) as exc:
            last_error = exc
        time.sleep(0.25)
    raise TimeoutError(f"live validation condition not met: {last_error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    parser.add_argument("--prometheus", default="http://127.0.0.1:9090")
    parser.add_argument("--grafana", default="http://127.0.0.1:3000")
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/observability/validation.json")
    )
    args = parser.parse_args()
    started = datetime.now(UTC).isoformat()
    token = Path(os.getenv("INFERGRID_TOKEN_FILE", ".local/control-token")).read_text().strip()
    password = Path(".local/grafana-password").read_text().strip()
    with (
        httpx.Client(timeout=15, trust_env=False) as public,
        httpx.Client(
            base_url=args.api,
            headers={"Authorization": f"Bearer {token}"},
            timeout=20,
            trust_env=False,
        ) as api,
        httpx.Client(
            base_url=args.grafana, auth=("admin", password), timeout=15, trust_env=False
        ) as grafana,
    ):
        wait_until(lambda: public.get(args.api + "/readyz").status_code == 200)
        wait_until(lambda: public.get(args.prometheus + "/-/ready").status_code == 200)
        wait_until(lambda: grafana.get("/api/health").json().get("database") == "ok")
        manifest = json.loads(
            subprocess.run(
                [
                    "docker",
                    "compose",
                    "-f",
                    "deploy/docker/compose.yaml",
                    "exec",
                    "-T",
                    "control",
                    "cat",
                    "/artifacts/reference.manifest.json",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
        response = api.post("/v1/models", json=manifest)
        response.raise_for_status()
        workload = {
            "model": manifest["id"],
            "version": manifest["version"],
            "payload": {"inputs": [[1.0, 2.0, 3.0, 4.0]]},
        }
        ids = []
        for _ in range(20):
            response = api.post("/v1/jobs", json=workload)
            response.raise_for_status()
            ids.append(response.json()["id"])
        jobs = []
        for job_id in ids:

            def complete(job_id=job_id):
                response = api.get(f"/v1/jobs/{job_id}")
                response.raise_for_status()
                job = response.json()
                if job["state"] in {"failed", "expired", "cancelled"}:
                    raise RuntimeError(f"reference job failed: {job['state']}")
                return job if job["state"] == "succeeded" else None

            jobs.append(wait_until(complete))

        def observed_targets():
            response = public.get(args.prometheus + "/api/v1/query", params={"query": "up"})
            response.raise_for_status()
            targets = {
                r["metric"]["job"]: float(r["value"][1]) for r in response.json()["data"]["result"]
            }
            assert targets.get("infergrid-control") == 1
            assert targets.get("infergrid-worker") == 1
            return targets

        targets = wait_until(observed_targets)

        def observed_jobs():
            response = public.get(
                args.prometheus + "/api/v1/query",
                params={"query": 'infergrid_jobs{state="succeeded"}'},
            )
            response.raise_for_status()
            samples = response.json()["data"]["result"]
            assert samples and float(samples[0]["value"][1]) >= len(jobs)
            return samples

        succeeded = wait_until(observed_jobs)
        response = grafana.get("/api/search", params={"type": "dash-db"})
        response.raise_for_status()
        dashboards = [{"uid": d["uid"], "title": d["title"]} for d in response.json()]
        assert len(dashboards) == 9, "all nine provisioned dashboards must be visible"
        response = grafana.get("/api/datasources/uid/infergrid-prometheus/health")
        response.raise_for_status()
        datasource = response.json()
        assert datasource["status"] == "OK"
        response = grafana.get(
            "/api/datasources/proxy/uid/infergrid-prometheus/api/v1/query",
            params={"query": "infergrid_jobs"},
        )
        response.raise_for_status()
        assert response.json()["data"]["result"], "Grafana must read real Prometheus samples"
        benchmark_evidence = None
        if args.benchmark_report:
            report_bytes = args.benchmark_report.read_bytes()
            report = json.loads(report_bytes)
            expected = {
                tuple(str(row[name]) for name in ("model", "version", "precision")): row
                for row in report["results"]
            }
            metric_values = {}
            for metric, column in (
                ("infergrid_benchmark_latency_seconds", "p50_seconds"),
                ("infergrid_benchmark_artifact_bytes", "artifact_bytes"),
                ("infergrid_benchmark_accuracy", "accuracy"),
            ):

                def observed_benchmarks(metric=metric, column=column):
                    response = grafana.get(
                        "/api/datasources/proxy/uid/infergrid-prometheus/api/v1/query",
                        params={"query": metric},
                    )
                    response.raise_for_status()
                    observed = {
                        tuple(
                            sample["metric"][name] for name in ("model", "version", "precision")
                        ): float(sample["value"][1])
                        for sample in response.json()["data"]["result"]
                    }
                    assert set(observed) == set(expected)
                    for key, value in observed.items():
                        assert abs(value - float(expected[key][column])) <= max(
                            1e-12, abs(value) * 1e-12
                        )
                    return [
                        {"model": key[0], "version": key[1], "precision": key[2], "value": value}
                        for key, value in observed.items()
                    ]

                metric_values[metric] = wait_until(observed_benchmarks)
            benchmark_evidence = {
                "source": str(args.benchmark_report).replace("\\", "/"),
                "sha256": hashlib.sha256(report_bytes).hexdigest(),
                "source_timestamp": report["timestamp"],
                "source_commit": report["commit"],
                "source_hardware": report["hardware"],
                "observed_metrics": metric_values,
            }
        response = api.get("/metrics")
        response.raise_for_status()
        metrics = response.text
        assert "infergrid_jobs" in metrics
        health = grafana.get("/api/health").json()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    container_ids = subprocess.run(
        ["docker", "compose", "-f", "deploy/docker/compose.yaml", "ps", "-aq"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    inspected = json.loads(
        subprocess.run(
            ["docker", "inspect", *container_ids],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    images = {}
    for container in inspected:
        labels = container["Config"]["Labels"]
        assert labels["com.docker.compose.project"] == "infergrid"
        images[labels["com.docker.compose.service"]] = {
            "image": container["Config"]["Image"],
            "image_id": container["Image"],
        }
    args.output.with_suffix(".prom").write_text(metrics)
    args.output.write_text(
        json.dumps(
            {
                "started_at": started,
                "finished_at": datetime.now(UTC).isoformat(),
                "git_commit": subprocess.run(
                    ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
                ).stdout.strip(),
                "platform": platform.system(),
                "python": platform.python_version(),
                "gpu_count": 0,
                "runtime": "reference",
                "model_sha256": manifest["sha256"],
                "images": images,
                "successful_jobs": len(jobs),
                "prometheus_targets": targets,
                "prometheus_succeeded_samples": succeeded,
                "grafana_health": health,
                "dashboards": dashboards,
                "datasource_health": datasource,
                "grafana_queried_real_samples": True,
                "benchmark_evidence": benchmark_evidence,
                "limitations": [
                    "Local development validation, not a production uptime test.",
                    "Reference CPU workload; no GPU observability claim.",
                    "GPU and quantization panels have no fabricated placeholder data.",
                    "Provisioning and datasource queries were checked; not every panel has data.",
                ],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Live observability validation passed: {len(jobs)} jobs, 2 targets, 9 dashboards")


if __name__ == "__main__":
    main()
