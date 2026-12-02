"""Small operational CLI for the same public service interfaces."""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

import httpx

from infergrid.database import open_store
from infergrid.security import service_token, validate_bind


def client(base_url):
    token = service_token()
    return httpx.Client(
        base_url=base_url,
        timeout=120,
        trust_env=False,
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )


def show(response):
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


def main():
    parser = argparse.ArgumentParser(description="InferGrid distributed inference operations")
    parser.add_argument("--url", default=os.getenv("INFERGRID_URL", "http://127.0.0.1:8080"))
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--db", default=os.getenv("INFERGRID_DATABASE_URL", ".local/infergrid.db"))
    serve.add_argument("--artifacts", default="artifacts")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--grpc-port", type=int, default=50051)
    serve.add_argument("--lease-s", type=float, default=15)
    serve.add_argument("--heartbeat-s", type=float, default=10)
    serve.add_argument("--queue-limit", type=int, default=10000)
    serve.add_argument(
        "--policy", choices=["fifo", "least-loaded", "best-fit", "locality"], default="locality"
    )
    worker = commands.add_parser("worker")
    worker.add_argument("action", nargs="?", default="run", choices=["run", "list", "drain"])
    worker.add_argument("worker_id", nargs="?")
    worker.add_argument("--target", default="127.0.0.1:50051")
    worker.add_argument("--artifacts", default="artifacts")
    worker.add_argument("--id", default="worker-1")
    worker.add_argument("--capacity", type=int, default=8)
    worker.add_argument("--batch-size", type=int, default=8)
    worker.add_argument("--batch-wait-ms", type=float, default=5)
    worker.add_argument(
        "--provider",
        default="CPUExecutionProvider",
        choices=["CPUExecutionProvider", "CUDAExecutionProvider"],
    )
    worker.add_argument("--metrics-port", type=int, default=0)
    worker.add_argument("--metrics-host", default="127.0.0.1")
    health = commands.add_parser("worker-health")
    health.add_argument("--max-age", type=float, default=30)
    model = commands.add_parser("model")
    model.add_argument("action", choices=["register", "list"])
    model.add_argument("--manifest")
    submit = commands.add_parser("submit")
    submit.add_argument("--config", required=True)
    submit.add_argument("--idempotency-key")
    job = commands.add_parser("job")
    job.add_argument("action", choices=["status", "cancel", "events"])
    job.add_argument("id")
    commands.add_parser("doctor")
    artifact = commands.add_parser("demo-artifact")
    artifact.add_argument("--artifacts", default="artifacts")
    demo = commands.add_parser("demo")
    demo.add_argument("--requests", type=int, default=50)
    demo.add_argument("--output", default="benchmarks/results/local")
    bench = commands.add_parser("benchmark")
    bench.add_argument("--config", required=True)
    bench.add_argument("--output", required=True)
    report = commands.add_parser("report")
    report.add_argument("--results", required=True)
    report.add_argument("--output", default="benchmarks/report.html")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        if args.command == "serve":
            import uvicorn

            from infergrid.api import create_app

            validate_bind(args.host)
            if min(args.lease_s, args.heartbeat_s, args.queue_limit) <= 0:
                parser.error("lease, heartbeat and queue limit must be positive")
            store = open_store(
                args.db,
                lease_s=args.lease_s,
                heartbeat_s=args.heartbeat_s,
                queue_limit=args.queue_limit,
                policy=args.policy,
            )
            app = create_app(store, args.artifacts, grpc_host=args.host, grpc_port=args.grpc_port)
            uvicorn.run(
                app,
                host=args.host,
                port=args.port,
                ssl_certfile=os.getenv("INFERGRID_TLS_CERT"),
                ssl_keyfile=os.getenv("INFERGRID_TLS_KEY"),
                limit_concurrency=256,
            )
        elif args.command == "worker" and args.action == "run":
            from infergrid.worker import expose_metrics, run_worker

            if args.metrics_port:
                validate_bind(args.metrics_host)
                expose_metrics(args.metrics_host, args.metrics_port)
            asyncio.run(
                run_worker(
                    args.target,
                    args.artifacts,
                    args.id,
                    capacity=args.capacity,
                    batch_size=args.batch_size,
                    batch_wait_ms=args.batch_wait_ms,
                    provider=args.provider,
                )
            )
        elif args.command == "worker-health":
            from infergrid.worker import health_path

            if time.time() - float(health_path().read_text()) > args.max_age:
                raise ValueError("worker heartbeat is stale")
            print("healthy")
        elif args.command == "demo-artifact":
            from infergrid.compression import prepare_models

            prepare_models(args.artifacts, reference_only=True)
            print(str(Path(args.artifacts) / "reference.manifest.json"))
        elif args.command == "demo":
            from infergrid.benchmarks import local_demo

            print(json.dumps(local_demo(args.output, args.requests), indent=2))
        elif args.command == "benchmark":
            from infergrid.benchmarks import run_benchmark

            config = json.loads(Path(args.config).read_text())
            print(json.dumps(asyncio.run(run_benchmark(args.url, config, args.output)), indent=2))
        elif args.command == "report":
            from infergrid.benchmarks import make_report

            make_report(args.results, args.output)
            print(args.output)
        else:
            with client(args.url) as http:
                if args.command == "doctor":
                    show(http.get("/readyz"))
                    show(http.get("/v1/workers"))
                elif args.command == "model":
                    if args.action == "list":
                        show(http.get("/v1/models"))
                    elif not args.manifest:
                        parser.error("model register requires --manifest")
                    else:
                        show(
                            http.post(
                                "/v1/models", json=json.loads(Path(args.manifest).read_text())
                            )
                        )
                elif args.command == "submit":
                    headers = (
                        {"Idempotency-Key": args.idempotency_key} if args.idempotency_key else {}
                    )
                    show(
                        http.post(
                            "/v1/jobs",
                            json=json.loads(Path(args.config).read_text()),
                            headers=headers,
                        )
                    )
                elif args.command == "job":
                    path = f"/v1/jobs/{args.id}"
                    if args.action == "cancel":
                        show(http.post(path + "/cancel"))
                    else:
                        show(http.get(path + ("/events" if args.action == "events" else "")))
                elif args.command == "worker":
                    if args.action == "list":
                        show(http.get("/v1/workers"))
                    elif not args.worker_id:
                        parser.error("worker drain requires worker id")
                    else:
                        show(http.post(f"/v1/workers/{args.worker_id}/drain"))
    except (ValueError, OSError, httpx.HTTPError) as exc:
        print(f"infergrid: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
