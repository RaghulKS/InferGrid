# InferGrid

Durable distributed inference with resource-aware scheduling, validated artifacts,
dynamic tensor batching and fenced worker recovery.

Python · FastAPI · gRPC · SQLite/PostgreSQL · ONNX Runtime · vLLM · Kubernetes · SLURM · Prometheus/Grafana

```mermaid
flowchart LR
    C[Client] --> A[Authenticated API]
    A --> D[(Durable queue and registry)]
    D --> S[Resource-aware scheduler]
    S <-->|gRPC sessions and fenced leases| W[Independent workers]
    W --> V[Integrity and compatibility checks]
    V --> R[ONNX / reference microbatcher]
    V --> L[vLLM continuous batching]
    R --> D
    L --> D
    D --> M[Prometheus and Grafana]
```

## Run a real CPU demonstration

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync --locked --extra evaluation --extra gpu
uv run infergrid demo --requests 100 --output benchmarks/results/demo
```

The demo launches its own control plane and two numerical inference worker
processes, kills one designated worker during a running job, verifies recovery,
compares batching/concurrency, and stops its owned processes. Open
`benchmarks/results/demo/report.html`; raw JSONL, events and real metrics sit beside it.
This is CPU inference, not a GPU simulation presented as hardware validation.

## Run ONNX inference

```sh
uv run python scripts/prepare_models.py --output artifacts --repetitions 1000
uv run infergrid serve --artifacts artifacts
# In a second terminal:
uv run infergrid worker --id cpu-1 --artifacts artifacts
# In a third terminal:
uv run infergrid model register --manifest artifacts/iris-fp32.manifest.json
uv run infergrid submit --config examples/iris-job.json --idempotency-key example-1
uv run infergrid worker list
uv run infergrid job status JOB_ID
```

The reproducible Iris MLP uses 90 training, 30 calibration and 30 held-out examples.
FP32 and INT8 artifacts, quality gates and raw timing results are generated locally.
The observed Windows INT8 variants fail the strict probability-fidelity gate;
their manifests are rejected at model admission. CPU-specific numerical results
can differ. This tiny model is an
engineering fixture, not a production accuracy or compression claim.

## What is implemented

- Atomic claims and conservative memory/slot reservations in one transactional store.
- Immutable model versions, canonical request idempotency, absolute deadlines,
  bounded retries, session fencing and stale/duplicate result rejection.
- Real gRPC registration, heartbeats, task revocations, draining and result transport.
- FIFO, normalized load, memory best fit and locality-aware placement with explanations.
- Allocation-aware CUDA UUID discovery and NVML telemetry without physical-index guesses.
- Safe numerical reference inference, actual ONNX CPU/CUDA execution, vLLM HTTP/SSE
  adapter, tensor microbatching and real ONNX dynamic/static INT8 workflows.
- Non-root containers, single-replica persistent Kubernetes control plane, CPU/GPU
  profiles, isolated SLURM job adapter, Prometheus alerts and nine provisioned dashboards.
- Measured load, process/pod failures, persistence/recovery tests and CI security checks.

## Deployment and validation

See [Kubernetes](docs/kubernetes.md), [Amarel](docs/amarel-setup.md),
[network topology](docs/hybrid-deployment.md) and [monitoring](docs/observability.md).
Cross-host service binds require a 32-character bearer token plus TLS, or explicit
private-network/SSH-tunnel mode. Default local binds use loopback.

```sh
uv sync --locked --extra evaluation --extra gpu --extra postgres
INFERGRID_TEST_POSTGRES_DOCKER=1 uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy src/infergrid --ignore-missing-imports --follow-imports skip --check-untyped-defs --exclude proto
uv run python scripts/generate_proto.py
uv run python scripts/scheduler_experiment.py
```

Generated protocol bindings are checked into source. `uv.lock` pins the tested
CPU environment; GPU experiment reports preserve their separately installed
runtime versions. GPU validation requires an authorized allocation and is never
counted as passing when skipped in CPU CI.

## Evidence and limits

Validated on an allocated NVIDIA A100 40GB: ONNX FP32/FP16, tensor microbatching,
and vLLM Qwen2.5-0.5B FP16/GPTQ generation through a real gRPC worker. New evidence
includes 17 CPU service fault cases, real GPU allocator failure/retry/recovery,
CPU scaling/policies/overload, a one-CPU/512-MiB container profile, and two-controller
failover with synchronously replicated PostgreSQL. These are short development
experiments. Two independent physical A100 workers also passed numerical and
concurrent-execution checks; two workers were slower on this tiny workload.
The [v1.0.0 core release](https://github.com/RaghulKS/InferGrid/releases/tag/v1.0.0)
retains its original CPU Kubernetes/Amarel qualification. GPU Kubernetes has
now also passed on an RTX 2060 under WSL2/K3s: authenticated CUDA inference,
replacement-pod inference, and controlled active-lease recovery from attempt 1
to attempt 2 with a newer generation. [GPU pod evidence and reproduction](docs/gpu-kubernetes.md)
include raw kernel profiles and exact fault-test limits.

[CI qualification](https://github.com/RaghulKS/InferGrid/actions/runs/47744621096)
passed all 164 tests, actual CPU Kubernetes, dependency and history-secret checks.

![Actual vLLM GPU measurements](benchmarks/figures/gpu-vllm.svg)

[Progress](docs/progress.md) records executed checks. [Engineering report](docs/engineering-report.md)
and [capability matrix](docs/capabilities.md) distinguish CPU, Kubernetes, actual
GPU, simulation and pending work. Raw evidence is under `benchmarks/results/`.

SQLite has one owning service on local persistent disk. Optional
[PostgreSQL HA](docs/decisions/002-postgresql-ha.md) supports multiple controllers;
database promotion is operator-fenced, while the proxy handles controller failure.
Execution is at least once;
result publication is fenced. GPU reservations are estimates, not allocator quotas.
Streaming cancellation closes the request but does not promise transparent recovery
or instant server-side termination. No embedded edge-device or large-fleet deployment
claim is made. See [limitations](docs/limitations.md).

## Engineering notes

[Architecture](docs/architecture.md) · [delivery guarantees](docs/distributed-systems.md) ·
[job lifecycle](docs/job-lifecycle.md) · [scheduler](docs/scheduler.md) ·
[protocol](docs/grpc-protocol.md) · [workers](docs/worker-management.md) ·
[inventory](docs/accelerator-inventory.md) · [registry](docs/model-registry.md) ·
[artifact checks](docs/artifact-validation.md) · [runtimes](docs/inference-runtimes.md) ·
[batching](docs/dynamic-batching.md) · [compression](docs/model-compression.md) ·
[recovery](docs/fault-recovery.md) · [measurement](docs/benchmark-methodology.md) ·
[security](docs/security.md)

[Exact reproduction](docs/reproduction.md) · [Independent evidence review](docs/review-evidence.md)

MIT for project source. Model/dataset licenses and provenance are recorded separately
in manifests and experiment reports; they are not relicensed by this repository.
