# Execution and operational flows

These diagrams describe the implementation, including optional deployments.
Configuration diagrams are not execution evidence. See the
[capability ledger](capabilities.md), [GPU Kubernetes boundary](gpu-kubernetes.md),
[fault measurements](fault-experiments.md) and [engineering report](engineering-report.md).

Public inline contract: `tensor_rows=256`, `inline_json_bytes=512000`,
`generation_max_tokens=2048`. The tensor runtime's larger internal batch limit
does not increase public admission limits. Public durable jobs return completed
results; native vLLM streaming measurements use the runtime adapter directly.

## Control and execution planes

<!-- flow-topics: control-execution, grpc, registration, gpu-placement -->

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI admission
    participant S as Transactional store
    participant W as Independent worker
    participant R as Supervised runtime
    W->>A: gRPC Register capability and visible allocation
    A->>S: Issue session and track health
    A-->>W: Session and heartbeat interval
    C->>A: Authenticated model version and payload
    A->>S: Validate, deduplicate and enqueue
    W->>A: Heartbeat and Acquire with session
    A->>S: Match runtime, precision, health and reserved memory
    S-->>W: Fenced generation, deadline and immutable manifest
    W->>A: Start lease
    W->>R: Validate bytes and execute
    R-->>W: Real output
    W->>A: Finish with session and generation
    A->>S: Commit one valid terminal result
    C->>A: Read durable status and result
```

The gRPC endpoint shares the control service's store; it is not an HTTP route.
GPU registration accepts exactly one allocation-visible CUDA device per worker;
placement does not enumerate unrelated host GPUs. Owners:
[contracts](../src/infergrid/contracts.py), [transport](../src/infergrid/transport.py),
[store](../src/infergrid/store.py), [worker](../src/infergrid/worker.py).

## Kubernetes and SLURM topology

<!-- flow-topics: kubernetes-slurm -->

```mermaid
flowchart LR
    subgraph Kubernetes
        API[Control pod and service] --> DB[(SQLite PVC or optional PostgreSQL HA)]
        CPU[CPU worker pods] --> API
        GPU[GPU worker pod requesting one device] --> API
        PVC[Immutable artifact PVC] --> CPU
        PVC --> GPU
    end
    subgraph SLURM
        Allocation[Exact owned allocation] --> W1[Worker with allocated GPU A]
        Allocation --> W2[Worker with allocated GPU B]
        W1 --> Control[InferGrid control in approved allocation]
        W2 --> Control
        Files[Immutable local artifacts] --> W1
        Files --> W2
    end
```

These are distinct deployment paths. A SLURM GPU process does not establish a
Kubernetes GPU pod. GPU Kubernetes requires an approved cluster/device plugin;
the current GPU overlay co-locates control/artifacts with its worker. See
[Kubernetes](kubernetes.md), [hybrid deployment](hybrid-deployment.md) and
[HA design](decisions/002-postgresql-ha.md).

## Lease fencing and failure recovery

<!-- flow-topics: lease-fencing, failure-recovery -->

```mermaid
stateDiagram-v2
    [*] --> queued: durable admission
    queued --> scheduled: transactional reservation and generation
    scheduled --> running: owner Start
    running --> succeeded: current owner Finish
    running --> retrying: retryable failure or lost lease
    scheduled --> retrying: lost lease
    retrying --> scheduled: bounded attempt and new generation
    queued --> expired: deadline
    running --> expired: deadline
    running --> failed: permanent error or attempt limit
    running --> cancelled: cancellation
    succeeded --> [*]
    failed --> [*]
    expired --> [*]
    cancelled --> [*]
```

Late results retain their old session/generation and are rejected. Heartbeats
renew active leases and return revocations. Controller restart preserves durable
work; actual HA additionally requires shared transactional PostgreSQL ownership.
Owners: [store](../src/infergrid/store.py), [runtime supervisor](../src/infergrid/runtime_process.py).

## Artifact and deployment lifecycle

<!-- flow-topics: artifact-validation, deployment-lifecycle -->

```mermaid
flowchart LR
    Manifest[Relative path and immutable digest] --> Safe[Safe path, size and hash]
    Safe --> Format[Format and structural validation]
    Format --> Smoke[Smoke and configured numerical gate]
    Smoke --> Approved[Approved deployable version]
    Safe --> Rejected[Durable rejection event]
    Format --> Rejected
    Smoke --> Rejected
    Approved --> Deprecated[Deprecated blocks new admission and queued placement]
    Deprecated --> Revalidate[Revalidate existing immutable bytes]
    Revalidate --> Approved
    Approved --> Worker[Worker independently verifies artifact]
```

Changing bytes requires a new version/digest. Rejected artifacts are not
deployable. The existing version's deployment state and validation history are
durable. Owners: [artifact validation](../src/infergrid/artifacts.py),
[registry store](../src/infergrid/store.py), [model registry](model-registry.md).

## Tensor and native generation batching

<!-- flow-topics: tensor-batching, vllm-continuous-batching -->

```mermaid
flowchart LR
    Tensor[Compatible immutable tensor jobs] --> Queue[Bounded per-model batch queue]
    Queue --> Window[Maximum size or short formation window]
    Window --> Process[Supervised ONNX or reference runtime]
    Process --> Split[Split outputs by request and enforce deadlines]
    Text[Concurrent independent text requests] --> Adapter[Validated vLLM adapter]
    Adapter --> Native[vLLM native continuous batching]
    Native --> Tokens[Completed text and authoritative usage]
    Split --> Finish[Fenced durable publication]
    Tokens --> Finish
```

Tensor batching never mixes model/provider identities. vLLM owns token-level
batching; InferGrid does not wrap its text requests in the tensor batcher.
Owners: [batcher](../src/infergrid/batching.py), [runtimes](../src/infergrid/runtimes.py),
[batching guide](dynamic-batching.md).

## ONNX quantization and measured comparison

<!-- flow-topics: onnx-quantization, benchmark-methodology -->

```mermaid
flowchart LR
    Data[Pinned public data and deterministic split] --> Train[CPU reference and FP32 ONNX]
    Train --> Dynamic[Dynamic INT8 conversion]
    Train --> Static[Static INT8 with training-only calibration]
    Train --> Baseline[FP32 held-out predictions]
    Dynamic --> Gate[Held-out error and accuracy gate]
    Static --> Gate
    Baseline --> Gate
    Gate --> Raw[Warmup and measured real service or runtime samples]
    Raw --> Report[Raw records, tails, errors, memory and provenance]
```

Negative quantization results remain visible. Runtime-only and full-service
timings, simulated descriptors and physical devices are labeled separately.
See [compression](model-compression.md), [methodology](benchmark-methodology.md)
and [compression source](../src/infergrid/compression.py).

## Observability

<!-- flow-topics: observability -->

```mermaid
flowchart LR
    API[HTTP admission and timing] --> Metrics[Control metrics exporter]
    Events[Durable transitions and reservations] --> Metrics
    Worker[Real worker resource, loading and batching measurements] --> WM[Private worker exporter]
    Metrics --> Prom[Prometheus scrape and recording history]
    WM --> Prom
    Prom --> Rules[Diagnostic alert rules]
    Prom --> Grafana[Provisioned dashboards]
    Evidence[Retained real raw metrics] --> Tests[Explicitly synthetic promtool rule fixtures]
    Rules --> Tests
```

Sampled CPU/GPU resources describe visible allocations, not per-kernel attribution.
GPU series require actual allocated hardware evidence; a default zero gauge is
not proof of a device. [Observability guide](observability.md),
[metric definitions](../src/infergrid/metrics.py).
