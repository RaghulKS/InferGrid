# Engineering report

This report records executed evidence, including negative findings. Raw artifacts
and exact source/image provenance are retained under benchmarks/results.

## Durable execution

Concurrent claims serialize under SQLite transactions. Unit tests cover bounded
slots/memory, request idempotency, cancellation, restart persistence, stale worker
sessions/generations and retry/deadline exhaustion. Real gRPC integration executes
inference and verifies authentication. An independent review identified and fixed
event-loop blocking, timeout reuse, transient-error misclassification, auth
fail-open behavior, metric-cursor races and CUDA/NVML identity assumptions.

## Process and Kubernetes failures

The final local worker-kill experiment detected failure in 2.39 seconds and recovered
in 15.29 seconds on attempt 2. The interrupted job was loading its model. Kubernetes
active-recovery.json records a current lease before deletion, ten successful jobs
and one retry. Scaling to three workers, control-plane restart, retained results
and fresh cold inference passed. That controlled test used a 1000 ms batch window;
default 5 ms behavior passed separately and is not assigned the same recovery timing.

## Performance interpretation

Tiny numerical models spend much of their service time in HTTP, gRPC and durable
state transitions. Batching benefits cannot be inferred from kernel arithmetic
alone. Actual worker histograms and end-to-end measurements must be examined
together. Closed-loop request latency excludes client semaphore wait; open-loop
latency includes waiting from offered arrival. Short-run P99 estimates remain weak.

Scheduler comparison uses explicit virtual service assumptions on3 logical worker
descriptors. Actual scheduling-call time is measured; its virtual completion time
does not prove physical accelerator throughput or fleet scale.

## Model compression

The same Iris MLP is evaluated in FP32, dynamicINT8 and staticINT8, with separate
training/calibration/test samples. INT8 maximum probability errors exceed the
configured0.05 gate in the observed CPU run; artifacts also grow at this tiny size.
These failures are retained. Golden-output gates in generated manifests recompute
held-out inference at admission and reject failing versions. Linux CPU instruction
sets can produce different INT8 drift; CI tests the gate against measured error
instead of hardcoding a Windows-specific failure outcome.

## Actual A100 inference

ONNX Runtime GPU 1.32.0 executed FP32 and FP16 on one allocated A100-PCIE-40GB
(driver 580.126.09). The provider profile contains ten CUDA-provider node events
and one CPU-provider event; memcpy and shape operations mean this is a mixed
provider graph, not ten distinct compute kernels. CPU fallback during CUDA session
initialization is rejected. Raw profile and 1000 timing observations per static
batch configuration are retained.

| Precision | Max probability error versus CPU FP32 | Accuracy (30 samples) | Median batch-1 time | Batch-128 rows/s |
|---|---:|---:|---:|---:|
| FP32, TF32 disabled | 0.000000204 | 0.90 | 111.9 µs | 262219 |
| FP16 | 0.004503 | 0.90 | 116.4 µs | 266853 |

At concurrency 32, actual dynamic microbatching changed achieved request throughput
from 4525.7/s (cap 1) to 17345.6/s (cap 8). This tiny repeated Iris workload excludes
HTTP/control-plane cost and is not a general GPU speedup claim. Per-request mean
latency reciprocals are not aggregate concurrent throughput. Actual batch sizes,
raw latency samples and all result associations are retained. Peak sampled device
memory during this experiment was 1047003136 bytes; it is device total, not model
weight size or per-process memory.

The first default-TF32 run failed its stricter FP32 budget. Disabling TF32 fixed
that result without relaxing the threshold. An earlier allocation reported an
uncorrectable ECC error and was explicitly rejected/stopped. Both failures remain
visible in the evidence directory.

## Actual vLLM generation and distributed publication

vLLM 0.34.0/PyTorch 2.14.0 ran pinned Qwen2.5-0.5B-Instruct in FP16 with
FlashAttention, eager execution, 1024-token context, eight sequence slots and
prefix caching disabled. Transformers 5.22.2 uses the recorded pinned upstream
lazy-metadata backport. Startup took 143.58 seconds. Sync and cancellable async
generation passed. A real InferGrid CUDA worker claimed a durable job over gRPC
and published its current generation result successfully on attempt one.

| Concurrency | Successful streams | Output tokens/s | P50 request latency | P50 first-content latency |
|---|---:|---:|---:|---:|
| 1 | 24/24 | 88.67 | 0.709 s | 25.62 ms |
| 4 | 24/24 | 315.05 | 0.804 s | 40.07 ms |
| 8 | 24/24 | 625.30 | 0.810 s | 34.16 ms |

Each measured response produced 64 output tokens. The full 72-request artifact
contains authoritative token usage, text and chunk arrival times. SSE chunks can
coalesce tokens, so inter-token values are estimates. Twenty-four observations per
configuration do not support strong P99 conclusions. Authored prompts are not a
model-quality dataset. Peak sampled device memory was 15592849408 bytes, including
vLLM's cache reservation; actual model weights are not that size.

## Live monitoring and resource accounting

Prometheus scraped both real services; Grafana provisioned nine dashboards and
queried actual job samples. The benchmark overlay exported three measured values
for each of three CPU model configurations; validation compared all nine against
their original report through Grafana's datasource proxy. GPU telemetry is retained
from the separate allocation, not represented as local Kubernetes GPU pods.

Seven one-GPU allocations consumed 1180 allocated seconds (0.32778 GPU-hours),
including failed startups and cancelled diagnostics. Every tracked job finished.
Owned server groups, local experiments and Compose containers stopped; Kubernetes
deployments are scaled to zero and project storage preserved. Private node/account
identifiers remain outside Git. Full matrices and raw results are in capabilities.md
and benchmarks/results; standard static figures are under benchmarks/figures.

![CPU service measurements](../benchmarks/figures/cpu-throughput-tail.svg)
![CPU quantization measurements](../benchmarks/figures/cpu-quantization.svg)
![ONNX GPU measurements](../benchmarks/figures/gpu-onnx.svg)
![vLLM GPU measurements](../benchmarks/figures/gpu-vllm.svg)

## Scaling path

Workers can be added independently, but all claims currently share one database
writer. A production scale-out design needs PostgreSQL row locking/lease ownership,
replicated object storage, controller leadership, stronger role isolation,
workload-specific SLOs and sustained fault/load evidence. None is implied by the
current development deployment.
