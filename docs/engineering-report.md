# Engineering report

InferGrid executes actual inference through durable admission, typed gRPC workers,
validated immutable artifacts and fenced result publication. This report separates
executed hardware/software evidence from explicit simulation. **Physical two-GPU
execution and GPU worker OOM recovery have passed.** Actual GPU Kubernetes
execution, pod replacement and controlled active-lease recovery have now also
passed on an RTX 2060 under WSL2/K3s. The retained evidence and boundaries are
in [GPU Kubernetes validation](gpu-kubernetes.md). The original CPU Kubernetes/SLURM
fallback remains valid as historical qualification. [Core release CI](https://github.com/RaghulKS/InferGrid/actions/runs/47744621096)
passed all 164 tests, CPU Kubernetes, dependency/history scans and documentation
checks. The report preserves experimental limits rather than asserting production SLOs.

## Evidence and reproducibility

| Experiment | Evidence | Scope |
| --- | --- | --- |
| Historical CPU service baseline | `benchmarks/results/read-concurrency/` | Two real workers, six points, 600 successful requests; original source provenance retained. |
| New CPU service matrix | `benchmarks/results/cpu-service/run-1/` | 21 scenarios, 624 measured offers, frozen control/worker source archive and per-job decisions. |
| CPU-constrained deployment | `benchmarks/results/cpu-service/edge/` | Actual Docker one-CPU quota, 512 MiB cgroup memory, 32/32 measured jobs. |
| ONNX CUDA execution | `benchmarks/results/gpu/onnx.json`, `cuda-profile.json` | Actual one-A100 FP32/FP16 correctness, profiling, timings and batching. |
| Original language generation | `benchmarks/results/gpu/vllm.json` | Pinned Qwen FP16, 72 streams, actual gRPC CUDA-worker publication. |
| FP16 versus GPTQ | `benchmarks/results/gpu/quantized/` | Separate sequential A100 runs, fixed public quality corpus, downloaded quantized weights, real distributed generation. |
| Two physical GPU workers | `benchmarks/results/gpu/multi-gpu/result.json`, `source-manifest.json` | Two distinct A100-PCIE-40GB devices, CUDA proofs, one-versus-two actual worker service comparison. |
| Controlled CPU faults | `benchmarks/results/faults/` | 17 passing scenario records; latest per-scenario source hashes/timestamps, not one uninterrupted run of one source version. |
| Current local Kubernetes | `benchmarks/results/kubernetes/current-active-recovery.json` | Actual CPU pods, observed active lease before deletion, required retry, scaling and restart; pinned container image identities. |
| Local controller/database failover | `benchmarks/results/ha/summary.json` | Two controllers, synchronous PostgreSQL pair, automatic controller routing and explicitly orchestrated fenced DB promotion. |
| Logical fleet | `benchmarks/results/logical-fleet/suite.json` | Real scheduler-call costs; simulated descriptors, service, queue and utilization. Zero physical GPUs. |

Dirty-tree experiments retain source hashes/snapshots instead of being relabeled
as a later final commit. GPU ONNX and original vLLM artifacts map to rewritten
commits (`cd30abb…` and `97a67a5…`). The new quantized execution maps to
`15c43c3…-dirty` plus its executed-source archive hash. CPU service snapshots and
fault-case source identities remain inspectable. Model revisions, data hashes,
runtime versions, configuration and raw observations accompany the results.
The successful physical two-GPU run pins exact committed source `07778d866380895be1ddfe5fab5390d849013545`
and archive SHA-256 `69634d757bdc610034c515e99f54608368da49151f8e0c21e2460f7709bd72db`.

Reproduce the CPU suite with [cpu-experiments.md](cpu-experiments.md), GPU runs with
[reproduction.md](reproduction.md), and local HA with
[the isolated HA deployment](../deploy/ha/README.md). Maintainable architecture and
flow diagrams are in [flows.md](flows.md). Every plotted topic is linked in the
[figure index](../benchmarks/figures/index.html); its JSON records input hashes.

## Delivery guarantees and controller failure

Admission pins model/version and validates bounded inputs. Idempotency keys bind
to the canonical request fingerprint. Claims, reservations, transitions and
publication are transactional. Worker sessions and increasing lease generations
reject stale ownership; cancellation and deadlines fence late results. A job can
execute more than once after an uncertain failure. Only the current valid owner
can publish its accepted durable result. This is **at-least-once execution with
fenced publication**, not exactly-once kernel execution.

SQLite WAL remains the single-controller development backend. It survives process
or pod restart with its volume, not loss of the volume. The optional PostgreSQL
backend supports multiple controllers sharing authoritative state, but scheduling
writes still serialize through a transaction-scoped advisory lock. Replacing
SQLite does not by itself remove the queue's write bottleneck.

The executed local HA workflow admitted five jobs and completed all five across a
controller kill and PostgreSQL promotion. It recorded zero lost durable jobs,
zero duplicate accepted results, five rejected duplicate publications, exactly
one writable primary and a restored synchronous replica. Current measured
durations are preserved in the sanitized summary and
[HA timing figure](../benchmarks/figures/ha-failover.svg).
The final local run measured **2.968 s controller failover** and **18.617 s
database promotion plus synchronous-replica rebuild**, over a 63.952 s exercise.

Controller routing fails over automatically through the proxy. Database promotion
is an operator procedure: stop and verify the old writer is fenced, promote the
synchronous standby, rebuild a fresh synchronous replica, then route writes.
Commits can block while no synchronous replica is available. This exercise proves
its stated local fault sequence; it does not validate consensus-based automatic
database failover, unfenced network-partition promotion, cross-host storage
recovery, backups/PITR, redundant ingress or a production availability SLO.

Online language streaming has a separate boundary. Runtime SSE closes/aborts its
HTTP response on cancellation. The durable job API stores final output. Partial
stream replay is not transparent recovery, and no such guarantee is claimed.

## Actual CPU service, placement and saturation

The new service matrix uses two trained ONNX Iris classifiers, a public-data digest,
an independent 30-example holdout, one ORT thread and one active slot per worker.
Results are checked against held-out probabilities. Both configurations classified
30/30 in this small split. An intentionally incorrect golden-output gate was
actually rejected before deployment.

All **556 admitted measured jobs succeeded and were numerically verified**.
The remaining **68 of 624 offers were expected overload admission rejections**;
there were no execution failures or timeouts. The separate 1-RPS baseline passed
16/16, the constrained Docker deployment 32/32 and the final Windows pipeline
smoke 32/32. The latter has no Docker CPU/memory restriction.

| Actual CPU workers | Successful RPS, repetitions 0 / 1 | P95 seconds, repetitions 0 / 1 |
| --- | --- | --- |
| 1 | 3.562 / 6.988 | 5.632 / 2.611 |
| 2 | 4.956 / 6.774 | 4.645 / 3.113 |
| 3 | 2.899 / 6.421 | 9.013 / 2.742 |

Workers scaled functionally, but this shared-host experiment showed **no stable
monotonic throughput improvement**. Concurrent authorized development, Docker
builds and earlier validation affected the host. Tiny models emphasize process,
HTTP/gRPC, filesystem and durable-state overhead. Two repetitions and 48 requests
per point do not establish a causal scaling speedup.

## Physical two-GPU scaling

Two distinct **A100-PCIE-40GB** devices in one owned SLURM allocation each produced
CUDA kernel evidence. Each independent worker saw only its assigned device.
The real HTTP/gRPC service used the same tiny FP32 ONNX model, 256 rows per
request, client concurrency 32, batch cap eight, worker capacity 16 and the
least-loaded policy. All 256 measured requests completed with CPU-output error
within the predeclared `1e-4` gate.

| GPU workers | Measured requests | Successful RPS | P50 / P95 / P99 seconds | Worker placements |
| --- | --- | --- | --- | --- |
| 1 | 128 | 57.607 | 1.233 / 2.111 / 2.152 | gpu-0: 128 |
| 2 | 128 | 18.903 | 3.992 / 6.367 / 6.643 | gpu-0: 93, gpu-1: 35 |

**Two workers were slower in this observed run.** Both participated and their
durable job-execution intervals overlapped. Those intervals include worker/batch
processing; they are not per-kernel GPU simultaneity measurements. Sanitized
per-worker telemetry, all job IDs/results/times and independent device probes
remain in the report. Client latency includes client waiting. A single short
comparison, tiny kernels, asymmetric placement and shared scheduler/transport
costs do not identify a universal scaling law or prove which cost caused the
regression. See the [actual GPU scaling figure](../benchmarks/figures/gpu-worker-scaling.svg).

The earlier **L40S** locality-policy attempt is retained separately. Its two
devices passed CUDA probes, but all service jobs went to the warm gpu-0; the
required two-worker participation gate correctly failed. The successful retry
changed policy and used a different allocation with A100 devices. These separate
attempts do not support a causal cross-architecture performance comparison.

## CPU scheduling, locality and overload

The mixed-model runs also found no consistent real-policy winner. FIFO achieved
0.535–0.626 RPS, least-loaded 0.314–0.614, best-fit 0.465–0.698 and locality
0.301–0.505 across their two short repetitions. Separate locality comparison runs
were similarly mixed. Cache preference considers currently eligible workers; a
busy cached worker can cause an available uncached worker to receive a job and
pay actual model-switch/process construction cost. Direct runtime cold/first/warm
timings and observed placement transitions are retained; they are not an exact
decomposition of the complete service latency.

At configured 5 RPS, all 48 offers succeeded. At configured 50 and 300 RPS the
generator actually offered **42.53 and 62.55 RPS**; 13/48 and 15/48 were accepted,
yielding 6.92 and 7.39 successful RPS. The generator did not sustain 300 RPS.
The queue admitted at most two nonterminal jobs, bounded rejection remained
observable, and each overload scenario subsequently completed a verified healthy
request. Figures use actual offered rates. Client semaphore wait is recorded;
open-loop latency starts at offered arrival, while closed-loop latency starts
when the HTTP call can begin. The old closed-loop `offered_request_rate` field
describes task-creation burst rate and is not used as service offered load.

The constrained deployment recorded `memory.max=536870912` and
`cpu.max="100000 100000"`, with memory pressure at that limit. It completed at
0.608 RPS, median latency 6.279 s and P95 8.718 s. This is a real CPU-constrained
deployment, not embedded hardware. Process RSS may double-count shared pages;
cgroup memory is the allocation-level observation.

## Logical fleet: what scales in the simulation

All four policies executed with **3, 10 and 100 logical descriptors**, 24 jobs per
run: 12 runs, 288 simulated completions. The actual SQLite scheduler is invoked
and timed, including Python, SQL and storage costs. Descriptors cycle through
16/24/48 MiB and two abstract slots; model reservations are 4/12 MiB.
**Warm service is fictionally 2 seconds and cold service 6 seconds.** Last-model
locality updates instantly, and two abstract slots omit the physical worker's
model-switch serialization. These assumptions can favor locality compared with
the real CPU workload.

| Logical descriptors | Measured median scheduler-call range, four policies | Simulated completion makespan range |
| --- | --- | --- |
| 3 | 9.39–10.84 ms | 10–22 simulated seconds |
| 10 | 10.17–12.06 ms | 6–8 simulated seconds |
| 100 | 24.33–27.56 ms | 6 simulated seconds |

Locality minimized virtual makespan in the small toy fleets, not real physical
inference time. The 100-descriptor fleet was deliberately underfilled by 24 jobs:
its simulated slot utilization was roughly 9–12%, and placement-count Jain
fairness 0.12–0.24 includes idle descriptors. Reported queue wait, memory use,
placement and fragmentation are simulated. No sampled free-memory stranding was
observed under these aligned toy allocations; this does not demonstrate freedom
from fragmentation under arbitrary models. Raw call times, resource snapshots
and all placements are retained. One run per policy/scale supports no statistical
large-fleet performance claim.

The old three-descriptor result in `benchmarks/results/scheduling.json` is kept.
The first expanded reference-descriptor trial is preserved separately as
`reference-before-admission-fix.json`. The current expanded run uses explicitly
simulated ONNX/CUDA descriptors consistent with admission compatibility rules;
no artifact, GPU or inference runtime is loaded in either simulation.

## Batching and tail latency

Actual single-A100 ONNX microbatching at concurrency 32 produced:

| Tensor batch cap | Successful requests/s | P95 request ms | P99 request ms |
| --- | --- | --- | --- |
| 1 | 4525.7 | 7.105 | 7.691 |
| 8 | 17345.6 | 1.781 | 3.514 |

The compatible tiny tensor workload benefited from aggregating real inputs and
demultiplexing verified outputs. Those figures exclude distributed HTTP/control
cost. Per-request latency reciprocals are not aggregate concurrent throughput.

Batching can hurt a lightly loaded service by waiting for peers. In the retained
CPU service baseline at concurrency one, cap eight with a 5 ms window had P99
0.717 s versus 0.440 s at cap one, and 4.12 versus 4.74 RPS. Shared-host noise and
100 requests per point limit causal interpretation, but this run does not support
a universal batching gain. At concurrency eight the corresponding P99 values
were about 1.029 and 1.047 s. Real batch distributions and worker histograms are
retained alongside request observations.

vLLM owns continuous token scheduling, KV-cache management and its kernels.
InferGrid sends concurrent independent generation requests instead of imposing a
tensor-style barrier on them. Increasing vLLM concurrency from one to eight
increased measured token throughput in both precision configurations; the runs
did not establish GPU saturation beyond eight concurrent requests.

## Actual GPU correctness, compression and quality

ONNX Runtime GPU 1.32.0 executed FP32 and FP16 on one allocated A100-PCIE-40GB,
driver 580.126.09. The profile contains ten CUDA-provider node events and one
CPU-provider event, including copies/shape work; it is not evidence of ten
distinct compute kernels. CUDA provider initialization cannot silently fall back.
Each static batch configuration retains 1000 timings.

| ONNX precision | Max error versus CPU FP32 | Accuracy, 30 examples | Median batch-one time | Batch-128 rows/s |
| --- | --- | --- | --- | --- |
| FP32, TF32 disabled | 0.000000204 | 0.90 | 111.9 µs | 262219 |
| FP16 | 0.004503 | 0.90 | 116.4 µs | 266853 |

The default-TF32 attempt failed its stricter FP32 budget. Disabling TF32 corrected
the result without relaxing the gate. An allocation with an uncorrectable ECC
error was rejected/stopped. Both negative results remain visible.

The earlier Windows CPU compression workflow used separate train/calibration/test
splits. FP32/dynamic-INT8/static-INT8 artifacts measured 2084/3168/5603 bytes.
INT8 probability errors of about 0.826/0.330 exceeded the 0.05 deployment budget,
even though classification accuracy on 30 examples was 0.933/0.900 versus FP32's
0.900. A one-example accuracy difference is not broad quality improvement, and
the numerical gates correctly rejected distorted probabilities. Quantization
increased artifact size for this tiny graph. CPU instruction sets can change
numerical drift, so tests check the measured gate rather than a Windows-specific
expected failure. These results do not establish a CPU quantization latency gain.

For language inference, the new A100 experiment compares pinned published
Qwen2.5-0.5B-Instruct FP16 weights with the compatible published GPTQ-Int8 model.
It **loads existing quantized weights**; InferGrid did not implement GPTQ or
perform that model's quantization.

| Precision | Output tokens/s at concurrency 1 / 4 / 8 | P50 request latency at concurrency 8 |
| --- | --- | --- |
| FP16 | 90.53 / 320.09 / 641.61 | 0.789 s |
| GPTQ-Int8 | 64.85 / 250.86 / 491.20 | 1.035 s |

GPTQ was slower on this tested model/runtime/GPU. Each point has 24 requests and
64 output tokens, with real sync/async and gRPC-worker publication checks.
TTFT and estimated inter-token measurements are retained. SSE chunks can coalesce
tokens, so chunk timing is not exact per-token instrumentation. Small samples
make tail estimates uncertain.

The same pinned Tiny Shakespeare corpus digest supplies 16 fixed excerpts and
1685 scored tokens. FP16 perplexity was 100.0291 and GPTQ 100.4613: ratio 1.00432,
within the predeclared 1.15 relative gate. This is a narrow English public-domain
drama likelihood probe, not general generation quality, task accuracy or a model
benchmark-suite conclusion. Raw token log probabilities and sampling plans are
retained.

Observed startup was 117.66 s FP16 and 55.40 s GPTQ, but sequential run order and
cache warmup prevent attributing the difference solely to precision. Peak sampled
device use was approximately 15.70/15.67 billion bytes, including comparable
configured KV-cache reservation. This does not measure weight-only footprint or
demonstrate a material quantization memory saving. Snapshot index-file size must
not be presented as language-model weight size.

The original FP16-only A100 run remains separate: startup 143.58 s and token
throughput 88.67/315.05/625.30 at concurrency 1/4/8. Its pinned Transformers lazy
metadata backport, versions, provider settings and source commit remain in the
original reports. These earlier results are not overwritten by the new comparison.

## Failure outcomes and measured availability

The CPU fault portfolio has **17/17 passing scenario records**, 43 unique admitted
IDs, 41 successes and two expected terminal failures (timeout/model loading),
51 lease attempts, zero lost durable jobs and zero duplicate valid publications.
The eight extra lease attempts do not prove eight duplicate kernel executions;
actual duplicate CPU/GPU kernel execution count is not instrumented.

| Controlled CPU scenario | Detection seconds | Recovery seconds |
| --- | --- | --- |
| Worker process death | 1.353 | 9.350 |
| Heartbeat loss | 1.163 | 10.639 |
| Temporary partition/rejoin | 1.464 | 13.267 |
| Runtime failure | Not separately decomposed | 8.498 |
| Multiple worker loss | Not separately decomposed | 15.136 |
| Control restart | Not separately decomposed | 21.322 |

Additional executed cases cover draining while busy, duplicate/mismatched
idempotency, stale publication, queue overload, corrupt artifact rejection,
durable validation history, missing worker model files, unavailable provider,
malformed requests, bounded CPU memory pressure and store write-lock behavior.
Per-case raw probes, job states, events and exact owned-process cleanup are kept.

Availability here means successful divided by attempted independent `/readyz`
HTTP probes during that case's observed injection/recovery window. Worker death
recorded 171/171; control restart about 0.696; partition/rejoin about 0.995.
The corrupt-artifact/history test deliberately restarted its controller and its
observed window contained **88 transport failures and one final HTTP 200**,
ratio 0.0112. That short window mostly measures the intentional restart, not an
artifact-validator availability estimate. These observations are retained rather
than replaced with a favorable blanket figure. Readiness-probe ratios are not
long-term availability, admitted-workload success ratios, or evidence of a 95% SLO.

The historical Windows worker-kill experiment remains separately reproducible:
2.39 s detection and 15.29 s recovery on attempt two during model loading.
Historical Kubernetes `active-recovery.json` observed an active lease before
deleting an owned CPU pod. The current committed-source deployment repeated the
test in `current-active-recovery.json`, with pinned image IDs, ten completed jobs,
one required retry, scaling to three workers, persistent controller restart and
verified fresh post-restart inference. The current controlled batch window was
1000 ms. Historical default 5 ms behavior passed separately and is not assigned
the controlled run's recovery timing. Runner metadata records a dirty helper
tree alongside the committed source/image identities rather than concealing it.

The initial oversized-allocation probe observed CUDA OOM and a healthy device
afterward. A separate **actual GPU worker job** subsequently exercised an ONNX
CUDA `ConstantOfShape` allocation requesting 515396075520 bytes: the allocator
failed, the job exhausted its two permitted leased attempts and reached the
expected failed state, and the
next real ONNX GPU job succeeded with no lost job. A safe allocation-kernel probe
confirmed CUDA-node execution before the failing request. Its events, provider
profile and source hash are in `benchmarks/results/gpu/worker-oom/gpu-worker-oom.json`.
This establishes actual request-level GPU OOM retry and subsequent worker health.
That OOM run did not test GPU-pod failure. The separate RTX 2060 Kubernetes
qualification now records actual pod replacement and controlled active-lease
recovery; see [GPU Kubernetes](gpu-kubernetes.md) for its precise fault boundary.

## Observability, networking and remaining scaling limits

Prometheus scraped the actual control and worker services; Grafana provisioned
nine dashboards and queried real samples. The optional compression overlay
checked all nine measured benchmark gauge values against their source report.
GPU plots use allocation-visible NVML samples from actual GPU runs, including
loading and execution phases; they are not telemetry from local CPU Kubernetes.
The later worker-OOM/GPTQ run also retains actual GPU and generation exporter
samples under `benchmarks/results/gpu/worker-oom/`; this is not a claim that a
remote GPU was scraped by the local CPU Kubernetes monitoring stack.

The finalized current observability run used actual CPU API/gRPC exporters and
native Prometheus: **139 admitted IDs, 18 successes, eight expected load failures,
one expiry, 112 deliberate cancellations and zero lost IDs**. It observed queue,
reservation, batching, lease, worker-transition and stale-publication series and
accepted all 55 panel queries across nine dashboards. An accepted query does not
mean absent CPU-host GPU/generation panels contained observations or that the
Grafana UI was visually reviewed in this run.

Seven CPU alert categories passed `promtool` fixtures using real observed source
values held over **synthetic virtual minutes**. This validates rule thresholds and
hold durations, not wall-clock sustained alert firing. The separately validated
actual A100 exporter snapshot has a memory ratio about 0.3625, so its GPU-pressure
fixture correctly does not fire. Sustained positive GPU-pressure alert firing was
not observed; actual allocator OOM is a different condition. Source digests, raw
scrapes, query results and fixture provenance are in
`benchmarks/results/observability/current/validation.json`.

GPU utilization can be limited by tiny kernels, host submission/serialization,
model loading and decode concurrency. The traces describe the tested workloads,
not a definitive GPU-wide saturation diagnosis. Existing fine-grained timestamps
overlap; summing them into an exact admission/queue/load/network/kernel
decomposition would be unjustified.

Workers and controller frontends can be added, and real CPU/Kubernetes worker
scaling, physical two-GPU participation and local dual-controller failover have
executed. The authoritative
writer, advisory lock, shared artifact distribution, proxy, model initialization
and status/pull polling remain bottlenecks/failure domains. More replicas do not
automatically increase queue-write throughput or provide replicated storage.

A practical thousands-of-accelerators design needs measured workload partitioning,
sharded/row-lock-safe claims, durable independent artifact/object storage, stable
HA database and ingress, cache-aware resource accounting, bounded/long-poll or
streaming dispatch, role-scoped identities/TLS, topology-aware device placement,
admission budgets, automated fencing/operations, backups and sustained fault/load
testing. The logical 100-descriptor simulation does not validate that deployment.

The original brief explicitly permits real CPU Kubernetes, GPU scheduling
configuration and actual Amarel GPU workers when no approved GPU Kubernetes
environment exists, and classifies actual GPU Kubernetes as conditional stretch
work that must not prevent core delivery. The discovered route denied its GPU
Kubernetes network preflight and lacked subordinate-ID setup for an alternate
user-namespace route. No shared cluster plugin, node or account configuration was
changed. That Amarel route remains blocked; the separate RTX 2060 WSL2/K3s
experiment now validates the conditional GPU-pod extension. The permitted
fallback remains executed, and CPU evidence is not relabeled as GPU execution.

The tested compute-to-login SSH tunnel path also failed noninteractive
authentication using its verified pinned host key, with no account/host changes.
`benchmarks/results/gpu/hybrid-path-preflight.json` records the exact scope: it
does not establish that every hypothetical network path is impossible. InferGrid
instead executed its real control plane and GPU workers inside owned SLURM
allocations, alongside a separate local CPU Kubernetes demonstration, as the
original brief permits. An integrated local-Kubernetes-to-remote-GPU transport
claim is not made. Final CI/release checks still gate completion.

Historical seven one-GPU allocations used 1180 allocated seconds;
that older accounting artifact is not a total for newly submitted work.

## Figures and report regeneration

```powershell
uv run --with matplotlib python scripts/render_results.py
uv run python scripts/scheduler_experiment.py --output benchmarks/results/logical-fleet/new-suite.json
```

The renderer draws only observed traces or explicitly labeled logical simulation.
Missing inputs produce open topics, not invented samples. The index maps all
19 requested visualization topics to files, including real CPU scaling/overload,
physical GPU scaling, GPU batching/telemetry, quantized generation, faults, cold/warm inference and
heterogeneous logical resource use. It preserves original experiment provenance;
render time is not execution time.
