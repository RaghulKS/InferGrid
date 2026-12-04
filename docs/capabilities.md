# Capability evidence matrix

This describes current implementation and retained execution, not final release
qualification. The original `v0.1.0-rc.1` delivery is historical; its test count and
resource cleanup statements are not current. Final current-source checks are
pending. See the [acceptance overlay](remaining-requirements.md),
[progress](progress.md) and [engineering report](engineering-report.md).

Evidence paths below are relative to `benchmarks/results/`. Experiments retain
separate source hashes/snapshots. A logical descriptor, a SLURM GPU worker and a
Kubernetes pod are distinct categories.

| Capability | Current status / evidence | Explicit boundary |
| --- | --- | --- |
| Durable queue and admission | Implemented; real CPU API/gRPC/process and pod runs, concurrent idempotency and restart evidence | SQLite WAL remains one local-disk control service; disk destruction is not covered. |
| Optional replicated controller mode | Executed: `ha/summary.json`, 5/5 jobs, zero lost jobs/duplicate valid results, automatic controller routing in 2.968 s | Synchronous PostgreSQL pair; database promotion is fenced and operator-orchestrated, measured 18.617 s. Not autonomous DB election, Kubernetes HA or production availability. |
| Typed worker transport and capabilities | Implemented; sessions/generations and per-runtime precision map in protocol field 8 | Executable/configured combinations; reference runtime cannot be mislabeled CUDA. Final whole-suite/proto checks pending. |
| Fencing, retries, cancellation and drain | Actual CPU fault matrix, active CPU pod recovery and GPU worker OOM recovery | At-least-once execution with fenced publication; lease attempts do not count exact kernel invocations. |
| Live resource constraints/cache switching | Implemented; fresh memory/disk/health handling and focused regression tests, including idle cached-model replacement | Conservative telemetry and one cached immutable model per worker; final checks pending after review fixes. |
| Immutable registry lifecycle | Durable success/rejection history, approval/deprecation timestamps/format and restart evidence | Deprecation blocks new/retried placement; already valid running leases may finish. Bytes/version identity remains immutable. |
| Correlation and input artifacts | Persistent correlation identity and safe bounded immutable input references with tests | Relative root paths and digest/size/shape checks; no arbitrary filesystem/URL loading. |
| Safe reference/ONNX inference | Real CPU pipeline plus actual A100 FP32/FP16 and CUDA kernel evidence | Trusted-operator artifacts, no pickle/remote code; deliberately bounded format/model support. |
| Tensor dynamic microbatching | Actual CPU/service and single-A100 runtime measurements; cancellation/output association checks | Only compatible model/provider identities share a batcher. GPU runtime timings exclude full distributed admission costs. |
| ONNX compression and reusable pipeline | Held-out FP32/INT8 evaluation; two frozen-source CPU configurations and actual failed numerical gate | Historical Windows INT8 fidelity failures remain failures. Small Iris split is not broad task quality. |
| vLLM sync/async/SSE and quantized generation | Pinned FP16/GPTQ-Int8 A100 runs and distributed publication: `gpu/quantized/` | Published quantized weights were loaded. Public-corpus likelihood ratio 1.00432 passed its gate; GPTQ was slower here. Runtime SSE differs from durable-job final results. |
| GPU memory failure/next-job recovery | Allocated worker OOM, two bounded attempts then healthy CUDA inference: `gpu/worker-oom/` | Oversized allocation failure; no hardware-loss or Kubernetes-pod claim. |
| CPU worker scaling and policies | Repeated 1/2/3-worker and four-policy runs: `cpu-service/run-1/` | Shared-host results were variable/nonmonotonic; locality did not consistently improve placement performance. No physical GPU scaling conclusion. |
| Real overload/recovery | Offered-rate sweep and verified recovery; main suite: 624 offers, 556 successes, 68 rejections | Configured 300 RPS was not achieved by the generator. Actual offered rates and uncertain short-run tails are retained. |
| CPU-constrained deployment | One-CPU/512 MiB Docker profile, 32/32 requests: `cpu-service/edge/` | CPU-constrained infrastructure, not embedded hardware/custom acceleration. |
| CPU faults and measurement | 17 passing case reports: `faults/`; 43 accepted IDs, 41 successes plus 2 expected failures, zero lost/unfinished IDs/duplicate valid results | Sampled readiness includes intentional faults/restarts; not production uptime. Exact duplicate kernels are unmeasured. |
| CPU Kubernetes | Existing active pod deletion/retry, scaling and persistent restart: `kubernetes/` | Final current-image check pending; controlled active-retry evidence uses a 1000 ms batch window. |
| GPU Kubernetes | Validator/overlay implemented; actual prerequisite result: `gpu/kubernetes-preflight/` | **Blocked:** approved Amarel networking/cgroup prerequisites unavailable. No GPU pod or GPU pod-deletion recovery. [Details](amarel-kubernetes.md). |
| Independent physical multi-GPU workers | Owned request queued; workflow/checker implemented | **Open:** no two-device allocation, simultaneous independent-device result or one-versus-two performance claim. |
| Accelerator inventory / SLURM ownership | Allocation-visible CUDA UUID/NVML A100 telemetry; exact owned jobs/cleanup | No account-wide enumeration/cancellation or shared-host changes. Private ownership supersedes old totals. MIG/topology/cross-device claims remain unvalidated. |
| Metrics, alerts and dashboards | Real CPU exporters/Prometheus, 139 jobs, 55 accepted queries across nine dashboards; actual GPU/generation snapshot separately checked: `observability/current/` | Seven CPU alerts use observed-source virtual time. GPU trace is below threshold; sustained positive pressure firing unobserved. Query acceptance does not prove every panel had data or visual UI review. |
| Logical fleet | 3/10/100 descriptors × four policies: `logical-fleet/suite.json` | Real scheduler-call costs; explicitly simulated service/utilization/fairness/fragmentation. No physical fleet implied. |
| Docs, plots and CI | Seven diagrams/14 topics, offline docs/contract checks, 19 figure topics with input hashes; PostgreSQL/promtool CI steps added | Final tests/security/CI and release-source verification pending. External URLs/full Mermaid visual rendering are outside the offline check. |
| Conditional extensions | Pruning, TensorRT/custom kernels, embedded devices, multi-tenancy/large physical fleets are not selected validated capabilities | No fabricated implementation, speedup, hardware or sustained-SLO claim. |
