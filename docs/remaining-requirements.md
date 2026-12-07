# Remaining requirements and acceptance audit

Audit baseline: `6a2334c9596424fda695d559bfe97149018c88bd`, reviewed on
2026-12-06 America/New_York. This is a source-and-retained-evidence audit, not a
new hardware execution. Concurrent implementation after this baseline must be
checked against the acceptance conditions below.

## Current reconciliation after the retained follow-up runs

This overlay supersedes the **status** of the original gap tables below; their
baseline findings and finish conditions are preserved for auditability. Evidence
comes from separate recorded source snapshots, not one unchanged-source final
release run. The v1.0.0 core scope and permitted fallback are qualified. Local and
[remote CI](https://github.com/RaghulKS/InferGrid/actions/runs/47744621096) checks passed
all 164 tests, actual CPU Kubernetes, dependency/history scans and docs checks.
Do not reuse the historical 86-test count as a current completion certificate.

**Core scope correction from the original brief:** section 18 explicitly requires
real local CPU Kubernetes, validated GPU manifests and real Amarel GPU workers
when no authorized GPU Kubernetes service exists. Section 19 permits a real
in-allocation controller/worker experiment plus separate local Kubernetes when an
approved hybrid path is unavailable. Section 35 lists actual GPU Kubernetes as
conditional and states, “Stretch goals must not prevent delivery of the complete
core project.” Those mandatory fallbacks have executed. The blocked conditional
GPU-pod experiment remains honestly unvalidated; it is not a core completion stop
or authorization to bypass HPC policy. Separate demonstrations are not relabeled
as an integrated cross-network hybrid deployment.

| IDs | Current status | Retained evidence and remaining boundary |
| --- | --- | --- |
| H1 | **Executed on two distinct physical GPUs** | `benchmarks/results/gpu/multi-gpu/result.json`: two A100-PCIE-40GB devices within one owned allocation, CUDA kernel evidence per device, concurrent execution intervals and 128 jobs at each worker count. Both workers received real jobs (93/35). CPU correctness gate 1e-4 passed. Throughput fell from 57.61 to 18.90 RPS; no scaling gain is claimed. Exact executed source is `9d1ab39` with archive digest. |
| H2 | **Mandatory fallback satisfied; conditional GPU Kubernetes blocked** | [Amarel prerequisite check](amarel-kubernetes.md) and `benchmarks/results/gpu/kubernetes-preflight/result.json` establish the policy boundary. `kubernetes/current-active-recovery.json` proves current CPU orchestration; GPU manifests validate and actual Amarel distributed GPU inference ran. `gpu/hybrid-path-preflight.json` records denied noninteractive tunnel authentication with a verified pinned key, followed by the permitted in-allocation fallback. Actual GPU pod/recovery needs an administrator-supported service; no policy was changed. |
| H3 | **Executed** | `benchmarks/results/gpu/quantized/`: actual A100 FP16/published GPTQ-Int8 comparison, immutable revisions, distributed worker publication and pinned public-corpus likelihood. Perplexity ratio 1.00432 passed the 1.15 gate. GPTQ was slower here; comparable reserved KV pools do not establish weight-memory savings or general task quality. Actual generation/exporter metrics are also retained under `gpu/worker-oom/`. |
| H4 | **Executed locally with explicit operations boundary** | `benchmarks/results/ha/summary.json`: two controllers and synchronous PostgreSQL pair, automatic proxy controller recovery in 2.968 s, fenced operator-orchestrated primary promotion/rebuild in 18.617 s, 5/5 jobs, zero lost jobs/duplicate valid results. Database promotion is not autonomous; no GPU/Kubernetes HA or production-SLO claim. |
| E1–E4 | **Executed on real CPU services and physical GPU worker comparison** | `benchmarks/results/cpu-service/run-1/`: 21 scenarios, 624 offers, 556 verified successes and 68 expected admission rejections; repeated 1/2/3-worker, four-policy, two-model locality and overload runs. `low-load/` supplies the healthy offered-rate point. Scaling/locality gains were not consistent; configured 300 RPS was not achieved by the generator. H1 adds a negative one-versus-two physical GPU comparison. |
| R1 | **Executed mandatory fault/fallback matrix; conditional GPU pod extension open** | `benchmarks/results/faults/summary.json`: 17 passing real CPU service cases. `kubernetes/current-active-recovery.json` proves active CPU pod retry/scaling/persistent restart on the current image. `gpu/worker-oom/gpu-worker-oom.json` records two bounded OOM attempts then healthy CUDA inference. GPU pod recovery remains conditional under H2. |
| R2 | **Measured with explicit counting limits** | CPU fault cases retain 43 unique accepted IDs, 41 successes plus 2 expected terminal failures, 51 lease attempts, zero lost/unfinished IDs and zero duplicate valid publications. Probe ratios use their recorded observation windows; deliberate controller restarts can dominate them. Exact duplicate kernel executions are not measured: attempts and accepted results are reported separately, never relabeled as kernel counts. |
| M1 | **Implemented and live validated** | `benchmarks/results/observability/current/validation.json`: 139 actual CPU jobs, new scheduler/loading/batching/resource/recovery/outcome series, actual Prometheus scrapes and 55 accepted queries across nine dashboards. Actual allocated GPU/generation snapshot is separately validated. Seven CPU alert categories pass observed-source virtual-time fixtures; the actual below-threshold GPU trace is non-firing. Sustained positive GPU-pressure alert firing was not observed. |
| W1 | **Implemented; recorded local checks pass** | Fresh allocation-aware RAM/disk/health handling and capacity/compatibility decisions are implemented. Review fixes cover deprecation after a retry lease and idle cached-model switching when live memory is scarce. Final local/remote CI qualification passed; earlier workloads retain their original snapshots. |
| B1–B2 | **Implemented and recorded for the new experiments** | Raw offered/accepted/rejected/terminal outcomes, means/maxima/tails, repetitions, model/data hashes, versions and frozen executed-source manifests accompany the CPU/GPU runs. Historical runs are not backfilled or relabeled; the matrix combines documented snapshots and shared-host conditions. Final local/remote CI qualification passed. |
| A1–A3 | **Implemented; pipeline and recorded local checks pass** | Durable registry validation/state/history, correlation identity and safe immutable input-artifact references exist. Two public-data model configurations, real inference and an actual failed numerical gate are in the CPU pipeline evidence. Deprecation blocks fresh/retried placement; exact runtime/precision capabilities are transported in typed protocol field 8. Final local/remote CI qualification passed. |
| Q1 | **Executed as CPU-constrained infrastructure** | `benchmarks/results/cpu-service/edge/`: actual one-CPU/512 MiB Docker limits, 32/32 requests, cgroup memory pressure and runtime measurements. This is not embedded-device or custom-accelerator evidence. |
| C1 | **Operator workflows extended and executed** | Reproducible owned allocation scripts cover quantized generation, GPU worker OOM and the passed physical multi-GPU experiment. Source archives, model revisions, metrics and scoped cleanup remain retained. |
| C2 | **Implemented and checked** | [Flow index](flows.md) covers 14 topics in seven diagrams. The offline validator checks maintained Markdown links/fences and actual public contract limits; CI includes it, PostgreSQL integration and observed-source promtool fixtures. External URLs and Mermaid visual rendering are outside that offline check. |
| P1 / J | **Report and all 19 figure topics rendered** | `benchmarks/figures/index.json` records all 19 topics with input hashes/tool versions. The reporting update incorporates actual multi-GPU and current Kubernetes evidence. `benchmarks/results/logical-fleet/suite.json` covers 3/10/100 descriptors × four policies; scheduler calls are timed, while service/utilization/fragmentation remain simulated. Simulation does not substitute for hardware execution. |
| T1 | **Reconnect/recovery executed; operating limits documented** | Actual heartbeat/partition/rejoin, controller restart, runtime death, busy drain and fleet-loss cases ran. Runtime-child cleanup and idle cache switching have regression coverage. Polling, one cached model, trusted artifacts and external runtime/server ownership remain explicit supported boundaries. |

The core delivery gates are qualified in the retained release receipt. The tables
below preserve historical gaps and must be read with this current overlay.
Actual GPU Kubernetes remains a conditional blocked extension,
not a missing mandatory fallback. The report retains limits: exact kernel execution
counts, sustained production availability, positive sustained GPU alert firing,
cross-device/embedded hardware and general language-task quality are not inferred
from these short experiments. Conditional features listed below remain conditional.

The original project brief's sections 9–30 and 33–38 define the project work.
The user's subsequent instruction excludes all employer, interview, application,
resume, and study-package work. Those excluded deliverables are not blockers.
The latest instruction requires continued execution until the project is fully
finished. Publishing `v0.1.0-rc.1` did not satisfy every feasible requirement.

## Status rules

- **Executed** means a retained result shows the actual workflow ran.
- **Covered** means source and automated tests implement the behavior; this does
  not substitute for an explicitly required process, pod, or hardware experiment.
- **Partial** means a substantial implementation exists but a listed requirement
  or measurement is absent.
- **Open** means no matching implementation or execution evidence was found.
- An absent optional optimization is not automatically a core defect. Conversely,
  honestly documenting a mandatory missing experiment does not complete it.

At this original audit, four extensions were being pursued: independent multi-GPU
workers, actual GPU Kubernetes, quantized-vLLM and control-plane failover. The
current overlay records the executed extensions and corrects the GPU Kubernetes
scope using the original brief's explicit mandatory fallback/conditional rule.
The baseline tables remain preserved; they do not override that rule.

## Original baseline evidence (preserved)

| Capability | Owning source and tests | Retained execution / exact boundary |
| --- | --- | --- |
| Durable queue, claims, reservations, idempotency, bounded retries, deadlines, cancellation and fencing | `src/infergrid/store.py`; `tests/test_store.py` | SQLite WAL single writer; concurrent claims and deterministic clock faults covered; process/pod restart evidence below. No replicated writer/failover. |
| Real HTTP admission and typed gRPC worker lifecycle | `api.py`, `transport.py`, `proto/infergrid/proto/control.proto`; `test_api_transport.py` | Actual CPU workers through real gRPC. Typed identities/fences coexist with validated JSON manifest/payload/telemetry fields. |
| Reference and ONNX CPU inference; artifact integrity and golden-output gate | `artifacts.py`, `runtimes.py`, `compression.py`; artifact/runtime/compression tests | `benchmarks/results/cpu/evaluation.json`; FP32 and generated dynamic/static INT8 evaluated; Windows INT8 fidelity failures are real negative results. |
| Actual GPU ONNX FP32/FP16 and dynamic tensor microbatching | `scripts/gpu_experiment.py`; GPU helper tests | `benchmarks/results/gpu/onnx.json`, `cuda-profile.json`; one physical A100; actual provider evidence, correctness and batching measurements. Not GPU Kubernetes or multiple GPUs. |
| Actual vLLM generation, streaming measurements, adapter and durable publication | `scripts/llm_experiment.py`, `runtimes.py`; `test_llm_experiment.py`, `test_runtimes.py` | `benchmarks/results/gpu/vllm.json`; one A100, pinned Qwen FP16, concurrency 1/4/8, 24 requests per point. Not a quantized model; small-sample tails. |
| Multiple actual CPU workers, concurrency and batching | `benchmarks.local_demo`; `test_api_transport.py` | `benchmarks/results/read-concurrency/`: two CPU workers, six points, 600 successful requests total. A fixed two-worker experiment is not a one-versus-many scaling experiment. |
| Process failure, fenced reassignment and completion | `benchmarks.local_demo`, `test_store.py` | `read-concurrency/recovery.json`: killed an owned worker in running state during model loading; detection 2.387 s, completion 15.290 s, attempt 2. Not interruption of a long GPU kernel. |
| Local Kubernetes deployment, scaling, active pod recovery and persistent control restart | `deploy/kubernetes/base`, `scripts/kubernetes/smoke.py`, deployment tests | `kubernetes/active-recovery.json`; actual CPU pods. Controlled retry uses a 1000 ms batch window. Separate default configuration smoke is retained. |
| Prometheus and nine provisioned Grafana dashboards | `metrics.py`, `deploy/monitoring`, `deploy/monitoring/validate.py`; `test_metrics.py`, deployment tests | `observability/with-benchmarks.json`: real CPU workload samples, both targets scraped, dashboard datasource queries and nine measured compression gauge samples checked. GPU telemetry remains a separate allocation's evidence. |
| Scheduler policy code | `store.py`, `scripts/scheduler_experiment.py`, `test_scheduler_experiment.py` | `benchmarks/results/scheduling.json`: only three logical descriptors and invented, explicitly simulated service durations. This validates code/assumptions, not physical scheduler performance. |
| CI and reproducible CPU installation | `.github/workflows/ci.yaml`, lockfile | `validation/tests.json`: recorded 86 passed, no skips, at source commit `3218034…`; clean-install and dependency reports retained. This audit did not rerun that suite or prove new changes pass. |

Paths under `src/infergrid/` and `tests/` in this table are abbreviated after their
first occurrence. No existing result should be relabeled as a newer source run.

## Original baseline gaps and acceptance conditions (preserved)

Each row names a concrete finish condition. Independent CPU work can proceed
while an exact owned GPU job is queued. Track job IDs, output readiness, failures
and collection in private execution state; do not submit duplicate allocations.

| Priority / ID | Requirement and present gap | Action and acceptance evidence |
| --- | --- | --- |
| P0 H1 | **Multi-GPU / independent GPU workers:** inventory intentionally requires exactly one CUDA-visible device per worker; all retained runs use one physical GPU. | Launch two independent, exactly tracked workers, each restricted to its assigned device; do not weaken allocation fencing to enumerate the host. Execute real inference on both simultaneously, preserve sanitized two-device inventory, leases/placement, outputs, resource use and one-versus-two throughput/latency. Document physical devices versus processes; tensor parallelism is a separate optional feature. |
| P0 H2 | **GPU Kubernetes execution:** GPU overlay is configuration-only. Base worker affinity and shared artifact PVC assume co-location with the control pod, which must be reconciled with actual GPU-node placement. | Use only an authorized GPU cluster, discover allocatable devices/plugin first, build the GPU image, mount a supported immutable artifact, execute inference through admission/gRPC on a GPU pod, prove CUDA graph execution, collect metrics, delete the exact active worker pod and prove fenced recovery. Record resource requests, visibility and node-independent sanitized topology. CPU kind + SLURM is not this test. |
| P0 H3 | **Quantized vLLM:** precision schema lists AWQ/GPTQ/FP8, but worker registration advertises only FP32/INT8/FP16 when ONNX is installed and no quantized execution exists. | Choose a licensed, immutable compatible quantized snapshot for the actual GPU/runtime; advertise only genuinely executable runtime/precision combinations. Compare against a compatible unquantized baseline: load time, memory including clear cache-vs-weight distinction, TTFT, mean ITL estimate, end-to-end latency, output tokens/s and a meaningful pinned public quality set. State whether loading existing quantized weights or doing quantization. Route a quantized job through the real worker protocol, not only a direct vLLM request. |
| P0 H4 | **HA control plane:** one SQLite writer, one `Recreate` control replica and one volume; restart recovery is not failover. | Preserve the safe SQLite development mode. Add and validate a real supported HA mode with transactional ownership/fencing and safe concurrent claims. Kill the active controller during admitted/running work; prove a surviving controller handles admission/results without split brain, lost durable jobs or duplicate valid publications. Record election/lock/replication assumptions, bounded outage and recovery timeline. A second process sharing unsafe SQLite storage does not qualify. |
| P1 E1 | **Real scheduler comparison (brief experiment D):** only simulated policy results exist. | Run FIFO, least-loaded and resource-aware/locality policies against the same real multiworker workload and reproducible model mix. Retain queue waits, completion distribution, placement/rejections, load time, reservation pressure, scheduling overhead and fairness; add fragmentation/utilization where meaningful. Repeat or disclose uncertainty. |
| P1 E2 | **Worker scaling (experiment E):** current CPU service benchmark fixes workers at two. | Execute 1/2/3 CPU-worker runs under identical requests, batching/config and load; measure scaling and saturation. Extend to physical GPUs under H1. Distinguish CPU scaling, one-GPU process sharing and independent GPU devices. |
| P1 E3 | **Locality/cache experiment (experiment G):** implementation caches one model; simulated warm=2/cold=6 seconds is not measured loading. | Run at least two immutable real models/versions, cold starts and warm reuse, with locality enabled/disabled; measure actual model load and completion/queue times and show placement decisions. Record eviction/switching behavior and avoid attributing runtime warmup to scheduler benefit. |
| P1 E4 | **Overload experiment (experiment I):** bounded queue unit test exists, but no retained arrival-rate saturation/recovery run. | Sweep measured offered load through saturation using real inference. Retain offered/achieved rates, accepted/rejected/failed/timed-out counts, queue trajectory, p50/p95/p99, resource use and return-to-healthy behavior. Bound the load generator itself and distinguish client queuing from service backpressure. |
| P1 R1 | **Complete mandatory fault suite:** only process kill, pod deletion, restart, deterministic state faults and mocked runtime/device faults are evidenced. | Execute and retain the 15-scenario matrix below. Prefer owned local processes/proxy fault controls; use GPU allocation only for actual memory/device cases. Make expected terminal/retry outcomes explicit. |
| P1 R2 | **Fault measurement completeness:** existing recovery result lacks experiment availability, lost-job count, duplicate-execution count and fleet failure outcomes. | Add independent observation of admissions/completions throughout each fault window; count submitted IDs, execution attempts, accepted result publications and final jobs. Report detection, reassignment, postfailure queue delay, recovery, success, duplicate executions/results, lost jobs and availability with a precise denominator. |
| P1 M1 | **Metrics coverage:** dashboards exist, but several requested scheduler/worker/reliability/request measurements are absent from exporters. | Add the missing metrics described below using bounded labels, update dashboards and alerts, then execute the real scenarios producing each series. Validate Prometheus queries, rather than dashboard JSON presence alone. |
| P1 W1 | **Dynamic resource health:** scheduling uses registration-time memory/capacity and only liveness/draining state; heartbeats store free memory but scheduler does not use fresh telemetry. No disk-capacity check is present. | Add conservative live-resource/capability health handling without subtracting the same model twice or trusting stale free-memory samples. Distinguish busy/degraded/unavailable or equivalent structured reasons, honor safe capacity changes, and reject/defer incompatible/unhealthy placement. Check artifact/runtime-output filesystem capacity where relevant and test controlled resource exhaustion. |
| P1 B1 | **Benchmark statistics/configuration:** `summarize` reports p50/p90/p95/p99, counts and throughput, but no mean/max, explicit timeout/rejection rates, offered/achieved rate or repetitions. | Extend summaries while preserving raw observations. Support reproducible repetition/measurement windows and input/output/configuration matrices. Preserve arrival time versus semaphore start; record timeout/error categories rather than collapsing all to failure. Reject nonfinite or incorrectly typed configuration values. |
| P1 B2 | **Experiment provenance:** reports vary in fields; CPU evaluation names Iris without an explicit dataset content version/digest; service reports have only selected package versions. Several runs use dirty source trees. | Record immutable dataset/version or public-data digest, model artifact hash/revision, commit plus dirty patch/source digest, complete runtime/provider config, worker/device counts, inventory, driver, seed, timings and limitations. Do not invent missing historical fields; rerun required comparisons on a pinned source snapshot. |
| P1 A1 | **Registry/deployment lifecycle:** successful immutable manifests persist; failures increment a counter but rejected validation/state/history, creation time and deployment status are not persisted. | Add durable validation outcomes and created/validated timestamps, explicit artifact-format metadata or a documented derived format, and deployability/deprecation gating sufficient to describe model lifecycle. Preserve immutable artifact/version identity. Test failed validation, approved use, deprecated/nondeployable rejection and restart history. Avoid a cosmetic collection of unused states. |
| P1 A2 | **Configurable evaluation/inference pipeline:** scripts prepare, validate and benchmark a fixed Iris workflow; there is no reusable config joining validation, evaluation, execution and report generation. | Add a small validated pipeline configuration/runner using the existing components. Demonstrate two real configurations, public-data identity, correctness/quality gate, memory/failure measurements, raw results and generated report. Include an actual failed artifact/numerical gate. |
| P1 A3 | **Required job metadata:** correlation identity and input-artifact references are absent from `JobRequest`/persistent schema. Inline inputs are bounded but large controlled input artifacts have no transport path. | Persist and return a validated correlation ID through events/logs and idempotency behavior. Add safe immutable bounded input-artifact references for supported large/batch data, or explicitly settle and document a bounded inline-only scope against the requirement. Test path/digest/size rejection and correct request association; never accept arbitrary filesystem/URL inputs. |
| P1 Q1 | **CPU-constrained edge-oriented deployment:** one ORT thread is configurable and current evaluation uses it, but no explicit constrained-memory deployment or comparison is retained. | Provide a compact ONNX CPU profile with declared thread and container/cgroup memory limits; execute correctness, latency/throughput, RSS/peak memory and failure behavior under those limits. Label it CPU-constrained/edge-oriented, never embedded hardware. |
| P1 C1 | **New GPU workflow reproducibility:** separate manually executable GPU workflows already exist as `scripts/gpu_experiment.py` and `scripts/llm_experiment.py`, with commands in `docs/reproduction.md`; this original requirement is satisfied. Their configuration does not cover H1–H3. | Extend the existing operator-run workflows for the newly selected hardware/quantization cases and retain pass/fail evidence. A GitHub GPU runner is not required. Keep allocation/device/provider guardrails and no persistent shared-cluster runner or SSH secrets in GitHub Actions. |
| P1 C2 | **Documentation checks and required diagrams:** CI lacks documentation/link checks; only README architecture and job lifecycle Mermaid diagrams were found. | Add a compact link/diagram/source-consistency check and the diagram coverage table below. Fix stale claims such as runtime docs' 4096 input rows versus contract's 256 and distinguish runtime-only SSE from public durable-job output. |
| P1 P1 | **Reporting:** renderer outputs four figures; most of the 19 requested views have no figure or matching experiment. | Generate the missing measured/simulated figures after E1–E4/R1/H1–H3, keep raw inputs, and answer all engineering-report questions with evidence or an explicit unresolved result. Do not fill required views with fabricated data. |
| P2 T1 | **Transport/resource operations:** acquire uses short polling; worker exits on some acquire failures; no retained partition/reconnect experiment proves its behavior. Artifact/cache capacity/cleanup policy is mostly an operator convention. | Use R1 to establish actual reconnect/restart semantics and improve if necessary. Document bounded polling load, runtime-process cleanup after parent death, cache switching, immutable concurrent reads, and exact owned cleanup. Add only mechanisms needed by measured failure/resource cases. |

## Original mandatory fault-injection matrix and baseline status (preserved)

All numbered scenarios come from original section 20. “Unit” below means useful
coverage exists but a controlled real-service scenario remains to be recorded.

| # | Scenario | Current support/evidence | Remaining acceptance |
| --- | --- | --- | --- |
| 1 | Worker process terminates during inference | Actual owned process kill; interrupted cold model load | Retain existing evidence; add warmed/active real inference termination, including child cleanup and fenced re-execution. |
| 2 | Worker stops heartbeats | Clock-driven Store coverage | Hold an owned live worker's heartbeat path while a lease exists; observe expiry, reassignment and stale completion rejection. |
| 3 | Worker temporarily unreachable | Transport configuration; no executed partition result found | Interrupt only its control connection using an owned proxy/tunnel; restore it; measure stale session/lease behavior and recovery without external network changes. |
| 4 | Runtime fails | Error propagation and retry classification unit coverage | Cause an owned runtime subprocess/server to fail during an admitted real job; prove correct retry/permanent classification, cleanup and next-job health. |
| 5 | Artifact fails validation | Actual compression negative results; corruption/path tests | Record API admission of an actually corrupt or failing artifact, durable rejection/reason and no deployable version. |
| 6 | Model fails to load | Cancellation/load-helper tests | After a valid admission, cause controlled worker-local missing/incompatible bytes; capture load failure, bounded outcome and model-load alert series. |
| 7 | Execution timeout | Store/batcher deadline tests | Run actual execution past the job budget; prove expiry, subprocess/HTTP cancellation or bounded cleanup, no late publication and released reservation. |
| 8 | Duplicate request | Idempotency tests and end-to-end test | Submit repeated real concurrent idempotency keys; assert one durable ID, matching payload replay and mismatched payload conflict; count accepted results. |
| 9 | Failed worker publishes stale result | Store session/generation tests | Hold real old-owner publication across reassignment, then release it; capture protocol rejection and exactly one accepted result. |
| 10 | Control restarts | Actual Kubernetes restart retains completed results and supports fresh work | Add queued/running-work restart and admission/result observations over the outage; HA test is H4 rather than rebranding this restart. |
| 11 | Worker pod deleted | Actual active CPU-pod retry evidence | Retain actual attempt increment/fencing result; repeat with GPU pod under H2. |
| 12 | Worker drained with requests | Async worker test proves heartbeat maintained until inflight completion | Real service: drain busy worker, preserve inflight completion, reject new claims, then shut down cleanly with other worker continuing. |
| 13 | GPU memory-pressure failure | Mocked fatal ECC is different; no actual GPU-OOM result found | In an exact owned allocation, deliberately bounded request/model memory pressure; capture actual runtime OOM/failure, release/recovery and subsequent health. Do not exhaust unrelated devices or node RAM. |
| 14 | Queue overload | Store queue-cap test | Execute E4; prove API rejections and stable bounded queues plus recovery after offered load falls. |
| 15 | Multiple workers unavailable | No retained fleet-loss scenario found | Stop only two or more owned workers with queued/inflight work, observe persistent queue and bounded outcomes, restore capacity and prove no lost durable jobs. |

Every scenario should retain configuration, source identity, observed timeline,
raw events, output verification and cleanup evidence. Do not call mocked CUDA,
clock movement, or a descriptor simulation an actual GPU failure.

## Original baseline metrics gaps (preserved)

`metrics.py` currently exposes admission outcomes, successful job duration, queue
wait, retries, lease expirations, stale-result rejections, job/worker/model gauges,
artifact validation, load failures, heartbeat age, selected GPU counters, and
measured compression gauges. `batching.py` adds size/formation/execution
histograms. The following are missing or insufficiently distinguished:

- Completed success/failure/timeout/rejection counters and request latency for all
  outcomes; model loading duration and loaded-model/active-job/reservation counts.
- Scheduling call duration/decision count, rejected/no-eligible-worker decisions,
  rejection reasons and bounded worker placement/resource-pressure information.
- Worker failure/recovery transitions and recovery/rescheduling durations.
- Per-request batch queue delay, separate from the first item's formation window.
- TTFT, output-token count and ITL estimate from the actual vLLM request path.
- CPU/system-memory measurements and available GPU temperature/power readings;
  discovery obtains some values that are not exported today.

Preserve correct counters/gauges/histograms and bounded labels. Arbitrary job IDs,
request IDs, raw errors and unbounded model revisions belong in structured events,
not labels. Validate all seven alert categories against controlled real metrics;
existing rule YAML alone does not show alerts fire correctly.

## Original experiment and figure gap ledger (preserved)

| Experiment | Status | Missing result / required figures |
| --- | --- | --- |
| A single-worker CPU/GPU baseline | Partial | GPU runtime baseline exists; distributed CPU service uses two workers. Add one-worker service baseline and cold-start separation. |
| B concurrency | Executed, limited | CPU and vLLM concurrency curves exist; add input/output lengths, explicit offered-load sweep, repetitions and saturation interpretation. |
| C batching | Executed, limited | Actual tensor batching evidence exists. Add P50/P95/P99 versus offered load, batch queue/formation distribution, timeout rate and corresponding memory/utilization series. |
| D policies | Simulation only | Real comparison E1 and policy/queue/fairness/pressure figures. |
| E scaling | Open | One-versus-many CPU/GPU comparison E2/H1 and scaling figure. |
| F compression | Executed ONNX; vLLM open | Quality/artifact-size/performance exists for CPU ONNX; memory comparison and quantized-vLLM H3 remain. Negative quality gates must remain visible. |
| G locality/cache | Open as measured comparison | Cold/warm model load and completion figure, model-aware placement decisions. |
| H failure recovery | Partial | Existing single process/pod timelines; complete matrix, availability, success-rate and recovery figures. |
| I overload | Open | Queue waiting versus arrival rate, latency versus offered load, overload/rejection/timeout figures. |
| J heterogeneous simulation | Executed at 3 descriptors only | Parameterize larger fleets (e.g. 10/100 logical descriptors), measure overhead, fairness, fragmentation and resource utilization; clearly mark simulation and retain assumptions. |

Of the 19 required visualization topics, the four existing files cover parts of
throughput/concurrency, dynamic batching throughput/tail comparison, compression
size/latency/fidelity, TTFT and token throughput. GPU utilization/memory,
queue-versus-arrival, policy comparison, worker scaling, cold/warm inference,
recovery/success rate, overload and heterogeneous resource-use views remain.
P50/P95/P99 **versus offered load** is distinct from current P95 versus concurrency.

## Documentation and diagram acceptance

All named core documentation files exist. Existence is not completeness. Add or
extend maintainable diagrams for control/execution planes, Kubernetes/SLURM
topology, gRPC flow, registration, GPU placement, lease fencing, failure recovery,
artifact validation, deployment lifecycle, tensor batching, native vLLM continuous
batching, ONNX quantization, observability and benchmark methodology. Existing
overall architecture and lifecycle diagrams can be reused and expanded rather
than duplicated mechanically.

The final engineering report must resolve evidence for batching/P99 trade-offs,
policy behavior, locality, saturation, worker scaling, GPU limitations,
compression/memory/quality, detection/recovery, delivery semantics, controller
failure, scalable components/bottlenecks and a realistic thousands-of-accelerators
design. Do not claim large physical fleet execution from J's simulated fleet.

## Scope distinctions that should not create unnecessary work

- The original command list, suggested job-state vocabulary, directory layout,
  commit count and milestone sequence are illustrative. A consistent supported
  CLI and equivalent explicit lifecycle suffice; do not add unused synonyms or
  empty commits to match examples.
- The existing documented operator-run GPU scripts satisfy the separate manually
  executable GPU-workflow requirement. CPU CI not executing CUDA is an honest
  boundary, not a reason to create an unauthorized shared-cluster runner.
- Rejecting ONNX external tensor data is an intentional safe supported subset;
  accepting every ONNX storage variant is not mandatory.
- vLLM owns token scheduling/continuous batching; an adapter may correctly use
  an operator-managed server. Do not claim InferGrid implemented PagedAttention.
- Runtime-level SSE is real streaming but is not a streaming HTTP admission API;
  scope must be explicit. Transparent replay after partial output is not required.
- A generic validated compiler-artifact interface is required documentation;
  implementing MLIR or custom kernels is not. TensorRT, pruning, canaries,
  multi-tenancy, distributed tracing, actual embedded devices, cross-architecture
  GPU comparisons and integrations with other projects remain conditional until
  expressly selected. No new purchases or changes to unrelated projects follow
  from the word “everything.”
- Long-term uptime, production SLOs, fully hostile-code sandboxing and thousands
  of physical accelerators require evidence and operational work beyond a short
  project run. Precise limitations are required, not fabricated achievements.
- A real network path must be tested before an integrated hybrid claim. The
  brief explicitly permits local Kubernetes plus an isolated in-allocation
  distributed GPU control plane when approved connectivity is unavailable.

## Final release gate

Apply this gate to the mandatory core and its executed approved fallback.
Conditional hardware extensions remain explicitly classified; unsupported HPC
privileges or policy workarounds are not prerequisites for delivery.

1. Close each selected implementation row with source/tests and each execution
   row with immutable sanitized raw results. External resource unavailability
   remains an explicit open blocker; a polling script alone does not close it.
2. Run the current required checks: `uv run pytest`, `uv run ruff check .`,
   `uv run ruff format --check .`, type checks, protocol regeneration/diff,
   container/Kustomize/Compose checks, CPU Kubernetes integration, security and
   dependency scans, documentation checks and relevant real GPU workflows.
3. Independently review distributed correctness, runtimes, infrastructure,
   reliability, performance and security against the final implementation.
   Resolve critical/high defects. Do not turn an explicitly disclosed dependency
   exception into a claim that its audit is clean.
4. Reconcile `docs/progress.md`, capability matrix, report, remaining ledger and
   private `.local/execution-state.json` against actual runs. Retain source
   versions and limitations rather than silently upgrading old evidence.
5. Verify the tracked/public tree contains no credentials, sockets, local
   ownership state, private cluster identifiers or excluded personal materials.
   Preserve precise ownership for ongoing jobs and cleanup only exact InferGrid
   resources after artifacts are collected.
6. Commit genuine changes only as author **and** committer `RaghulKS`
   (`163767982+RaghulKS@users.noreply.github.com`), no co-author trailers. Publish
   an accurately classified release only after its acceptance evidence exists.

No test, remote resource discovery, GPU job, pod operation or CI run was executed
by the original audit pass. Its preserved tables describe the stated baseline;
subsequent executed results and current open gates are reconciled in the overlay
above. Neither the original audit nor the overlay certifies whole-project completion.
