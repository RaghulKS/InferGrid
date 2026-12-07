# Progress

## Current working-tree reconciliation

The v1.0.0 core scope and permitted hardware fallback are validated. Retained evidence includes:

- Committed core/tooling: 164 local tests passed with zero skips, including real
  PostgreSQL integration. Lint, formatting, typing and offline docs checks pass.
  Separate privacy/source-archive review and the CPU dependency audit pass.
  Current CPU Kubernetes and [GitHub CI](https://github.com/RaghulKS/InferGrid/actions/runs/47744621096)
  passed, including all 164 tests, real PostgreSQL, alerts and history scanning.

- Real CPU scaling/policy/locality/overload: 21 scenarios, 624 offers, 556 verified
  successes and 68 expected admission rejections. The shared-host results do not
  show consistent scaling or locality improvements. A separate one-CPU/512 MiB
  deployment completed 32/32 requests; the final Windows pipeline smoke also
  completed 32/32 without claiming those container limits.
- Two actual public-data ONNX configurations, immutable validated outputs and an
  intentionally failing numerical gate. Registry lifecycle/history, correlation
  IDs, safe input references, fresh resource health and typed runtime/precision
  capabilities are implemented. Review fixes for deprecated retry placement and
  idle cached-model switching have focused regression coverage.
- Actual A100 FP16/GPTQ-Int8 comparison and pinned public-corpus likelihood;
  perplexity ratio 1.00432 passed the 1.15 gate. Published quantized weights were
  loaded, not locally quantized. GPTQ was slower in these small sequential runs.
- Actual allocated GPU worker OOM: two bounded failed attempts, then a successful
  healthy ONNX request, with CUDA kernel evidence and no lost jobs. This is not
  hardware loss or GPU Kubernetes recovery.
- Two distinct physical A100-PCIE-40GB devices executed real distributed CUDA
  inference from pinned source `9d1ab39`: 128 jobs at one worker and 128 at two,
  per-device kernel proof, overlapping execution intervals and placement 93/35.
  The 1e-4 CPU correctness gate passed. Throughput declined from 57.61 to 18.90
  RPS; this is a negative scaling result, not an inferred multi-GPU speedup.
- Current CPU Kubernetes active retry, three-worker scaling, persistent controller
  restart and fresh inference passed in `current-active-recovery.json`.
- Local two-controller/synchronous-PostgreSQL failover: 5/5 jobs, automatic
  controller proxy recovery in 2.968 s, fenced operator-driven database promotion
  and replica restoration in 18.617 s. No duplicate valid results or lost jobs.
- Seventeen passing CPU fault cases: 43 unique accepted IDs, 41 successes and
  2 expected terminal failures, 51 lease attempts, zero lost/unfinished IDs and
  zero duplicate accepted publications. Exact kernel counts are not inferred.
- Live observability: 139 CPU jobs, actual new series/scrapes, 55 accepted panel
  queries across nine dashboards, and separately retained real GPU/generation
  telemetry. Promtool passes seven CPU alert categories on observed-source
  virtual-time fixtures; the actual GPU trace remains below its pressure threshold.
- All 19 figure topics are rendered with input hashes. Logical fleet runs cover
  3/10/100 descriptors and four policies; service/resource outcomes are explicitly
  simulated. Seven flow diagrams cover 14 topics, and offline docs checks pass.

Evidence and precise limits are indexed in [remaining-requirements.md](remaining-requirements.md),
[capabilities.md](capabilities.md), [engineering-report.md](engineering-report.md),
[cpu-experiments.md](cpu-experiments.md), [fault-experiments.md](fault-experiments.md)
and [observability.md](observability.md). These runs preserve their separate
executed-source hashes; they are not relabeled as a later release commit.

The mandatory Kubernetes/GPU fallback is satisfied: current CPU Kubernetes,
validated GPU manifests and real Amarel GPU control/worker execution remain
separate and accurately labeled. The verified-key hybrid authentication probe
failed; the original brief permits the executed in-allocation fallback. Actual
GPU Kubernetes is still conditionally blocked by the
[Amarel policy/prerequisite check](amarel-kubernetes.md). It is not a core delivery
stop or authorization to bypass HPC restrictions. The complete qualification
receipt is in `benchmarks/results/validation/release-qualification-v1.json`.
All 14 owned Slurm allocations are finished (0.55417 allocated GPU-hours including
failed diagnostics); no inference jobs, containers or forwards remain running.
The dedicated authenticated SSH connection is preserved; local model storage and
environments remain available. Private live ownership stays outside Git.

## Original prerelease execution record (2026-12-06; historical)

Started from an empty Windows directory. Created the repository under verified
RaghulKS ownership and a dedicated independently authenticated SSH connection.
All commits use RaghulKS as author/committer, without co-author trailers.

- Full CPU suite: 86 passed, zero failed/skipped, 30.02 seconds. Lint, formatting,
  mypy with untyped bodies and generated-protocol consistency passed.
- Actual local service: 600/600 requests in the final reader-concurrency experiment.
  Owned worker termination detected in 2.39 seconds; result recovered on attempt 2
  in 15.29 seconds. This interrupted model loading, not a long GPU kernel.
- Kubernetes 1.34: ten jobs, observed active lease before forced pod deletion, one
  measured retry, scaling to three workers, persistent control restart, worker
  restart and fresh cold inference. Default-window smoke passed separately. The
  controlled retry test uses a 1000 ms batch window, not the default 5 ms.
- Actual A100 40GB: ONNX FP32/FP16 numerical checks, observed CUDA kernel events,
  batch sizes 1/8/32/128, dynamic batching, raw latency samples and NVML telemetry.
- Actual vLLM 0.34/Qwen2.5-0.5B FP16: sync/async generation, real gRPC/queue worker
  publication, 72/72 streaming requests across concurrency 1/4/8, raw SSE chunks,
  token usage, TTFT and device-memory samples. Startup 143.58 seconds.
- Live Prometheus/Grafana: real service jobs, both scrape targets, nine dashboards,
  datasource queries and all nine measured quantization gauge values checked.
- No known CPU/dev dependency vulnerabilities at audit time. CI history secret
  scanning passed. Public evidence was checked against configured secrets and
  private identifiers. Native parsers remain within a trusted-operator boundary.
- All seven tracked GPU allocations finished; total 0.32778 allocated GPU-hours,
  including failed startups, the rejected ECC device and cancelled diagnostics.
  Owned vLLM groups stopped. Local service experiments stopped. Compose stopped;
  Kubernetes workers/control scaled to zero, with project storage preserved. The
  owned kind node and dedicated SSH master are stopped; other projects are untouched.

## Negative results and fixes

Windows INT8 variants grew and failed the 0.05 numerical fidelity gate; admission
now rejects them. Linux CPU outcomes can differ. Default TF32 failed the strict
CUDA FP32 budget; explicit use_tf32=0 passed without loosening that budget. FP16
conversion needed ORT's built-in graph sort. One allocated device reported an
uncorrectable ECC error; its job was stopped and that node excluded from retries.

Transformers 5.22.2 eagerly scanned network-filesystem metadata. A pinned upstream
lazy import backport, preserving remaining mapping callers, resolved startup.
Initial harness errors (GPU distribution name, venv symlink resolution and CUDA
preloading) were fixed with regression coverage. Raw negative reports remain.

## Delivery status

The original prerelease was reopened for the full acceptance pass. That work is
now recorded in the validated core scope above.
The statements below describe the original prerelease boundary, not the current
project's completion. The live acceptance ledger is [remaining-requirements.md](remaining-requirements.md).
New work includes real CPU scaling/policy/locality/overload and constrained-memory
runs, controlled service faults, optional replicated PostgreSQL/two-controller HA,
registry lifecycle/input references, and tracked Amarel multi-GPU/GPTQ comparisons.
GPU Kubernetes on Amarel has now failed its executed networking/policy prerequisite
check; no successful GPU pod execution is claimed. See the current reconciliation above.

At the original release boundary, core implementation and single-GPU/CPU/Kubernetes demonstrations were complete for
the v0.1.0-rc.1 development prerelease. The release tag identifies its exact source;
GitHub release metadata records that publication. Its historical scope did not
include multi-GPU, GPU Kubernetes, quantized-vLLM, embedded-edge, replicated
failover or sustained availability. Later extensions are recorded above;
publishing that prerelease did not complete the current mission.
See capabilities.md, engineering-report.md and benchmarks/results for exact scope.
