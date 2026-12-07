# InferGrid delivery status and original prerelease record

[Repository](https://github.com/RaghulKS/InferGrid) ·
[Core release](https://github.com/RaghulKS/InferGrid/releases/tag/v1.0.0) ·
[Capability matrix](capabilities.md) · [Measured report](engineering-report.md)

## Current status

The published `v0.1.0-rc.1` tag remains a historical source boundary. Subsequent
working-tree evidence now includes real CPU scaling/policy/locality/overload and
constrained-container runs, 17 controlled CPU service faults, actual GPTQ/FP16
comparison, allocated GPU worker OOM recovery, optional synchronous PostgreSQL/
two-controller failover, durable registry lifecycle and safe input metadata, live
new metrics/dashboard queries, and all 19 rendered figure topics. See the
[current acceptance overlay](remaining-requirements.md) and [progress](progress.md).

Physical multi-GPU execution has also passed on two distinct A100-PCIE-40GB
devices: 128 jobs at each worker count, observed overlap, per-device CUDA evidence
and a 1e-4 CPU correctness gate. Two workers were slower here (57.61 to 18.90 RPS).
Current CPU Kubernetes active recovery/scaling/persistent restart passed.

**The v1.0.0 core scope is qualified.** The original brief's mandatory
fallback is satisfied: real CPU Kubernetes, GPU manifests and Amarel distributed
GPU execution. A verified-key hybrid authentication probe failed; the separately
executed in-allocation controller/workers are the documented permitted alternative,
not an integrated cross-network hybrid claim. Actual GPU Kubernetes remains a
conditional policy-blocked extension and does not prevent core delivery.
Current committed core/tooling passed
164 local tests with zero skips, lint/format/type checks and a separate privacy
review; the CPU dependency audit is clean. [GitHub CI](https://github.com/RaghulKS/InferGrid/actions/runs/47744621096)
passed the full Linux suite, actual Kubernetes inference/recovery, packaging,
alerts, dependency checks and complete history scan. Distribution checks and
exact source/digests are retained in `benchmarks/results/validation/`.

Current resource ownership is tracked privately. Do not interpret the original
seven-allocation count, GPU-hours or stopped-resource statements below as the
live state of follow-up work. Independent recorded source snapshots and their
limits remain intact; subsequent fixes do not upgrade old execution provenance.

## Original prerelease: implemented and validated

- FastAPI admission, immutable versioned registry, local-disk SQLite WAL queue,
  typed gRPC workers, transactional placement/reservations and fenced publication.
- Priority/aging, FIFO/load/memory/locality policies, bounded retries/deadlines,
  cancellation revocations, graceful drain, heartbeat/lease recovery and owned
  runtime-process supervision. At-least-once execution, not exactly-once execution.
- Safe reference/ONNX inference, numerical admission gates, dynamic tensor batching,
  CPU INT8 workflows and held-out Iris evaluation. Failed variants stay failed.
- Actual A100 40GB ONNX FP32/FP16, observed CUDA provider events and real microbatch
  experiments. Strict FP32 maximum error about 2e-7; FP16 about 0.0045.
- Actual vLLM/Qwen2.5-0.5B FP16 sync/async/SSE generation and a real InferGrid gRPC
  worker result. 72/72 measured streams succeeded, with 88.67/315.05/625.30 output
  tokens/s at concurrency 1/4/8. These are short, model-specific runtime experiments.
- Local Kubernetes CPU deployment, observed active-job pod deletion/retry, scaling,
  persistent restart and cold inference. GPU profiles rendered, not GPU-pod validated.
- Live Prometheus/Grafana scraping, nine dashboards, real job samples and actual
  quantization report values. CPU/Kubernetes and SLURM GPU demonstrations are separate.
- 86 CPU tests passed with zero skips/failures. Clean wheel installation executed
  real inference and recovery. Lint, format, mypy and reproducible proto checks passed.

## Original prerelease evidence

- `benchmarks/results/read-concurrency/`: actual HTTP requests, latency samples,
  recovery events and real worker batch histograms; 600/600 requests succeeded.
- `benchmarks/results/cpu/`: FP32/INT8 accuracy, raw timings, artifact sizes and gates.
- `benchmarks/results/gpu/`: CUDA profile, FP32/FP16 timings, actual batch sizes,
  NVML samples, 72 raw vLLM streams, pinned model revision and exact environments.
- `benchmarks/results/kubernetes/`: default smoke and controlled active-retry run,
  actual image digests, lease generations and persistent-restart results.
- `benchmarks/results/observability/`: live scrape/dashboard and source-value checks.
- `benchmarks/results/validation/`: test/install/license/dependency audit summaries.
- `benchmarks/figures/`: standard Matplotlib figures from retained measured data.

Each source SHA/dirty marker and image digest is preserved as observed; later fixes
do not rewrite historical measurements. Scheduling fleet comparisons are labeled
logical simulation. Short runs do not establish production SLOs or physical fleet scale.

## Original prerelease security and isolation

All commits use RaghulKS exclusively as author and committer, without co-authors.
The repository contains no authentication input, private SSH sockets or university
node/account details. Recorded CPU dependency/history scans passed. The GPU audit
retains two medium/low setuptools packaging advisories constrained by upstream;
their affected macOS/Windows paths were not used in the Linux run. See security.md.

Seven tracked allocations are finished, totaling 0.32778 allocated GPU-hours including
failed diagnostics. Only InferGrid-owned jobs/processes were managed. Its SSH master,
Compose services, local experiment processes and kind node are stopped. Project
environments, storage and reproducibility artifacts are preserved. Local kind can
be resumed with `docker start infergrid-control-plane`; its kubeconfig is ignored
under `.local/`. Other projects and shared services were not stopped or modified.

## Original prerelease limits and reproduction

The original delivery was a development prerelease with one owning control plane and local durable
disk. No multi-GPU, GPU Kubernetes, quantized-vLLM, embedded-edge, long-term uptime,
replicated control plane or multi-tenant isolation claim was made for that tag. vLLM validation
uses the recorded Transformers metadata-import backport. Full limits are in
limitations.md; installation and experiment commands are in reproduction.md.

No model binaries or private datasets are shipped. Project source is MIT; Qwen's
Apache-2.0 and Iris's CC-BY-4.0 provenance remain separate. Subscription usage totals
are unavailable; GPU accounting is measured allocation time, not a billing estimate.
