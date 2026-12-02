# Progress

## Executed on 2026-12-06 (America/New_York)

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

Core implementation and single-GPU/CPU/Kubernetes demonstrations are complete for
the v0.1.0-rc.1 development prerelease. The release tag identifies its exact source;
GitHub release metadata records publication. No multi-GPU, GPU Kubernetes, quantized-vLLM,
embedded-edge, production failover or sustained-availability claim is made.
See capabilities.md, engineering-report.md and benchmarks/results for exact scope.
