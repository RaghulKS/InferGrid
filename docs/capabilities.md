# Capability evidence matrix

| Capability | Implementation | Executed evidence | Limit |
|---|---|---|---|
| Durable queue, lifecycle, idempotency | Implemented | CPU tests + process restart | Single local-disk controller |
| Real gRPC independent workers | Implemented | CPU integration + real processes | No public unauthenticated bind |
| Fencing, cancellation, retries | Implemented | Unit + worker kill + pod retry | At-least-once execution |
| GPU-aware constraints/reservations | Implemented and single-GPU validated | Actual CUDA worker/gRPC job + CPU reservation invariants | No physical fleet-scale claim |
| ONNX inference, safe artifacts | Implemented and hardware validated | Real CPU + A100 FP32/FP16, CUDA kernel trace | One compact tensor workload |
| Dynamic microbatching | Implemented and hardware validated | Actual CUDA batch 1/8 comparison + association/cancellation tests | Runtime-only GPU timings |
| ONNX INT8 workflows/evaluation | Implemented and CPU validated | Real held-out measurements + admission gates | Windows variants fail fidelity budget |
| vLLM sync/async/SSE adapter | Implemented and hardware validated | 72 streams + real gRPC worker result on A100 | Small model, single GPU, no quality benchmark |
| Kubernetes CPU workers | Implemented and locally validated | 10 jobs, observed active pod deletion/retry, scaling/restart | Controlled 1000 ms fault window |
| Kubernetes GPU profile | Implemented | Kustomize render | No GPU-enabled Kubernetes cluster |
| SLURM isolation/ownership | Implemented and hardware validated | Seven exactly tracked allocations, all finished | 0.32778 GPU-hours including failures |
| Accelerator inventory | Implemented and hardware validated | CUDA-visible UUID/NVML A100 telemetry | No MIG/topology validation |
| Prometheus/Grafana | Implemented and live validated | Both scrapes, 9 dashboards, real samples and measured quantization exports | GPU metrics remain separate from local CPU stack |
| Scheduler policy comparison | Implemented | Explicit logical simulation | Not a physical fleet benchmark |
| CI/security | Implemented | Full CPU/Kubernetes CI, dependency/history scans | Latest evidence commit checked before release |
| Multi-GPU, pruning, quantized-vLLM | Not validated | None | No results claimed |
| Embedded-edge/custom hardware | Not implemented | None | No hardware claims |
