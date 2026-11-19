# Capability evidence matrix

| Capability | Implementation | Executed evidence | Limit |
|---|---|---|---|
| Durable queue, lifecycle, idempotency | Implemented | CPU tests + process restart | Single local-disk controller |
| Real gRPC independent workers | Implemented | CPU integration + real processes | No public unauthenticated bind |
| Fencing, cancellation, retries | Implemented | Unit + worker kill + pod retry | At-least-once execution |
| GPU-aware constraints/reservations | Implemented | CPU invariants + logical simulation | Full GPU worker experiment pending |
| ONNX inference, safe artifacts | Implemented | Real CPU runtime/validation tests | CUDA experiment pending |
| Dynamic microbatching | Implemented | CPU tests and runtime measurements | Model/provider-compatible requests only |
| ONNX INT8 workflows/evaluation | Implemented | Real held-out CPU measurements | Observed variants fail fidelity gate |
| vLLM sync/async/SSE adapter | Implemented | Protocol tests | Real GPU run pending |
| Kubernetes CPU workers | Implemented |10 jobs, actual pod deletion/scaling/restart | Final-source rerun pending |
| Kubernetes GPU profile | Implemented | Kustomize render | No GPU-enabled Kubernetes cluster |
| SLURM isolation/ownership | Implemented | One tracked A100 allocation | No account-wide management |
| Accelerator inventory | Implemented | CUDA13/A100 preflight | Not yet a throughput measurement |
| Prometheus/Grafana | Implemented | Metrics tests + provisioning | Live scrape verification running |
| Scheduler policy comparison | Implemented | Explicit logical simulation | Not a physical fleet benchmark |
| CI/security | Implemented | CPU dependency audit and history scan | Final CI pending |
| Multi-GPU, pruning, quantized-vLLM | Not validated | None | No results claimed |
| Embedded-edge/custom hardware | Not implemented | None | No hardware claims |
