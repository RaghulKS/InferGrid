# GPU evidence audit

No critical issue was found in the collected evidence or its scoped interpretation.
This read-only audit inspected raw artifacts and current producing code; no GPU
experiment or remote command was repeated.

## Checked

- `benchmarks/results/gpu/onnx.json`: A100-PCIE-40GB, ORT GPU 1.32.0,
  `use_tf32=0`, FP32 error 2.04e-7 within 1e-4 and FP16 error 0.00450 within 0.02.
  Both report held-out accuracy 0.90. Four batch sizes retain 1000 timings each;
  reported percentiles and throughput recompute from those timings.
- `cuda-profile.json` matches 10 CUDA-provider and one CPU-provider node events.
  CUDA events include actual Gemm/Softmax operations and data movement; this proves
  real GPU inference, not an exclusively GPU graph or ten distinct compute kernels.
- Dynamic microbatch runs each retain 1000 requests and correct actual batch counts.
  Aggregate throughput is `achieved_requests_per_second`: 4525.7 versus 17345.6.
  Their `rows_per_second` is reciprocal mean request latency, not aggregate throughput
  under concurrency 32. Short repeated-Iris runs do not establish general speedups.
- `vllm.json`: pinned Qwen revision, vLLM 0.34.0/torch 2.14.0/Transformers 5.22.2,
  24 successful streams at each concurrency 1/4/8, 1536 output tokens per setting.
  Raw usage totals, elapsed throughput, TTFT and ordered chunk times are consistent.
  A real queue/gRPC/worker smoke persisted its final result on attempt/generation 1.
  Owned server cleanup is recorded. SSE chunk intervals remain token-latency estimates.
- The Transformers import backport uses a pinned upstream revision, extracts three
  import helpers, preserves old mapping callers through a lazy Mapping, verifies
  target version and records before/after hashes. The separate backport record is
  part of runtime provenance; an unmodified 5.22.2 install is not the tested stack.
- Public GPU artifacts scanned without matches for private usernames/cluster paths,
  device UUIDs or bearer/Hugging Face/GitHub tokens. Environment manifests retain
  package versions; logs and ownership state remain private.
- Allocation records sum to 0.3277778 GPU-hours including failures/cancellations;
  all seven tracked allocations are terminal. This audit verifies arithmetic, not
  scheduler accounting independently of the collected record.

## Limits

One GPU and tiny Iris/authored-prompt workloads were tested. Runtime benchmarks,
distributed vLLM smoke and CPU Kubernetes evidence are distinct demonstrations.
There is no GPU Kubernetes, multi-GPU, sustained-availability or model-quality
benchmark claim. Hardware memory samples are allocated-device totals. Earlier
TF32 rejection, ECC rejection and startup failures remain visible as negative evidence.
Final README/capability/progress reconciliation and release CI belong to integration.
