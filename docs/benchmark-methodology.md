# Measurement method

`infergrid benchmark --config CONFIG --output DIRECTORY` sends actual HTTP
inference jobs. Fixed-concurrency latency starts after the client semaphore;
open-loop latency includes client waiting from its offered arrival. Throughput is
successful completions divided by wall time. Failed requests remain in raw JSONL
and count toward error rate, not successful latency percentiles. Warmup is excluded.

Each run retains configuration, timestamp, Git SHA/dirty flag, Python/runtime
versions, raw request times and summary percentiles. P99 with fewer than 1000
successful observations is explicitly marked uncertain. End-to-end durations
include admission, queueing, execution and publication; overlapping subintervals
are not added as an exact latency decomposition.

Local reference runs compare batch caps and concurrency using real worker
processes, with actual per-worker batch histograms. GPU runtime experiments record
allocation-visible hardware, CPU/CUDA numerical comparisons, ORT kernel-provider
profiles, raw synchronous host-output timings and sampled NVML totals. These are
separate from HTTP service benchmarks. SSE reports first-content TTFT and chunk
arrival intervals; coalesced chunks are not exact token timings.

Quantization compares the same architecture and disjoint training, calibration
and held-out splits. Tiny models can get larger/slower after INT8. Failed fidelity
gates remain failures. Scheduler virtual-fleet experiments are explicitly labeled
simulation and never count logical descriptors as physical accelerators.
