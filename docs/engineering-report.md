# Engineering report

This report records executed evidence, including negative findings. Final GPU and
live monitoring sections will be reconciled after their tracked runs finish.

## Durable execution

Concurrent claims serialize under SQLite transactions. Unit tests cover bounded
slots/memory, request idempotency, cancellation, restart persistence, stale worker
sessions/generations and retry/deadline exhaustion. Real gRPC integration executes
inference and verifies authentication. An independent review identified and fixed
event-loop blocking, timeout reuse, transient-error misclassification, auth
fail-open behavior, metric-cursor races and CUDA/NVML identity assumptions.

## Process and Kubernetes failures

Initial local worker-kill experiment detected failure in2.04s and recovered in15.61s
on attempt2. The interrupted job was loading its model. Initial isolated Kubernetes
run completed10 jobs;5 retried after actual worker-pod deletion. Scaling to3 workers,
control-plane restart, retained results and fresh cold inference passed. Raw result
files retain timestamps, source provenance and actual retry generations.

## Performance interpretation

Tiny numerical models spend much of their service time in HTTP, gRPC and durable
state transitions. Batching benefits cannot be inferred from kernel arithmetic
alone. Actual worker histograms and end-to-end measurements must be examined
together. Closed-loop request latency excludes client semaphore wait; open-loop
latency includes waiting from offered arrival. Short-run P99 estimates remain weak.

Scheduler comparison uses explicit virtual service assumptions on3 logical worker
descriptors. Actual scheduling-call time is measured; its virtual completion time
does not prove physical accelerator throughput or fleet scale.

## Model compression

The same Iris MLP is evaluated in FP32, dynamicINT8 and staticINT8, with separate
training/calibration/test samples. INT8 maximum probability errors exceed the
configured0.05 gate in the observed CPU run; artifacts also grow at this tiny size.
These failures are retained. Golden-output gates in generated manifests recompute
held-out inference at admission and reject failing versions. Linux CPU instruction
sets can produce different INT8 drift; CI tests the gate against measured error
instead of hardcoding a Windows-specific failure outcome.

## Scaling path

Workers can be added independently, but all claims currently share one database
writer. A production scale-out design needs PostgreSQL row locking/lease ownership,
replicated object storage, controller leadership, stronger role isolation,
workload-specific SLOs and sustained fault/load evidence. None is implied by the
current development deployment.
