# Extension review and verification

A separate automated review pass inspected transactional queue changes, safe input
references, correlation/idempotency behavior, runtime child cleanup, batch row
bounds, generation metrics and exact-owned Slurm/checker operations. It reproduced
two placement defects before the source was committed:

- A deprecated model could be retried after an in-flight lease expired. Acquisition
  now checks lifecycle state before issuing another lease; the regression retains
  generation one and reaches a bounded failed outcome.
- Live free-memory checks could indefinitely block an idle tensor model switch.
  They now credit only the single evictable cached tensor model estimate. Active
  reservations and external vLLM server memory receive no eviction credit.

The same review identified reference inference being mislabeled as CUDA. Admission
and placement now require CPU for that runtime; GPU workers omit it. A typed
runtime/precision matrix prevents capabilities leaking between backend types.

Actual local Kubernetes scaling exposed slow cold gRPC DNS setup. Diagnostics
measured roughly three seconds for the short-name connection and milliseconds for
RPC processing. Connection readiness now has a separate bounded 15-second budget;
registration retains its five-second RPC deadline. Shutdown intent persists across
connection retries. Focused tests verify ordering and no restart after shutdown.

The retained [complete local test receipt](../benchmarks/results/validation/current-tests.json)
records 164 passed, zero failed and zero skipped, including seven real PostgreSQL
container tests. Lint, formatting, typing, protocol generation and offline docs
checks are separate gates. CPU dependency audit records zero known vulnerabilities;
the GPU setuptools packaging exception remains disclosed in [security](security.md).
Public source/evidence, including archive members, received a separate privacy pass.

Physical multi-GPU execution and the current CPU Kubernetes regression subsequently
passed with their own retained source/digests. This does not certify production
availability. Actual GPU Kubernetes remains conditional and policy-blocked under
the original brief's permitted fallback. [Remote CI](https://github.com/RaghulKS/InferGrid/actions/runs/47744621096) also passed
all 164 tests and actual CPU Kubernetes on the qualified core. Release artifacts
retain their hashes and independent clean-install checks.
