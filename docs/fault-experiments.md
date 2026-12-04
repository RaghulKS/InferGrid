# Controlled service fault experiments

All **17 CPU cases passed** in the retained execution matrix. There were no lost
durable jobs or duplicate valid result publications; expected timeout and
permanent-load failures are separate terminal outcomes. Separately executed
allocated GPU OOM evidence now covers memory failure/recovery; GPU pod failure
remains open. These are short experiments, not production
reliability estimates.

`scripts/fault_experiments.py` exercises real FastAPI admission, typed gRPC,
durable SQLite queues and independent worker/runtime subprocesses on CPU. It
never substitutes a sleep for inference. Active-inference faults require an
already-warmed ONNX session and an observed increase in its exact runtime
subprocess's CPU time while the admitted job is running.

The generated model is an immutable, licensed identity MatMul chain, not a
trained task benchmark. Its expected output equals its input. It deliberately
provides enough real CPU work to interrupt execution; throughput on this model
does not describe production inference performance.

## Reproduce

Use a Linux Python 3.12 environment with the project's evaluation dependencies,
`psutil` and a working local loopback interface. All resources are owned by the
runner; it does not require Kubernetes, Docker, SSH or administrator privileges.

```bash
uv run --extra evaluation python scripts/fault_experiments.py \
  --runtime-root /tmp/infergrid-fault-suite-UNIQUE_RUN \
  --output benchmarks/results/faults
```

Use native Linux scratch storage for SQLite when running under WSL. Mounted
Windows storage produced unrelated startup/lease delays in a preliminary run.
The scratch directory must belong exclusively to this InferGrid run. Source is
copied into a run-specific snapshot; all service/worker subprocesses import that
copy. The report records each copied source digest. Tokens, logs, ownership
records, SQLite files and model bytes stay in the scratch directory, outside Git.

`--scenario NAME` runs one named case. A full run should be used for the final
matrix; targeted reruns retain the other scenario reports in the summary. Each
case also writes its own JSON. Failed assertions are
recorded and make the runner exit nonzero. The runner terminates only its own
`Popen` handles and identity-verified descendant PIDs, never process names or
account-wide jobs.

## Original mandatory matrix

| Original # | Scenario / implementation | Evidence boundary |
| --- | --- | --- |
| 1 | `worker_death` | Kill the actual warmed worker during CPU inference, observe lease expiry/retry, complete on replacement; check child cleanup. |
| 2 | `heartbeat_loss` | Selectively reject the owned proxy's real Heartbeat RPCs while a lease exists. Finish is also held unavailable so publication cannot race ahead of expiry; unrelated RPC paths remain connected. |
| 3 | `partition_rejoin` | Reject all worker RPCs at the owned proxy, wait for lease recovery, restore connectivity, and execute again. No machine network rules change. |
| 4 | `runtime_failure` | Kill only the exact active runtime subprocess and require a retry plus subsequent healthy inference. |
| 5 | `corrupt_artifact` | Submit actually corrupt bytes to model admission; require rejection and no deployable version. Durable registry rejection history depends on the registry lifecycle implementation. |
| 6 | `model_load_failure` | Register valid central bytes but give one worker an empty artifact root; require permanent bounded failure, then drain it and use a healthy worker. |
| 7 | `execution_timeout` | Give an already-warmed real MatMul job a short deadline; require bounded failure/expiry and subsequent healthy inference. |
| 8 | `duplicate_idempotency` | Sixteen concurrent identical-key submissions yield one durable ID and one accepted result; changed payload metadata conflicts. |
| 9 | `stale_publication` | A real typed-gRPC owner computes genuine reference output, holds publication across lease expiry/reassignment, then receives `FAILED_PRECONDITION` for old Finish. |
| 10 | `control_restart` | Kill/restart the exact controller with queued and active work on the same durable DB. This is restart recovery, not HA failover. |
| 11 | Worker pod deleted | Existing actual CPU Kubernetes evidence: `benchmarks/results/kubernetes/active-recovery.json`. This process runner does not create/delete pods. GPU pod recovery remains separate. |
| 12 | `busy_drain` | Drain an active worker, preserve its inflight result, and require a different worker to execute new work. |
| 13 | GPU memory pressure | Separate actual allocated A100 worker evidence: `benchmarks/results/gpu/worker-oom/gpu-worker-oom.json`; real CUDA kernel evidence, oversized allocation failure, two bounded attempts, then healthy ONNX inference and no lost jobs. No GPU hardware-loss or Kubernetes claim. |
| 14 | `queue_overload` | Fill a four-job durable queue, observe eight HTTP 429 rejections, restore capacity and finish all accepted IDs. An arrival-rate saturation sweep is a separate benchmark. |
| 15 | `fleet_loss` | Kill two owned workers with admitted work, restore a new worker and verify every accepted ID reaches an expected terminal result. |

Additional CPU cases cover a write lock on the owned SQLite database, malformed
admission, unavailable CUDA-provider startup on a CPU-only host, and a separate
process deliberately hitting a 64 MiB address-space limit. The latter proves an
actual safe `MemoryError`; it does not claim inference-runtime or GPU OOM.

The actual timeout rerun observed a non-null execution start and 180 owned
runtime CPU samples, with 0.36 CPU-seconds consumed before expiry, then completed
healthy inference. The database lock exceeded SQLite's busy timeout: admission
returned HTTP 503 after 10.03 seconds; successful inference recovered by 11.70
seconds from injection. The busy drained worker exited with status 0 while the
other worker continued. The corrupt-artifact rejection event survived a control
restart.

## Measurement meaning

Each report retains exact accepted IDs, final states, attempts, event history,
small outputs or a full-output SHA-256/shape, raw readiness probes, independently
observed job states, fault/recovery timestamps and process cleanup. Large MatMul
outputs are checked against known identity-graph outputs before being summarized.
Source/runtime versions and the model SHA-256 accompany every scenario.
Exact installed package versions are also retained in
`benchmarks/results/faults/environment.json`. This dedicated environment resolved
the declared evaluation dependency ranges; it was not installed from the lock.
The final matrix combines explicit source snapshots from the full run and
targeted reruns. Each row retains its snapshot digest and run timestamp; it must
not be described as one unchanged-source release qualification run.

`lost_jobs` counts accepted IDs absent from final durable reads. Unfinished jobs
are reported separately. `accepted_result_publications` and duplicates count
durable `succeeded` events, not RPC retries. `extra_lease_attempts` counts retries;
it is explicitly not a measurement of repeated kernel executions. Exactly
counting all kernels would require additional runtime instrumentation.

Observed availability is successful independent `/readyz` HTTP probes divided by
all attempted probes over that scenario, including fault and recovery. Probe
timestamps and HTTP outcomes are retained. This sampled readiness ratio is not
time-weighted production availability or end-user success under arbitrary load.
Admissions, expected rejections, terminal successes/failures and retries have
their own counts and exact IDs. Detection/recovery timings describe this short
controlled experiment only.

Final pass/fail results are in `benchmarks/results/faults/summary.json`. The GPU
worker fault is linked with its digest as separate execution evidence. GPU pod
recovery remains open regardless of fixture tests, SLURM or CPU suite success.
