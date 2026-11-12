# Core correctness and security review

What this change does: InferGrid admits inference jobs into a durable queue,
assigns fenced leases to independent workers and publishes results after runtime
execution. This review traced API, gRPC, queue transactions, runtime supervision,
inventory, authentication and metrics at modest single-control-plane scale.

Initial review status: fixes pending in the implementation workstream. This is
an observed defect record, not a claim that the final tree still contains them.
Recheck implementation and regression results before release.

## Must fix

1. **Configured token files can disable authentication** (`security.service_token`,
   `api.authenticate`, `transport.ControlPlane.call`).
   - What this is: Service requests compare a supplied bearer token to configured credentials.
   - Problem: An empty configured token file returns an empty string, causing both
     authentication callers to skip their check. Truncation during rotation can expose the API.
   - Fix: Raise on configured-but-empty credentials and fail closed; preserve no-token
     loopback development only when neither credential setting exists.
   - If skipped: A network-bound service can accept unauthenticated requests.

2. **CUDA ordinals are treated as NVML device indices** (`inventory.discover`).
   - What this is: Worker registration reports allocated GPU identity and available memory.
   - Problem: Numeric `CUDA_VISIBLE_DEVICES` is passed directly to NVML index lookup.
     SLURM can map physical `/dev/nvidia1` to visible ordinal zero inside a job.
   - Fix: Resolve the visible CUDA device to its UUID through the CUDA driver, then
     query only that UUID in NVML. Add a remapping regression test.
   - If skipped: Memory scheduling and ownership fencing can use the wrong device,
     or an otherwise valid allocation cannot register.
   - Evidence: [SLURM GPU management](https://slurm.schedmd.com/gres.html),
     [NVML device identity](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html).

3. **Blocking queue calls run on the gRPC event loop** (`transport.ControlPlane.call`).
   - What this is: Async gRPC RPCs invoke SQLite transactions.
   - Problem: A concurrent API transaction can make SQLite wait up to ten seconds,
     blocking all heartbeats on the same event loop. The default heartbeat expiry is ten seconds.
   - Fix: Run store/validation closures through `asyncio.to_thread`.
   - If skipped: Queue contention can create false worker failures and retries.

4. **Transient runtime errors lose their retry classification** (`runtime_process.receive`,
   `worker.execute`).
   - What this is: A child process reports inference errors to its supervising worker.
   - Problem: Every child error becomes `ValueError`, which the worker marks permanently
     nonretryable. A transient allocation failure therefore fails a job immediately.
   - Fix: Preserve exception categories or use a dedicated runtime failure type;
     test transient failure followed by a successful retry.
   - If skipped: Recovery promises do not hold for runtime allocation failures.

## Should fix

5. **The first lease fixes every later runtime execution budget** (`RuntimeProcess.__init__`,
   `worker.enter_runtime`).
   - What this is: A cached model process is reused across jobs.
   - Problem: The first job's remaining time becomes a permanent process timeout.
     A short initial request can cause unrelated later long requests to time out early.
   - Fix: Separate process startup timeout from per-execution job deadlines. Bound
     waiting for the runtime model lock by the current request deadline too.
   - If skipped: Valid later jobs fail according to an earlier request's budget.

6. **Metrics replay can double-count under concurrent scraping** (`metrics.EventMetrics.update`).
   - What this is: Recovery and HTTP scraping consume durable events into metric counters.
   - Problem: Both can read and advance the same cursor without synchronization.
     Each update also reads the whole event history every half-second.
   - Fix: Lock event consumption and fetch only events after the saved sequence.
     Define startup replay semantics explicitly to avoid synthetic scrape spikes.
   - If skipped: Counters and histogram samples can be duplicated, and overhead grows with history.

7. **TLS configuration does not encrypt the worker metric exporter** (`worker.expose_metrics`,
   `cli.main`).
   - What this is: Worker metrics use the Prometheus HTTP exporter on port 9101.
   - Problem: Generic bind validation accepts TLS configuration, but this exporter
     starts plaintext without authentication or TLS arguments.
   - Fix: Require explicit private insecure mode for nonloopback exporter binds,
     or configure actual exporter TLS. Keep this port inside the deployment network.
   - If skipped: An operator can accidentally expose plaintext telemetry while expecting TLS.

8. **Idempotency depends on JSON member order** (`store.submit`).
   - What this is: Repeated requests with one idempotency key compare request fingerprints.
   - Problem: Nested dictionaries serialize in insertion order, so equivalent JSON
     objects with reordered keys can conflict.
   - Fix: Canonicalize object keys before hashing and test reordered nested payloads.
   - If skipped: Safe client retries can receive an unexpected conflict response.

Verdict at initial review: fix findings 1–4 before release; verify regression evidence
for all addressed findings. Review did not claim live GPU execution or production scale.

## Deployment checks

- CPU Docker image build succeeded as `infergrid:dev` using Python 3.12.16 and the
  checked-in lock. Image manifest was
  `sha256:70911348734bc8e2f690cb6e987f40743b2e7a2139ebfcae85e74d0decbeff22`.
  This image predates subsequent core fixes and must be rebuilt before final testing.
- Four public deployment image tags were registry-verified.
- CPU and GPU Kustomize rendering and Docker Compose configuration parsing passed.
- Nine deployment safety/SLURM ownership tests passed; Ruff passed for those files.
- The independent isolated `infergrid` kind cluster was created successfully with
  Kubernetes v1.34.0. Its kubeconfig and ownership metadata remain under `.local/`.
  Cluster creation alone does not validate InferGrid deployment or inference.
- Six authentication/device-identity regression tests passed after implementation
  fixes, including an empty token-file rotation and a remapped visible CUDA ordinal.
- Two network-disabled temporary containers passed CLI startup and NumPy reference
  artifact generation. Both containers were automatically removed after execution.

Not checked in this initial review: GPU driver execution, actual distributed
network partitions, sustained production load, and a hostile-native-model sandbox.
