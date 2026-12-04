# Real CPU experiments

`scripts/cpu_experiments.py` runs actual trained ONNX classifiers through separate
FastAPI admission, gRPC worker, and supervised runtime processes. The evaluation
pipeline trains two configurations, validates their immutable manifests, measures
real held-out predictions, rejects an incorrect numerical gate, registers approved
models, executes service requests and preserves reports. It uses no simulated
inference delays.

## Reproduction

```powershell
uv sync --locked --extra evaluation
uv run python scripts/cpu_experiments.py --config configs/benchmarks/cpu-service.json --output benchmarks/results/cpu-service/new-run
uv run python scripts/cpu_experiments.py --config configs/benchmarks/cpu-overload-baseline.json --output benchmarks/results/cpu-service/new-low-load
uv run python scripts/cpu_experiments.py --analyze benchmarks/results/cpu-service/new-run
uv run --with matplotlib python scripts/cpu_experiments.py --plot benchmarks/results/cpu-service
```

Use an empty output directory. The runner refuses to overwrite evidence. Configure
request count, concurrency, repetitions, worker counts, policies, arrival rates,
seed, ORT threads, and selected experiment sections in JSON. The `edge_only` option
runs one service configuration through the same validation/evaluation pipeline.

For an actual CPU- and memory-constrained Linux deployment, build the documented
CPU image and run the separate profile:

```powershell
docker build -f deploy/docker/Dockerfile -t infergrid:local .
docker compose -f configs/benchmarks/cpu-edge.compose.yaml run --rm --no-deps --name infergrid-cpu-edge-validation cpu-edge
```

The profile permits loopback only, limits the entire evaluation/control/worker
container to one CPU and 512 MiB memory, limits processes, mounts code read-only,
drops capabilities, and uses the image's unprivileged user. Its default output is
`benchmarks/results/cpu-service/edge`; use a new output argument for another run.
This is CPU-constrained infrastructure, with no embedded-device claim.

## Workload and measurement

- Public Iris data, stratified 120/30 training/test split, seed 42; a content digest
  and held-out split digest identify the exact data in `dataset.json`.
- Two real `MLPClassifier` models with hidden widths 32 and 64, exported to ONNX
  FP32 and checked against their held-out probability outputs with a 0.001 maximum
  absolute-error gate. Manifests pin bytes, dimensions, version, license and data
  provenance. An all-zero probability golden output intentionally fails validation.
- One ORT execution thread, one active request per worker, batch size one and no
  batch window. This isolates the service/cache/placement workload. Model changes
  incur actual subprocess/runtime initialization.
- Scaling uses 1/2/3 independent CPU workers. Policy and locality runs use two
  actual workers and alternating model requests. Four successful warmup requests
  precede each measurement window; warmup timings are kept separately or exported
  from the durable job timestamps.
- Fixed-concurrency and offered-rate loads have bounded client concurrency.
  Offered-rate request latency includes client semaphore delay; `client_queue_s`
  distinguishes that delay. Fixed-concurrency latency begins when the HTTP request
  can start. Configured arrival rates and completed throughput are distinct.
- Every completed result is checked against the public model's held-out output.
  Raw requests, placement decisions, queue times, job attempts, sampled queue/RSS/
  CPU counters, scrape output and runtime versions accompany each run.

The source at launch was a dirty development tree. `source-manifest.json` hashes
the exact frozen control/worker/runtime source, `source-snapshot.zip` retains those
Python files, and the runner's hash is recorded. Services run against that frozen
source instead of importing concurrently changing project code. Do not relabel
these experiments as a later final commit's execution.

## Executed evidence

The complete suite's final measurements are recorded under
`benchmarks/results/cpu-service/run-1`. `suite.json`, each scenario's `summary.json`
and `execution.json`, and derived `analysis.json` are the numerical source of truth.
The suite includes repeated scaling and four-policy comparisons, repeated
two-model locality runs, and a bounded queue overload sweep with successful
post-overload inference. The separate `low-load` run supplies a one-request-per-
second healthy point.

The main suite executed **21 scenarios / 624 measured offers**: **556 successful
verified results**, **68 expected admission rejections**, and **zero execution
failures or timeouts**. All three overload scenarios subsequently completed a
verified recovery request. Both model configurations achieved 30/30 held-out
classification accuracy in this small public split; this is not a broader quality
claim.

| CPU workers | Successful RPS, repetition 0 / 1 | P95 seconds, repetition 0 / 1 |
| --- | --- | --- |
| 1 | 3.562 / 6.988 | 5.632 / 2.611 |
| 2 | 4.956 / 6.774 | 4.645 / 3.113 |
| 3 | 2.899 / 6.421 | 9.013 / 2.742 |

| Policy, actual mixed-model workload | Successful RPS, repetition 0 / 1 | P95 queue seconds, repetition 0 / 1 |
| --- | --- | --- |
| FIFO | 0.626 / 0.535 | 15.740 / 19.261 |
| Least-loaded | 0.614 / 0.314 | 19.069 / 43.525 |
| Best-fit | 0.465 / 0.698 | 28.025 / 21.471 |
| Locality | 0.301 / 0.505 | 40.245 / 26.357 |

| Configured offers/s | Measured offers/s | Successful / offered | Rejected | Successful RPS |
| --- | --- | --- | --- | --- |
| 1, separate baseline | 1.066 | 16/16 | 0 | 1.044 |
| 5 | 5.073 | 48/48 | 0 | 4.890 |
| 50 | 42.532 | 13/48 | 35 | 6.922 |
| 300 | 62.550 | 15/48 | 33 | 7.386 |

The load generator did not sustain its configured 300 RPS. Figures use the actual
measured offer rate; these results establish saturation near the observed range,
not delivery of 300 requests/second to the service.

The constrained Docker `edge` run completed **32/32 measured requests**, with no
reported request failures, timeouts or rejections. Its actual cgroup limits were
`memory.max=536870912` and `cpu.max="100000 100000"`; `memory.peak=536875008`
records pressure at the configured limit. Measured throughput was **0.608 RPS**,
median latency **6.279 s**, P95 **8.718 s**. These include real service/storage
overhead under a shared-host constrained configuration. Direct ONNX evaluation
and service latency are separate measurements.

The `low-load` run completed **16/16** at a configured 1 RPS, with no rejections or
timeouts, measured successful throughput **1.044 RPS**, median **0.235 s** and
P95 **0.341 s**. Finite measurement-window boundaries explain achieved throughput
slightly exceeding the configured rate.

The final runner's separate Windows pipeline smoke completed **32/32 measured
requests** using the same CPU configuration. It has no Docker CPU/memory
restriction and is not additional constrained-hardware evidence. The final
exact-source process audit found zero remaining owned CPU-run processes; the
owned edge container was removed.

`main/attempt.json` records an aborted Windows restricted-sandbox setup attempt.
Its partial model evaluation is retained; it contains no completed service suite
and contributes no service results or performance comparisons.

## Interpretation and limits

These are shared-host measurements: other authorized InferGrid development,
Docker builds and some earlier CPU validation overlapped. Repetitions expose
variation; they do not establish causal scaling gains. Adding workers did not
produce a stable monotonic improvement. Mixed-model locality did not consistently
outperform FIFO or least-loaded placement. Preserve these negative results.

The scheduler's locality preference operates among currently eligible workers.
When a cached worker is busy, an available uncached worker may still receive the
job and incur a real model switch. Queue order, heartbeat-visible cache state,
process construction and filesystem/SQLite costs affect this small workload.
Observed placement/model-transition counts help explain outcomes; they do not
measure pure scheduler computation or GPU fragmentation.

The bounded queue admits at most two nonterminal jobs in overload runs, including
running work. Rejections are counted separately from failed/expired execution.
Every overload scenario is followed by a verified successful inference after the
load drains. Queue samples occur every 200 ms and can miss brief peaks. Process
RSS sums can double-count shared pages; cgroup memory is the constrained run's
allocation-level measurement.

Each point has 16–48 measurements, so P95/P99 estimates are uncertain. Error and
rejection rates, raw samples and maximum/mean latency remain visible. In older
closed-loop summaries, `offered_request_rate` describes the client task-creation
burst; use the configured open-loop rate for offered-load comparisons. The
current runner leaves that field unset for closed-loop runs.

The tiny models emphasize infrastructure overhead. No physical GPU, accelerator
fleet, long-term availability or production SLO is validated by these CPU runs.
Model-construction, first-use and warm runtime timings are not a complete latency
decomposition of the distributed service.

## Figures

Regenerate standard Matplotlib SVGs from retained data using the command above.
They cover worker scaling, policy comparison, model locality, runtime cold/warm
behavior, P50/P95/P99 versus offered load, rejection/timeout behavior and queue
waiting versus arrival rate. Both repetitions remain visible rather than being
presented as a precise confidence interval from two samples.

- [Worker scaling](../benchmarks/results/cpu-service/figures/cpu-worker-scaling.svg)
- [Policy comparison](../benchmarks/results/cpu-service/figures/cpu-policies.svg)
- [Model locality](../benchmarks/results/cpu-service/figures/cpu-locality.svg)
- [Cold and warm runtime](../benchmarks/results/cpu-service/figures/cpu-cold-warm.svg)
- [Actual offered load and outcomes](../benchmarks/results/cpu-service/figures/cpu-offered-load.svg)
- [Queue waiting and depth](../benchmarks/results/cpu-service/figures/cpu-overload-queue.svg)

Worker/control handles and runtime descendants are owned and cleaned explicitly.
Only matching InferGrid processes may be inspected or stopped; private databases,
logs, ownership manifests and working artifact copies stay under ignored
`.runtime` directories.
