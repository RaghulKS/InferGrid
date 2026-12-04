# Observability

`GET /metrics` exposes actual Prometheus series and requires the service bearer
token. Detailed job IDs belong in logs/events rather than metric labels. Gauges
show current persisted job and worker counts; counters/histograms are process-local
and restart with the service. Prometheus handles counter resets; do not add raw
counter snapshots across restarts.

Compose provisions Prometheus scraping and nine Grafana dashboards at loopback
ports 9090 and 3000. Create `.local/control-token` and `.local/grafana-password`
before startup, then run:

```sh
docker compose -f deploy/docker/compose.yaml up --build -d
```

Workers use an internal network. The three loopback-published services also join
an access bridge so Docker Desktop can publish their loopback ports; worker gRPC
and metrics ports are never published on the host.

Grafana login is `admin` with the generated private password. Dashboard JSON is in
`deploy/monitoring/grafana/dashboards/`; provisioning is file-based and editable
source wins on restart. Panels show no data until their real series exists.
Quantization panels require benchmark metric export; missing hardware, artifact,
model-loading or batching telemetry must remain empty instead of invented values.
Worker metrics use port 9101 on the private deployment network. That exporter is
unauthenticated; do not publish it externally. Worker readiness uses a recent
successful control-plane heartbeat rather than process existence alone.

The optional benchmark overlay publishes actual saved evaluation results:

```sh
docker compose -f deploy/docker/compose.yaml -f deploy/docker/compose.benchmarks.yaml up --build -d
uv run python deploy/monitoring/validate.py --benchmark-report benchmarks/results/cpu/evaluation.json --output benchmarks/results/observability/with-benchmarks.json
```

It mounts the existing CPU evaluation JSON read-only. The overlay intentionally
fails if that file is missing; the base Compose stack works without it. Quantization
panels show the file's measured median latency, artifact bytes and held-out accuracy
by model/version/precision. They retain the source experiment's hardware and timing
limits; they are not measurements of the container host. GPU panels stay empty
without actual allocated-device telemetry. The validator compares every exported
benchmark value against the source JSON and saves its digest and provenance.

`benchmarks/results/observability/with-benchmarks.json` records an executed overlay
validation: all three metrics matched all three saved model configurations through
Grafana's datasource. It also completed 20 new reference jobs and checked both
scrape targets and nine dashboards. FP32 and INT8 comparisons retain the source
Windows CPU experiment's negative latency/size results; they are not recomputed
or presented as container-host benchmarks.

The development alert rules flag failed scrapes, unavailable workers, queue pressure,
errors, tail latency, repeated lease expiration, GPU memory pressure and repeated
model load failure. These thresholds are diagnostic defaults, not production SLOs.
GPU metrics are only meaningful when collected from allocation-visible devices.

The current exporter adds these bounded series:

| Area | Measurements |
| --- | --- |
| Admission | `infergrid_http_request_seconds` by operation/status family |
| Durable outcomes | `infergrid_job_completions_total` by succeeded/failed/expired/cancelled |
| Scheduling | `infergrid_scheduling_seconds`, decisions by bounded outcome/reason |
| Loading | `infergrid_model_load_seconds`, load failures, cached-model count |
| Reservations | Active jobs and reserved memory bytes |
| Batching | Per-request queue, batch formation and actual execution histograms |
| Recovery | Worker loss/recovery/health transitions and reschedule delay |
| Resources | Host CPU sample, worker-supervisor RSS, allocation-aware available RAM, temporary disk free |
| Generation | Completed output tokens, generation duration, streaming TTFT and mean ITL estimate |
| Allocated GPU | Used/free bytes, utilization, temperature and power when available |

The error-rate alert uses durable failed/expired completion counters. Admission
does not emit an invented `outcome="failed"` counter. Success latency histograms
remain distinct from failure/expiry rates. Model loading measures construction;
supervisor RSS excludes separately supervised runtime/vLLM memory. CPU samples
are host observations, not inference-process attribution.

`benchmarks/results/observability/current/validation.json` records an actual
owned CPU service/worker/Prometheus run: 139 accepted IDs, 18 successful results,
8 expected load failures, 1 expiry and 112 deliberate cancellations. No accepted
ID was lost. It observed the 101-job queue, 64 MiB active reservation, real tensor
batches, 13 lost leases, stale publication rejection, and lost/recovered worker
transitions. Raw `.prom` files and real Prometheus query results accompany it.
The workers and controller were stopped through their exact owned handles; the
real Prometheus `up` series captured those scrape failures.

`promtool.txt` records rule syntax and fixture success. The seven CPU alert
categories use real observed source-series values, held over **synthetic virtual
minutes** to test thresholds and `for` durations. This is not evidence that alerts
fired after those durations in the real experiment. GPU absence is an explicit
negative control unless a separately retained actual one-device trace is supplied
with `--gpu-source`; such a trace remains separate from the CPU run's hardware.

The final run executed **55 PromQL panel queries across all nine dashboards**
against its actual Prometheus history. Every query was accepted. Missing GPU or
generation series on that CPU host remain absent; accepting a query does not
mean every panel had observations, or that the Grafana UI was visually reviewed.

The same report separately validates the retained actual A100 worker/adapter
snapshot at `benchmarks/results/gpu/worker-oom/gptq-metrics.prom`, with its source
and metadata digests: 15.57 GB used, 32 C, 47.476 W, 33 generated tokens and one
TTFT/ITL observation. This snapshot is not re-emitted as live CPU-host telemetry.
Its actual trace also supplies the GPU alert's non-firing fixture: the measured
memory ratio is below 90 percent. Positive sustained GPU-pressure alert firing
was not observed. A controlled oversized-allocation OOM and GPU-worker recovery
are separate evidence in the source experiment, not proof of that alert condition.

Repeat the live validation with native Prometheus 3.8.0 binaries and the project's
evaluation dependencies:

```sh
uv run --extra evaluation python scripts/metrics_validate.py \
  --runtime-root /tmp/infergrid-metrics-UNIQUE_RUN \
  --prometheus-bin /path/to/prometheus --promtool-bin /path/to/promtool
```

The script starts its own loopback-only Prometheus and CPU services, saves
snapshots, checks actual queries and stops its owned processes. Tokens, logs and
TSDB storage remain in the private scratch directory. Updated dashboard panels
query the new series; GPU panels filter absent-device default zeros rather than
presenting them as measured hardware. Generation-only panels require an actual
generation run. [Flow index](flows.md) and the offline
`scripts/validate_docs.py` check cover relative links, code fences, diagram topics
and public contract limits; external URLs are not fetched by that check.

Executed local validation is recorded in
`benchmarks/results/observability/validation.json` with a raw metrics snapshot.
It completed 20 reference CPU jobs, observed both scrape targets healthy, found all
nine dashboards and queried real Prometheus data through Grafana's datasource.
Run `uv run python deploy/monitoring/validate.py` against a running Compose stack
to repeat it. The validation records exact container image identities and timestamps.

References: [Prometheus configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/),
[Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/).
