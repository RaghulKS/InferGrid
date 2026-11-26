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

Executed local validation is recorded in
`benchmarks/results/observability/validation.json` with a raw metrics snapshot.
It completed 20 reference CPU jobs, observed both scrape targets healthy, found all
nine dashboards and queried real Prometheus data through Grafana's datasource.
Run `uv run python deploy/monitoring/validate.py` against a running Compose stack
to repeat it. The validation records exact container image identities and timestamps.

References: [Prometheus configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/),
[Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/).
