"""Low-cardinality metrics; authoritative queue counts are read from durable state."""

from collections import Counter
from threading import Lock

from prometheus_client import Counter as PromCounter
from prometheus_client import Gauge, Histogram

REQUESTS = PromCounter("infergrid_requests_total", "Admission outcomes", ["outcome"])
JOB_DURATION = Histogram("infergrid_job_duration_seconds", "End-to-end completed job duration")
QUEUE_WAIT = Histogram("infergrid_queue_wait_seconds", "Time from admission to placement")
RETRIES = PromCounter("infergrid_retries_total", "Retry transitions")
EXPIRATIONS = PromCounter("infergrid_lease_expirations_total", "Lost lease recoveries")
STALE = PromCounter("infergrid_stale_results_total", "Rejected stale result publications")
JOBS = Gauge("infergrid_jobs", "Durable jobs", ["state"])
WORKERS = Gauge("infergrid_workers", "Registered workers by health", ["state"])
MODELS = Gauge("infergrid_models", "Approved immutable model versions")
VALIDATIONS = PromCounter("infergrid_artifact_validations_total", "Artifact admission", ["outcome"])
LOAD_FAILURES = PromCounter("infergrid_model_load_failures_total", "Runtime load failures")
GPU_MEMORY = Gauge("infergrid_gpu_memory_used_bytes", "Allocation-visible GPU used memory")
GPU_FREE = Gauge("infergrid_gpu_memory_free_bytes", "Allocation-visible GPU free memory")
GPU_UTIL = Gauge("infergrid_gpu_utilization_ratio", "Allocation-visible GPU utilization")


def update_gauges(store):
    counts = store.counts()
    for state in (
        "queued",
        "retrying",
        "scheduled",
        "running",
        "succeeded",
        "failed",
        "cancelled",
        "expired",
    ):
        JOBS.labels(state).set(counts.get(state, 0))
    workers = Counter(w["state"] for w in store.workers())
    for state in ("ready", "draining", "unavailable"):
        WORKERS.labels(state).set(workers.get(state, 0))
    MODELS.set(len(store.models()))


class EventMetrics:
    """Only new events update process counters; restart resets are normal Prometheus semantics."""

    def __init__(self):
        self.cursor = 0
        self.lock = Lock()

    def update(self, store):
        with self.lock:
            self._update(store)

    def _update(self, store):
        for event in store.events(after=self.cursor):
            if event["seq"] <= self.cursor:
                continue
            kind, detail = event["kind"], event["detail"]
            if kind == "retrying":
                RETRIES.inc()
            elif kind == "lease_expired":
                EXPIRATIONS.inc()
            elif kind == "succeeded":
                JOB_DURATION.observe(detail["duration_s"])
            elif kind == "scheduled":
                QUEUE_WAIT.observe(detail["queue_wait_s"])
            self.cursor = event["seq"]
        update_gauges(store)
