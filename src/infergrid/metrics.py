"""Low-cardinality metrics; authoritative queue counts are read from durable state."""

import json
import math
import os
from collections import Counter
from pathlib import Path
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
HEARTBEAT_AGE = Gauge("infergrid_worker_heartbeat_age_seconds", "Maximum tracked heartbeat age")
COMPLETIONS = PromCounter(
    "infergrid_job_completions_total", "Durable terminal transitions", ["outcome"]
)
HTTP_LATENCY = Histogram(
    "infergrid_http_request_seconds", "HTTP response latency", ["operation", "status"]
)
SCHEDULING = Histogram("infergrid_scheduling_seconds", "Transactional acquisition call duration")
PLACEMENTS = PromCounter(
    "infergrid_scheduling_decisions_total",
    "Candidate evaluations and placements",
    ["outcome", "reason"],
)
MODEL_LOAD = Histogram("infergrid_model_load_seconds", "Runtime construction duration", ["outcome"])
LOADED = Gauge("infergrid_loaded_models", "Currently cached immutable versions in this worker")
ACTIVE_JOBS = Gauge("infergrid_active_jobs", "Active durable reservations")
RESERVED_MEMORY = Gauge("infergrid_reserved_memory_bytes", "Durable active memory reservations")
WORKER_TRANSITIONS = PromCounter(
    "infergrid_worker_transitions_total", "Observed health changes", ["transition"]
)
RESCHEDULE = Histogram("infergrid_reschedule_seconds", "Lease-loss to subsequent placement delay")
CPU_UTIL = Gauge("infergrid_cpu_utilization_ratio", "Host CPU utilization sample")
PROCESS_RSS = Gauge("infergrid_worker_process_rss_bytes", "Worker supervisor resident memory")
RAM_AVAILABLE = Gauge("infergrid_ram_available_bytes", "Allocation-aware available system memory")
DISK_FREE = Gauge(
    "infergrid_runtime_disk_free_bytes", "Available runtime temporary filesystem space"
)
GPU_TEMPERATURE = Gauge("infergrid_gpu_temperature_celsius", "Allocation-visible GPU temperature")
GPU_POWER = Gauge("infergrid_gpu_power_watts", "Allocation-visible GPU power")
OUTPUT_TOKENS = PromCounter(
    "infergrid_output_tokens_total", "Authoritative completed generation tokens"
)
GENERATION_LATENCY = Histogram(
    "infergrid_generation_seconds", "Completed nonstreaming generation latency"
)
TTFT = Histogram("infergrid_generation_ttft_seconds", "Streaming time to first content")
ITL = Histogram(
    "infergrid_generation_itl_estimate_seconds", "Streaming mean inter-token interval estimate"
)
BENCHMARK_LATENCY = Gauge(
    "infergrid_benchmark_latency_seconds",
    "Measured benchmark median latency",
    ["model", "version", "precision"],
)
BENCHMARK_SIZE = Gauge(
    "infergrid_benchmark_artifact_bytes",
    "Measured artifact size",
    ["model", "version", "precision"],
)
BENCHMARK_ACCURACY = Gauge(
    "infergrid_benchmark_accuracy", "Measured held-out accuracy", ["model", "version", "precision"]
)


def load_benchmark_report(path):
    path = Path(path)
    if path.stat().st_size > 4_000_000:
        raise ValueError("benchmark report exceeds 4 MB")
    records = json.loads(path.read_text())["results"]
    if not 1 <= len(records) <= 64:
        raise ValueError("benchmark report must have 1..64 configurations")
    validated = []
    for row in records:
        labels = [str(row[name]) for name in ("model", "version", "precision")]
        values = [float(row[name]) for name in ("p50_seconds", "artifact_bytes", "accuracy")]
        if (
            any(not 1 <= len(label) <= 64 for label in labels)
            or not all(math.isfinite(value) and value >= 0 for value in values)
            or values[2] > 1
        ):
            raise ValueError("invalid benchmark labels or values")
        validated.append((labels, values))
    for gauge in (BENCHMARK_LATENCY, BENCHMARK_SIZE, BENCHMARK_ACCURACY):
        gauge.clear()
    for labels, values in validated:
        for gauge, value in zip(
            (BENCHMARK_LATENCY, BENCHMARK_SIZE, BENCHMARK_ACCURACY), values, strict=True
        ):
            gauge.labels(*labels).set(value)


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
    inventory = store.workers()
    workers = Counter(w["state"] for w in inventory)
    HEARTBEAT_AGE.set(max((max(0, store.clock() - w["heartbeat"]) for w in inventory), default=0))
    for state in ("ready", "busy", "degraded", "draining", "unavailable"):
        WORKERS.labels(state).set(workers.get(state, 0))
    ACTIVE_JOBS.set(sum(w["active_jobs"] for w in inventory))
    RESERVED_MEMORY.set(sum(w["reserved_memory_mb"] for w in inventory) * 2**20)
    MODELS.set(len(store.models()))
    if os.getenv("INFERGRID_BENCHMARK_REPORT"):
        load_benchmark_report(os.environ["INFERGRID_BENCHMARK_REPORT"])


class EventMetrics:
    """Only new events update process counters; restart resets are normal Prometheus semantics."""

    def __init__(self):
        self.cursor = 0
        self.lock = Lock()
        self.worker_states = {}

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
                if detail.get("reschedule_delay_s") is not None:
                    RESCHEDULE.observe(detail["reschedule_delay_s"])
            if kind in {"succeeded", "failed", "expired", "cancelled"}:
                COMPLETIONS.labels(kind).inc()
            self.cursor = event["seq"]
        for worker in store.workers():
            state = worker["state"]
            previous = self.worker_states.get(worker["id"])
            if previous is not None and previous != state:
                transition = (
                    "lost"
                    if state == "unavailable"
                    else "recovered"
                    if previous == "unavailable"
                    else "health"
                )
                WORKER_TRANSITIONS.labels(transition).inc()
            self.worker_states[worker["id"]] = state
        update_gauges(store)


def worker_resources(inventory):
    for key, gauge in (
        ("cpu_utilization", CPU_UTIL),
        ("process_rss_bytes", PROCESS_RSS),
        ("ram_available_bytes", RAM_AVAILABLE),
        ("runtime_disk_free_bytes", DISK_FREE),
    ):
        if key in inventory:
            gauge.set(inventory[key])
    for gpu in inventory.get("gpus", []):
        for key, gauge in (
            ("used_bytes", GPU_MEMORY),
            ("free_bytes", GPU_FREE),
            ("utilization", GPU_UTIL),
            ("temperature_c", GPU_TEMPERATURE),
            ("power_w", GPU_POWER),
        ):
            if key in gpu:
                gauge.set(gpu[key])
