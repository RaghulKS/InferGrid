"""Single-control-plane transactional queue, worker sessions and fenced result publication."""

import hashlib
import json
import math
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from infergrid.contracts import JobRequest, ModelManifest, WorkerInfo, generation_payload
from infergrid.metrics import PLACEMENTS, SCHEDULING

ACTIVE = ("scheduled", "running")
TERMINAL = ("succeeded", "failed", "cancelled", "expired")


class Conflict(ValueError):
    pass


class Overloaded(ValueError):
    pass


class Store:
    def __init__(
        self,
        path,
        *,
        queue_limit=10000,
        lease_s=15,
        heartbeat_s=10,
        clock=time.time,
        policy="locality",
    ):
        self.path = str(path)
        self.queue_limit = queue_limit
        self.lease_s = lease_s
        self.heartbeat_s = heartbeat_s
        self.clock = clock
        if policy not in ("fifo", "least-loaded", "best-fit", "locality"):
            raise ValueError("unknown scheduling policy")
        self.policy = policy
        self._initialize()

    def _initialize(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
        finally:
            connection.close()
        with self.tx() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS models (
                    name TEXT, version TEXT, manifest TEXT NOT NULL,
                    PRIMARY KEY(name,version));
                CREATE TABLE IF NOT EXISTS workers (
                    id TEXT PRIMARY KEY, session TEXT NOT NULL, info TEXT NOT NULL,
                    heartbeat REAL NOT NULL, draining INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, request TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE, state TEXT NOT NULL,
                    created REAL NOT NULL, deadline REAL NOT NULL, ready_at REAL NOT NULL,
                    priority INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                    generation INTEGER NOT NULL DEFAULT 0, worker_id TEXT, session TEXT,
                    lease_until REAL, started REAL, completed REAL, result TEXT, error TEXT,
                    memory_mb INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS jobs_dispatch ON jobs(state,ready_at,priority);
                CREATE INDEX IF NOT EXISTS jobs_worker ON jobs(worker_id,state);
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY, at REAL NOT NULL, job_id TEXT,
                    kind TEXT NOT NULL, detail TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS model_lifecycle (
                    name TEXT, version TEXT, state TEXT NOT NULL, created REAL NOT NULL,
                    validated REAL, format TEXT NOT NULL, reason TEXT,
                    PRIMARY KEY(name,version));
            """)

    @contextmanager
    def tx(self, *, write=True):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            if not write:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            if db.in_transaction:
                db.commit()
        except sqlite3.OperationalError:
            if db.in_transaction:
                db.rollback()
            from infergrid.database import StoreUnavailable

            raise StoreUnavailable("database temporarily unavailable") from None
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise
        finally:
            db.close()

    def event(self, db, job, kind, detail):
        if job:
            request = db.execute("SELECT request FROM jobs WHERE id=?", (job,)).fetchone()
            if request:
                detail = {
                    **detail,
                    "correlation_id": json.loads(request[0]).get("correlation_id", job),
                }
        db.execute(
            "INSERT INTO events(at,job_id,kind,detail) VALUES(?,?,?,?)",
            (self.clock(), job, kind, json.dumps(detail, allow_nan=False)),
        )

    def register_model(self, manifest: ModelManifest):
        data = manifest.model_dump_json()
        with self.tx() as db:
            old = db.execute(
                "SELECT manifest FROM models WHERE name=? AND version=?",
                (manifest.id, manifest.version),
            ).fetchone()
            if old and old[0] != data:
                raise Conflict("model versions are immutable")
            db.execute(
                "INSERT INTO models VALUES(?,?,?) ON CONFLICT(name,version) DO NOTHING",
                (manifest.id, manifest.version, data),
            )
            db.execute(
                "INSERT INTO model_lifecycle VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(name,version) DO NOTHING",
                (
                    manifest.id,
                    manifest.version,
                    "approved",
                    self.clock(),
                    self.clock(),
                    self.artifact_format(manifest),
                    None,
                ),
            )
            self.validation_event(db, manifest, True, None)
        return manifest.model_dump()

    def models(self):
        with self.tx(write=False) as db:
            return [json.loads(r[0]) for r in db.execute("SELECT manifest FROM models")]

    @staticmethod
    def artifact_format(manifest):
        return {"reference": "npz", "onnx": "onnx", "vllm": "snapshot-json"}[manifest.runtime]

    def validation_event(self, db, manifest, accepted, reason):
        self.event(
            db,
            None,
            "model_validated",
            {
                "model": manifest.id,
                "version": manifest.version,
                "sha256": manifest.sha256,
                "accepted": accepted,
                "reason": reason,
            },
        )

    def reject_model(self, manifest, reason):
        with self.tx() as db:
            self.validation_event(db, manifest, False, str(reason)[:1024])

    def model_registry(self):
        with self.tx(write=False) as db:
            result = []
            for row in db.execute(
                "SELECT m.manifest,l.state,l.created,l.validated,l.format,l.reason "
                "FROM models m LEFT JOIN model_lifecycle l "
                "ON m.name=l.name AND m.version=l.version"
            ):
                manifest = json.loads(row[0])
                result.append(
                    {
                        **manifest,
                        "registry": {
                            "state": row[1] or "approved",
                            "created": row[2],
                            "validated": row[3],
                            "format": row[4]
                            or self.artifact_format(ModelManifest.model_validate(manifest)),
                            "reason": row[5],
                            "legacy_timestamps_unknown": row[2] is None,
                        },
                    }
                )
            return result

    def set_model_state(self, name, version, state):
        if state not in {"approved", "deprecated"}:
            raise ValueError("model state must be approved or deprecated")
        with self.tx() as db:
            row = db.execute(
                "SELECT manifest FROM models WHERE name=? AND version=?", (name, version)
            ).fetchone()
            if not row:
                raise KeyError("model not found")
            manifest = ModelManifest.model_validate_json(row[0])
            db.execute(
                "INSERT INTO model_lifecycle VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(name,version) DO UPDATE SET state=excluded.state,"
                "validated=CASE WHEN excluded.state='approved' THEN excluded.validated "
                "ELSE model_lifecycle.validated END",
                (
                    name,
                    version,
                    state,
                    self.clock(),
                    self.clock(),
                    self.artifact_format(manifest),
                    None,
                ),
            )
            self.event(db, None, "model_state", {"model": name, "version": version, "state": state})
            if state == "deprecated":
                for job in db.execute(
                    "SELECT * FROM jobs WHERE state IN ('queued','retrying')"
                ).fetchall():
                    request = json.loads(job["request"])
                    if request["model"] == name and request["version"] == version:
                        self.retry_locked(db, job, "model deprecated before placement", False)
        return {"model": name, "version": version, "state": state}

    @staticmethod
    def validate_payload(request, model):
        import numpy as np

        if model.runtime == "reference" and request.accelerator != "cpu":
            raise ValueError("reference runtime requires CPU execution")
        if request.precision != model.precision:
            raise ValueError("request precision must match the pinned model")
        if model.accelerator != "cpu" and request.accelerator != model.accelerator:
            raise ValueError("request accelerator must match the model")
        if model.runtime == "vllm":
            if request.input_artifact is not None:
                raise ValueError("input artifacts support tensor models only")
            generation_payload(request.payload)
        elif request.input_artifact is not None:
            if request.payload:
                raise ValueError("choose inline input or an immutable input artifact")
        else:
            if set(request.payload) != {"inputs"}:
                raise ValueError("tensor payload requires only inputs")
            try:
                array = np.asarray(request.payload["inputs"], dtype=np.float32)
            except (ValueError, TypeError) as exc:
                raise ValueError("inputs must be a rectangular numeric tensor") from exc
            if (
                array.ndim != 2
                or array.shape[1] != model.input_width
                or not 1 <= array.shape[0] <= 256
                or not np.isfinite(array).all()
            ):
                raise ValueError("invalid tensor shape or nonfinite values")

    def submit(self, request: JobRequest, key=None):
        if key is not None and (not 1 <= len(key) <= 128):
            raise ValueError("idempotency key must be 1..128 characters")
        data = json.dumps(request.model_dump(exclude_none=True), sort_keys=True, allow_nan=False)
        fingerprint = hashlib.sha256(data.encode()).hexdigest()
        now = self.clock()
        with self.tx() as db:
            if key:
                old = db.execute("SELECT * FROM jobs WHERE idempotency_key=?", (key,)).fetchone()
                if old:
                    if old["fingerprint"] != fingerprint:
                        raise Conflict("idempotency key reused with different request")
                    return self.decode(old)
            raw = db.execute(
                "SELECT manifest FROM models WHERE name=? AND version=?",
                (request.model, request.version),
            ).fetchone()
            if not raw:
                raise ValueError("unknown approved model version")
            model = ModelManifest.model_validate_json(raw[0])
            lifecycle = db.execute(
                "SELECT state FROM model_lifecycle WHERE name=? AND version=?",
                (request.model, request.version),
            ).fetchone()
            if lifecycle and lifecycle[0] != "approved":
                raise ValueError("model version is not deployable")
            self.validate_payload(request, model)
            count = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE state NOT IN "
                "('succeeded','failed','cancelled','expired')"
            ).fetchone()[0]
            if count >= self.queue_limit:
                raise Overloaded("queue capacity reached")
            job_id = uuid.uuid4().hex
            stored = json.loads(data)
            stored["correlation_id"] = request.correlation_id or job_id
            data = json.dumps(stored, sort_keys=True, allow_nan=False)
            db.execute(
                """INSERT INTO jobs(id,request,fingerprint,idempotency_key,state,
                created,deadline,ready_at,priority,memory_mb) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (
                    job_id,
                    data,
                    fingerprint,
                    key,
                    "queued",
                    now,
                    now + request.timeout_s,
                    now,
                    request.priority,
                    max(request.memory_mb, model.memory_mb),
                ),
            )
            self.event(
                db, job_id, "submitted", {"model": request.model, "version": request.version}
            )
            return self.decode(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    @staticmethod
    def decode(row):
        if row is None:
            raise KeyError("job not found")
        value = dict(row)
        for name in ("request", "result"):
            if value[name] is not None:
                value[name] = json.loads(value[name])
        value.pop("session", None)
        value.pop("fingerprint", None)
        value["correlation_id"] = value["request"].get("correlation_id", value["id"])
        return value

    def get(self, job_id):
        with self.tx(write=False) as db:
            return self.decode(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def cancel(self, job_id):
        with self.tx() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError("job not found")
            if row["state"] not in TERMINAL:
                db.execute(
                    "UPDATE jobs SET state='cancelled',completed=?,lease_until=NULL WHERE id=?",
                    (self.clock(), job_id),
                )
                self.event(db, job_id, "cancelled", {})
            return self.decode(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def register_worker(self, info: WorkerInfo):
        now = self.clock()
        session = secrets.token_urlsafe(32)
        with self.tx() as db:
            # One advertised GPU allocation must have a single reservation owner.
            devices = set(info.inventory.get("gpu_uuids", []))
            for row in db.execute(
                "SELECT * FROM workers WHERE id != ? AND heartbeat > ?",
                (info.id, now - self.heartbeat_s),
            ):
                other = json.loads(row["info"])
                if devices.intersection(other.get("inventory", {}).get("gpu_uuids", [])):
                    raise Conflict("GPU already owned by another live worker")
            db.execute(
                "INSERT INTO workers(id,session,info,heartbeat,draining) VALUES(?,?,?,?,0) "
                "ON CONFLICT(id) DO UPDATE SET session=excluded.session,info=excluded.info,"
                "heartbeat=excluded.heartbeat,draining=0",
                (info.id, session, info.model_dump_json(), now),
            )
            self.recover_locked(db)
            self.event(db, None, "worker_registered", {"id": info.id})
        return session

    def session(self, db, worker_id, session):
        row = db.execute("SELECT * FROM workers WHERE id=?", (worker_id,)).fetchone()
        if row is None or not secrets.compare_digest(row["session"], session):
            raise Conflict("invalid worker session")
        if row["heartbeat"] <= self.clock() - self.heartbeat_s:
            raise Conflict("worker session expired; register again")
        return row

    def heartbeat(self, worker_id, session, loaded_models=None, inventory=None, active_leases=()):
        if inventory is not None and (
            not isinstance(inventory, dict) or len(json.dumps(inventory, allow_nan=False)) > 64_000
        ):
            raise ValueError("worker telemetry requires an object of at most 64 KB")
        with self.tx() as db:
            row = self.session(db, worker_id, session)
            info = json.loads(row["info"])
            if loaded_models is not None:
                info["loaded_models"] = loaded_models[:128]
            # Static allocation identity cannot be changed by telemetry updates.
            if inventory:
                info["inventory"]["telemetry"] = inventory
            db.execute(
                "UPDATE workers SET heartbeat=?,info=? WHERE id=?",
                (self.clock(), json.dumps(info, allow_nan=False), worker_id),
            )
            db.execute(
                "UPDATE jobs SET lease_until=MIN(deadline,?) WHERE worker_id=? "
                "AND session=? AND state IN ('scheduled','running') AND lease_until>?",
                (self.clock() + self.lease_s, worker_id, session, self.clock()),
            )
            revoked = []
            for job_id, generation in active_leases:
                job = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
                if (
                    job is None
                    or job["state"] not in ACTIVE
                    or job["generation"] != generation
                    or job["worker_id"] != worker_id
                    or job["session"] != session
                ):
                    revoked.append(job_id)
            return revoked

    def drain(self, worker_id, session=None):
        with self.tx() as db:
            if session is not None:
                self.session(db, worker_id, session)
            if not db.execute("UPDATE workers SET draining=1 WHERE id=?", (worker_id,)).rowcount:
                raise KeyError("worker not found")

    def workers(self):
        now = self.clock()
        with self.tx(write=False) as db:
            result = []
            for row in db.execute("SELECT * FROM workers"):
                info = json.loads(row["info"])
                info["heartbeat"] = row["heartbeat"]
                info["state"] = (
                    "unavailable"
                    if row["heartbeat"] <= now - self.heartbeat_s
                    else "draining"
                    if row["draining"]
                    else "ready"
                )
                active, memory = db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(memory_mb),0) FROM jobs "
                    "WHERE worker_id=? AND state IN ('scheduled','running')",
                    (row["id"],),
                ).fetchone()
                info.update(active_jobs=active, reserved_memory_mb=memory)
                if info["state"] == "ready":
                    reason = self.resource_pressure(info)
                    if reason:
                        info.update(state="degraded", health_reason=reason)
                    elif active >= info["capacity"]:
                        info["state"] = "busy"
                result.append(info)
            return result

    @staticmethod
    def resource_pressure(info, required_mb=0, reclaimable_mb=0):
        telemetry = info["inventory"].get("telemetry", info["inventory"])
        if not isinstance(telemetry, dict):
            return "invalid-telemetry"
        if telemetry.get("artifact_readable") is False:
            return "artifact-storage"
        disk = telemetry.get("runtime_disk_free_bytes")
        if disk is not None and (type(disk) not in (int, float) or not math.isfinite(disk)):
            return "invalid-telemetry"
        if isinstance(disk, (int, float)) and disk < 16 * 2**20:
            return "disk-pressure"
        free = telemetry.get("ram_available_bytes")
        if info["accelerator"] == "cuda" and telemetry.get("gpus"):
            if (
                not isinstance(telemetry["gpus"], list)
                or len(telemetry["gpus"]) != 1
                or not isinstance(telemetry["gpus"][0], dict)
            ):
                return "invalid-telemetry"
            free = telemetry["gpus"][0].get("free_bytes")
        if free is not None and (type(free) not in (int, float) or not math.isfinite(free)):
            return "invalid-telemetry"
        if (
            isinstance(free, (int, float))
            and free + reclaimable_mb * 2**20 < max(required_mb, 16) * 2**20
        ):
            return "live-memory"
        return None

    def recover_locked(self, db):
        now = self.clock()
        rows = db.execute(
            "SELECT j.*,w.heartbeat,w.session AS current_session FROM jobs j "
            "LEFT JOIN workers w ON j.worker_id=w.id "
            "WHERE j.state IN ('queued','retrying','scheduled','running')"
        ).fetchall()
        for row in rows:
            if row["deadline"] <= now:
                db.execute(
                    "UPDATE jobs SET state='expired',completed=?,lease_until=NULL,error=? "
                    "WHERE id=?",
                    (now, "job deadline exceeded", row["id"]),
                )
                self.event(db, row["id"], "expired", {})
            elif row["state"] in ACTIVE and (
                row["lease_until"] <= now
                or row["heartbeat"] is None
                or row["heartbeat"] <= now - self.heartbeat_s
                or row["session"] != row["current_session"]
            ):
                self.retry_locked(db, row, "worker or lease lost", True)
                self.event(db, row["id"], "lease_expired", {})

    def recover(self):
        with self.tx() as db:
            self.recover_locked(db)

    def retry_locked(self, db, row, error, retryable):
        request = json.loads(row["request"])
        retry = retryable and row["attempts"] < request["max_attempts"]
        state = "retrying" if retry else "failed"
        db.execute(
            "UPDATE jobs SET state=?,error=?,lease_until=NULL,ready_at=?,completed=? WHERE id=?",
            (
                state,
                error[:2048],
                self.clock() + min(2 ** row["attempts"], 30),
                None if retry else self.clock(),
                row["id"],
            ),
        )
        self.event(db, row["id"], state, {"attempts": row["attempts"], "error": error[:256]})

    def acquire(self, worker_id, session):
        now = self.clock()
        with SCHEDULING.time(), self.tx() as db:
            self.recover_locked(db)
            caller = self.session(db, worker_id, session)
            if caller["draining"]:
                return None
            workers = db.execute(
                "SELECT * FROM workers WHERE heartbeat>? AND draining=0", (now - self.heartbeat_s,)
            ).fetchall()
            # Integer aging eventually lifts older low-priority work over new priority work.
            order = (
                "created"
                if self.policy == "fifo"
                else "(priority + CAST((? - created)/5 AS INTEGER)) DESC, created"
            )
            args = (now,) if self.policy != "fifo" else ()
            jobs = db.execute(
                "SELECT * FROM jobs WHERE state IN ('queued','retrying') "
                "AND ready_at<=? ORDER BY " + order,
                (now, *args),
            ).fetchall()
            for job in jobs:
                request = json.loads(job["request"])
                lifecycle = db.execute(
                    "SELECT state FROM model_lifecycle WHERE name=? AND version=?",
                    (request["model"], request["version"]),
                ).fetchone()
                if lifecycle and lifecycle[0] != "approved":
                    self.retry_locked(db, job, "model deprecated before placement", False)
                    continue
                model = json.loads(
                    db.execute(
                        "SELECT manifest FROM models WHERE name=? AND version=?",
                        (request["model"], request["version"]),
                    ).fetchone()[0]
                )
                candidates, rejected = [], {}
                for worker in workers:
                    info = json.loads(worker["info"])
                    locality = f"{model['id']}:{model['version']}" in info["loaded_models"]
                    incremental = max(0, job["memory_mb"] - (model["memory_mb"] if locality else 0))
                    count, reserved = db.execute(
                        "SELECT COUNT(*),COALESCE(SUM(memory_mb),0) FROM jobs "
                        "WHERE worker_id=? AND state IN ('scheduled','running')",
                        (worker["id"],),
                    ).fetchone()
                    reclaimable = 0
                    if count == 0 and not locality and len(info["loaded_models"]) == 1:
                        cached_key = info["loaded_models"][0].split(":", 1)
                        if len(cached_key) == 2:
                            cached = db.execute(
                                "SELECT manifest FROM models WHERE name=? AND version=?", cached_key
                            ).fetchone()
                            if cached:
                                old_model = json.loads(cached[0])
                                if old_model["runtime"] == "onnx" or (
                                    old_model["runtime"] == "reference"
                                    and info["accelerator"] == "cpu"
                                ):
                                    reclaimable = old_model["memory_mb"]
                    reason = None
                    if model["runtime"] not in info["runtimes"] or (
                        model["runtime"] == "reference" and info["accelerator"] != "cpu"
                    ):
                        reason = "runtime"
                    elif request["precision"] not in info.get("runtime_precisions", {}).get(
                        model["runtime"], info["precisions"]
                    ):
                        reason = "precision"
                    elif request["accelerator"] != info["accelerator"]:
                        reason = "accelerator"
                    elif count >= info["capacity"]:
                        reason = "capacity"
                    elif reserved + job["memory_mb"] > info["memory_mb"]:
                        reason = "memory"
                    else:
                        reason = self.resource_pressure(info, incremental, reclaimable)
                    if reason:
                        rejected[worker["id"]] = reason
                        PLACEMENTS.labels("rejected", reason).inc()
                        continue
                    free = info["memory_mb"] - reserved - job["memory_mb"]
                    if self.policy == "locality":
                        score: tuple = (not locality, count / info["capacity"], free, worker["id"])
                    elif self.policy == "best-fit":
                        score = (free, count, worker["id"])
                    else:
                        score = (count / info["capacity"], worker["id"])
                    candidates.append((score, worker["id"]))
                if not candidates:
                    PLACEMENTS.labels("unplaced", "no-eligible-worker").inc()
                    continue
                if min(candidates)[1] != worker_id:
                    continue
                PLACEMENTS.labels("scheduled", "none").inc()
                generation = job["generation"] + 1
                db.execute(
                    "UPDATE jobs SET state='scheduled',worker_id=?,session=?,generation=?,"
                    "attempts=attempts+1,lease_until=?,started=NULL WHERE id=?",
                    (
                        worker_id,
                        session,
                        generation,
                        min(now + self.lease_s, job["deadline"]),
                        job["id"],
                    ),
                )
                self.event(
                    db,
                    job["id"],
                    "scheduled",
                    {
                        "worker": worker_id,
                        "eligible": [c[1] for c in candidates],
                        "rejected": rejected,
                        "policy": self.policy,
                        "queue_wait_s": now - job["created"],
                        "reschedule_delay_s": max(
                            0, now - job["ready_at"] + min(2 ** job["attempts"], 30)
                        )
                        if job["state"] == "retrying"
                        else None,
                    },
                )
                return {
                    "job_id": job["id"],
                    "generation": generation,
                    "worker_id": worker_id,
                    "model": model,
                    "payload": {"input_artifact": request["input_artifact"]}
                    if request.get("input_artifact")
                    else request["payload"],
                    "deadline": job["deadline"],
                }
            return None

    def fenced(self, db, worker_id, session, job_id, generation):
        self.session(db, worker_id, session)
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if (
            row is None
            or row["worker_id"] != worker_id
            or row["session"] != session
            or row["generation"] != generation
            or row["state"] not in ACTIVE
            or row["deadline"] <= self.clock()
            or row["lease_until"] <= self.clock()
        ):
            raise Conflict("stale, expired, cancelled or completed lease")
        return row

    def start(self, worker_id, session, job_id, generation):
        with self.tx() as db:
            self.fenced(db, worker_id, session, job_id, generation)
            db.execute(
                "UPDATE jobs SET state='running',started=COALESCE(started,?) WHERE id=?",
                (self.clock(), job_id),
            )

    def finish(
        self, worker_id, session, job_id, generation, *, result=None, error=None, retryable=True
    ):
        data = json.dumps(result, allow_nan=False)
        if len(data) > 1_000_000:
            raise ValueError("result too large")
        if (result is None) == (error is None):
            raise ValueError("publish exactly one of result or error")
        with self.tx() as db:
            row = self.fenced(db, worker_id, session, job_id, generation)
            if row["state"] != "running":
                raise Conflict("execution must be acknowledged before publication")
            if error is not None:
                self.retry_locked(db, row, error, retryable)
            else:
                db.execute(
                    "UPDATE jobs SET state='succeeded',result=?,completed=?,lease_until=NULL "
                    "WHERE id=?",
                    (data, self.clock(), job_id),
                )
                self.event(db, job_id, "succeeded", {"duration_s": self.clock() - row["created"]})

    def events(self, job_id=None, after=0):
        with self.tx(write=False) as db:
            rows = db.execute(
                "SELECT * FROM events WHERE seq>? "
                + ("AND job_id=? " if job_id else "")
                + "ORDER BY seq",
                (after, job_id) if job_id else (after,),
            ).fetchall()
            return [dict(r) | {"detail": json.loads(r["detail"])} for r in rows]

    def counts(self):
        with self.tx(write=False) as db:
            return dict(db.execute("SELECT state,COUNT(*) FROM jobs GROUP BY state").fetchall())
