"""Single-control-plane transactional queue, worker sessions and fenced result publication."""

import hashlib
import json
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from infergrid.contracts import JobRequest, ModelManifest, WorkerInfo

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
        Path(path).parent.mkdir(parents=True, exist_ok=True)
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
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise
        finally:
            db.close()

    def event(self, db, job, kind, detail):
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
                "INSERT OR IGNORE INTO models VALUES(?,?,?)", (manifest.id, manifest.version, data)
            )
        return manifest.model_dump()

    def models(self):
        with self.tx(write=False) as db:
            return [json.loads(r[0]) for r in db.execute("SELECT manifest FROM models")]

    @staticmethod
    def validate_payload(request, model):
        import numpy as np

        if request.precision != model.precision:
            raise ValueError("request precision must match the pinned model")
        if model.accelerator != "cpu" and request.accelerator != model.accelerator:
            raise ValueError("request accelerator must match the model")
        if model.runtime == "vllm":
            if set(request.payload) - {"prompt", "max_tokens", "temperature"}:
                raise ValueError("unsupported generation option")
            if not isinstance(request.payload.get("prompt"), str):
                raise ValueError("prompt must be text")
            tokens = request.payload.get("max_tokens", 32)
            if type(tokens) is not int or not 1 <= tokens <= 4096:
                raise ValueError("max_tokens must be 1..4096")
            temperature = request.payload.get("temperature", 0)
            if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
                raise ValueError("temperature must be 0..2")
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
        data = json.dumps(request.model_dump(), sort_keys=True, allow_nan=False)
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
            self.validate_payload(request, model)
            count = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE state NOT IN "
                "('succeeded','failed','cancelled','expired')"
            ).fetchone()[0]
            if count >= self.queue_limit:
                raise Overloaded("queue capacity reached")
            job_id = uuid.uuid4().hex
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
                result.append(info)
            return result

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
        with self.tx() as db:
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
                model = json.loads(
                    db.execute(
                        "SELECT manifest FROM models WHERE name=? AND version=?",
                        (request["model"], request["version"]),
                    ).fetchone()[0]
                )
                candidates, rejected = [], {}
                for worker in workers:
                    info = json.loads(worker["info"])
                    count, reserved = db.execute(
                        "SELECT COUNT(*),COALESCE(SUM(memory_mb),0) FROM jobs "
                        "WHERE worker_id=? AND state IN ('scheduled','running')",
                        (worker["id"],),
                    ).fetchone()
                    reason = None
                    if model["runtime"] not in info["runtimes"]:
                        reason = "runtime"
                    elif request["precision"] not in info["precisions"]:
                        reason = "precision"
                    elif request["accelerator"] != info["accelerator"]:
                        reason = "accelerator"
                    elif count >= info["capacity"]:
                        reason = "capacity"
                    elif reserved + job["memory_mb"] > info["memory_mb"]:
                        reason = "memory"
                    if reason:
                        rejected[worker["id"]] = reason
                        continue
                    locality = f"{model['id']}:{model['version']}" in info["loaded_models"]
                    free = info["memory_mb"] - reserved - job["memory_mb"]
                    if self.policy == "locality":
                        score: tuple = (not locality, count / info["capacity"], free, worker["id"])
                    elif self.policy == "best-fit":
                        score = (free, count, worker["id"])
                    else:
                        score = (count / info["capacity"], worker["id"])
                    candidates.append((score, worker["id"]))
                if not candidates or min(candidates)[1] != worker_id:
                    continue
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
                    },
                )
                return {
                    "job_id": job["id"],
                    "generation": generation,
                    "worker_id": worker_id,
                    "model": model,
                    "payload": request["payload"],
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
