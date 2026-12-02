"""Real PostgreSQL tests: use a designated DSN or explicitly request an owned Docker server."""

import concurrent.futures
import json
import os
import secrets
import subprocess
import time
import uuid
from importlib import import_module

import pytest

from infergrid.contracts import JobRequest, ModelManifest, WorkerInfo
from infergrid.postgres import PostgresStore
from infergrid.store import Conflict

psycopg = (
    import_module("psycopg")
    if os.getenv("INFERGRID_TEST_POSTGRES_DSN")
    or os.getenv("INFERGRID_TEST_POSTGRES_DOCKER") == "1"
    else pytest.importorskip("psycopg")
)
sql = import_module("psycopg.sql")
make_conninfo = import_module("psycopg.conninfo").make_conninfo


class _PrivateDSN(str):
    def __repr__(self):
        return "<private PostgreSQL endpoint>"


@pytest.fixture(scope="module")
def postgres_endpoint(tmp_path_factory):
    configured = os.getenv("INFERGRID_TEST_POSTGRES_DSN")
    if configured:
        yield _PrivateDSN(configured)
        return
    if os.getenv("INFERGRID_TEST_POSTGRES_DOCKER") != "1":
        pytest.skip("set INFERGRID_TEST_POSTGRES_DSN or INFERGRID_TEST_POSTGRES_DOCKER=1")
    name = "infergrid-ha-test-" + uuid.uuid4().hex[:10]
    password = secrets.token_urlsafe(32)
    env_file = tmp_path_factory.mktemp("postgres-private") / "database.env"
    env_file.write_text(
        f"POSTGRES_USER=infergrid\nPOSTGRES_DB=infergrid_test\nPOSTGRES_PASSWORD={password}\n"
    )
    created = False
    try:
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                "--label",
                "io.infergrid.owner=ha-test",
                "-p",
                "127.0.0.1::5432",
                "--env-file",
                str(env_file),
                "postgres:18",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        created = True
        address = subprocess.check_output(["docker", "port", name, "5432/tcp"], text=True).strip()
        port = address.rsplit(":", 1)[1]
        dsn = make_conninfo(
            host="127.0.0.1",
            port=port,
            dbname="infergrid_test",
            user="infergrid",
            password=password,
        )
        until = time.monotonic() + 60
        while True:
            try:
                with psycopg.connect(dsn, connect_timeout=2) as connection:
                    connection.execute("SELECT 1")
                break
            except psycopg.OperationalError:
                if time.monotonic() >= until:
                    raise RuntimeError("owned PostgreSQL did not become ready") from None
                time.sleep(0.2)
        yield _PrivateDSN(dsn)
    finally:
        env_file.unlink(missing_ok=True)
        if created:
            owner = subprocess.check_output(
                [
                    "docker",
                    "inspect",
                    name,
                    "--format",
                    '{{index .Config.Labels "io.infergrid.owner"}}',
                ],
                text=True,
            ).strip()
            if owner != "ha-test":
                raise RuntimeError("refusing PostgreSQL cleanup after ownership mismatch")
            subprocess.run(["docker", "rm", "-f", "-v", name], check=True, capture_output=True)


@pytest.fixture
def stores(postgres_endpoint):
    schema = "infergrid_test_" + uuid.uuid4().hex
    with psycopg.connect(postgres_endpoint, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        dsn = make_conninfo(postgres_endpoint, options=f"-c search_path={schema}")
        now = [time.time()]
        first = PostgresStore(dsn, clock=lambda: now[0], lease_s=5, heartbeat_s=10)
        second = PostgresStore(dsn, clock=lambda: now[0], lease_s=5, heartbeat_s=10)
        model = ModelManifest(
            id="reference",
            version="1",
            runtime="reference",
            path="reference.npz",
            sha256="0" * 64,
            size_bytes=100,
            memory_mb=40,
            license="MIT",
            provenance="PostgreSQL integration test",
        )
        first.register_model(model)
        request = JobRequest(model="reference", version="1", payload={"inputs": [[1, 2, 3, 4]]})
        worker = WorkerInfo(id="worker", runtimes=["reference"], memory_mb=100, capacity=8)
        session = first.register_worker(worker)
        yield first, second, now, request, worker, session
    finally:
        with psycopg.connect(postgres_endpoint, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_two_controllers_claim_once_and_never_oversubscribe(stores):
    first, second, _, request, _, session = stores
    for _ in range(12):
        first.submit(request)

    def claim(index):
        return (first if index % 2 else second).acquire("worker", session)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        leases = [lease for lease in pool.map(claim, range(24)) if lease]
    assert len(leases) == 2
    assert len({lease["job_id"] for lease in leases}) == 2
    assert first.workers()[0]["reserved_memory_mb"] == 80
    for lease in leases:
        second.start("worker", session, lease["job_id"], lease["generation"])
        first.finish(
            "worker", session, lease["job_id"], lease["generation"], result={"outputs": [[1]]}
        )
    assert first.counts()["succeeded"] == 2
    assert second.workers()[0]["reserved_memory_mb"] == 0


def test_idempotency_race_and_immutable_models(stores):
    first, second, _, request, _, _ = stores
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        jobs = list(
            pool.map(
                lambda index: (first if index % 2 else second).submit(request, "key"), range(16)
            )
        )
    assert len({job["id"] for job in jobs}) == 1
    with pytest.raises(Conflict):
        second.submit(request.model_copy(update={"priority": 1}), "key")
    model = ModelManifest.model_validate(first.models()[0])
    with pytest.raises(Conflict):
        second.register_model(model.model_copy(update={"sha256": "f" * 64}))


def test_restart_precision_and_stale_result_fencing(stores):
    first, second, now, request, worker, session = stores
    job = first.submit(request)
    lease = second.acquire("worker", session)
    first.start("worker", session, job["id"], lease["generation"])
    now[0] += 5.01
    second.recover()
    assert second.get(job["id"])["state"] == "retrying"
    with pytest.raises(Conflict):
        first.finish("worker", session, job["id"], lease["generation"], result={"bad": "stale"})
    now[0] += 2
    next_session = second.register_worker(worker)
    next_lease = first.acquire("worker", next_session)
    assert next_lease["generation"] == lease["generation"] + 1
    second.start("worker", next_session, job["id"], next_lease["generation"])
    first.finish(
        "worker", next_session, job["id"], next_lease["generation"], result={"outputs": [[2]]}
    )
    restarted = PostgresStore(first.path, clock=lambda: now[0])
    assert restarted.get(job["id"])["result"] == {"outputs": [[2]]}
    assert abs(restarted.get(job["id"])["completed"] - now[0]) < 0.00001
    assert restarted.events(job["id"])[-1]["kind"] == "succeeded"


def test_transaction_rollback_and_cancellation(stores):
    first, second, _, request, _, session = stores
    job = first.submit(request)
    lease = second.acquire("worker", session)
    first.start("worker", session, job["id"], lease["generation"])
    with pytest.raises(RuntimeError, match="rollback"):
        with first.tx() as db:
            db.execute(
                "UPDATE jobs SET state='succeeded',result=? WHERE id=?",
                (json.dumps({"bad": "uncommitted"}), job["id"]),
            )
            raise RuntimeError("controlled rollback")
    assert second.get(job["id"])["state"] == "running"
    second.cancel(job["id"])
    with pytest.raises(Conflict):
        first.finish("worker", session, job["id"], lease["generation"], result={"outputs": [[1]]})
    assert first.workers()[0]["active_jobs"] == 0


def test_reader_snapshot_does_not_block_writer(stores):
    first, second, _, request, _, session = stores
    job = first.submit(request)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        with first.tx(write=False) as snapshot:
            assert (
                snapshot.execute("SELECT state FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
                == "queued"
            )
            lease = pool.submit(second.acquire, "worker", session).result(timeout=3)
            assert lease["job_id"] == job["id"]
            assert (
                snapshot.execute("SELECT state FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
                == "queued"
            )
    assert first.get(job["id"])["state"] == "scheduled"


def test_heartbeat_renewal_session_replacement_and_drain(stores):
    first, second, now, request, worker, session = stores
    job = first.submit(request)
    lease = second.acquire("worker", session)
    now[0] += 3
    assert (
        first.heartbeat("worker", session, active_leases=[(job["id"], lease["generation"])]) == []
    )
    assert second.get(job["id"])["lease_until"] == now[0] + 5
    next_session = second.register_worker(worker)
    with pytest.raises(Conflict):
        first.heartbeat("worker", session)
    with pytest.raises(Conflict):
        first.start("worker", session, job["id"], lease["generation"])
    assert first.heartbeat(
        "worker", next_session, active_leases=[(job["id"], lease["generation"])]
    ) == [job["id"]]
    second.drain("worker", next_session)
    assert first.acquire("worker", next_session) is None
    assert first.workers()[0]["state"] == "draining"


def test_model_lifecycle_shared_by_controllers(stores):
    first, second, now, request, _, _ = stores
    registered = second.model_registry()[0]
    assert registered["registry"]["state"] == "approved"
    assert registered["registry"]["validated"] == now[0]
    job = first.submit(request)
    second.set_model_state("reference", "1", "deprecated")
    assert first.get(job["id"])["state"] == "failed"
    with pytest.raises(ValueError, match="not deployable"):
        first.submit(request)
    assert first.model_registry()[0]["registry"]["state"] == "deprecated"
    first.set_model_state("reference", "1", "approved")
    assert second.submit(request)["state"] == "queued"
