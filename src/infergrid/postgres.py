"""PostgreSQL transactions for the same fenced queue used by the SQLite baseline."""

from contextlib import contextmanager
from importlib import import_module

from infergrid.database import StoreUnavailable
from infergrid.store import Store

# One database owns one queue. All controllers use this transaction-scoped writer lock.
WRITER_LOCK = 0x496E666572477269


class _Row(dict):
    """Keep SQLite Row's named access and tuple unpacking for shared queue methods."""

    def __getitem__(self, key):
        return tuple(self.values())[key] if isinstance(key, int) else super().__getitem__(key)

    def __iter__(self):
        return iter(self.values())


def _row_factory(cursor):
    names = [column.name for column in cursor.description or ()]
    return lambda values: _Row(zip(names, values, strict=True))


class _Connection:
    def __init__(self, connection):
        self.connection = connection

    def execute(self, query, parameters=None):
        # Shared SQL contains only first-party statements; values stay bound parameters.
        query = query.replace("MIN(deadline,?)", "LEAST(deadline,?)").replace("?", "%s")
        return self.connection.execute(query, parameters)


class PostgresStore(Store):
    """Multiple controllers share durable PostgreSQL state and serialized mutations.

    Database replication/failover belongs to the PostgreSQL deployment. This class
    reconnects for each transaction and never guesses whether an interrupted commit
    succeeded; callers use request idempotency and fenced publication to retry safely.
    """

    def _initialize(self):
        schema = """
            CREATE TABLE IF NOT EXISTS models (
                name TEXT, version TEXT, manifest TEXT NOT NULL,
                PRIMARY KEY(name,version));
            CREATE TABLE IF NOT EXISTS model_lifecycle (
                name TEXT, version TEXT, state TEXT NOT NULL,
                created DOUBLE PRECISION NOT NULL, validated DOUBLE PRECISION,
                format TEXT NOT NULL, reason TEXT, PRIMARY KEY(name,version));
            CREATE TABLE IF NOT EXISTS workers (
                id TEXT PRIMARY KEY, session TEXT NOT NULL, info TEXT NOT NULL,
                heartbeat DOUBLE PRECISION NOT NULL, draining INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, request TEXT NOT NULL, fingerprint TEXT NOT NULL,
                idempotency_key TEXT UNIQUE, state TEXT NOT NULL,
                created DOUBLE PRECISION NOT NULL, deadline DOUBLE PRECISION NOT NULL,
                ready_at DOUBLE PRECISION NOT NULL, priority INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, generation BIGINT NOT NULL DEFAULT 0,
                worker_id TEXT, session TEXT, lease_until DOUBLE PRECISION,
                started DOUBLE PRECISION, completed DOUBLE PRECISION, result TEXT, error TEXT,
                memory_mb INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS jobs_dispatch ON jobs(state,ready_at,priority);
            CREATE INDEX IF NOT EXISTS jobs_worker ON jobs(worker_id,state);
            CREATE TABLE IF NOT EXISTS events (
                seq BIGSERIAL PRIMARY KEY, at DOUBLE PRECISION NOT NULL, job_id TEXT,
                kind TEXT NOT NULL, detail TEXT NOT NULL);
        """
        with self.tx() as db:
            for statement in schema.split(";"):
                if statement.strip():
                    db.execute(statement)

    @contextmanager
    def tx(self, *, write=True):
        try:
            psycopg = import_module("psycopg")
        except ModuleNotFoundError:
            raise ValueError(
                "PostgreSQL requires the infergrid[postgres] optional dependency"
            ) from None
        try:
            with psycopg.connect(
                self.path, autocommit=True, connect_timeout=5, row_factory=_row_factory
            ) as connection:
                with connection.transaction():
                    if not write:
                        connection.execute(
                            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
                        )
                    connection.execute("SET LOCAL statement_timeout = '15s'")
                    connection.execute("SET LOCAL lock_timeout = '10s'")
                    if write:
                        connection.execute("SET LOCAL synchronous_commit = on")
                        connection.execute("SELECT pg_advisory_xact_lock(%s)", (WRITER_LOCK,))
                    yield _Connection(connection)
        except (
            psycopg.OperationalError,
            psycopg.InterfaceError,
            psycopg.errors.QueryCanceled,
            psycopg.errors.LockNotAvailable,
        ):
            raise StoreUnavailable("database temporarily unavailable") from None
