# 002: Optional shared PostgreSQL state for multiple controllers

The local SQLite WAL baseline stays unchanged. A PostgreSQL deployment allows
multiple API/gRPC controllers to share the same authoritative queue, registry,
worker sessions, leases, reservations, results and events.

`PostgresStore` reuses the existing lifecycle and scheduling implementation.
Transaction-scoped PostgreSQL advisory locking serializes mutations across every
controller; read-only repeatable-read snapshots do not take that writer lock.
This is deliberately a modest-scale serialized scheduler, not parallel row-claim
scaling. The lock is released by commit, rollback or connection loss. Job/session
generation fencing and request idempotency remain authoritative after reconnection.

Each transaction opens a fresh bounded-time connection to the configured database
endpoint. Interrupted writes are not automatically retried: commit acknowledgment
can be lost even when the commit succeeded. Callers retry through the existing
idempotency/fencing contracts. PostgreSQL times are DOUBLE PRECISION and event IDs
are BIGSERIAL; 32-bit REAL cannot preserve subsecond Unix lease deadlines.

Database replication and promotion are deployment responsibilities. The backend
requests synchronous_commit=on; actual synchronous standby durability depends on
the server cluster configuration. It does not create replicas, choose a leader,
or establish a production availability target. Controllers need synchronized
clocks for timely expiry; stale results are still fenced by transactionally
checked session/generation ownership. Use one InferGrid database per deployment.

`deploy/ha/` and `scripts/ha_validate.py` supply an executable two-controller,
synchronous PostgreSQL pair exercise. Controller routing fails over automatically;
database promotion is operator orchestrated after verifying the old primary is
stopped. A fresh synchronous replica is restored before routing writes to the new
primary. This deliberately avoids pretending that an unreachable primary is fenced.

Integration tests can use `INFERGRID_TEST_POSTGRES_DSN`, or explicitly request an
isolated loopback Docker server with `INFERGRID_TEST_POSTGRES_DOCKER=1`. The Docker
fixture creates a unique labeled InferGrid container and removes only that exact
container/owned anonymous volume. Every test creates and drops only its randomly
named schema. Credentials remain in private temporary files and are not recorded
in public evidence.

Sources: [PostgreSQL advisory locks](https://www.postgresql.org/docs/current/explicit-locking.html#ADVISORY-LOCKS),
[psycopg row factories](https://www.psycopg.org/psycopg3/docs/advanced/rows.html).
Replication/promotion: [PostgreSQL standby operations](https://www.postgresql.org/docs/18/warm-standby.html),
[pg_basebackup](https://www.postgresql.org/docs/18/app-pgbasebackup.html).
