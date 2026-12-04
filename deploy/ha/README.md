# Shared-state controller failover

This deployment runs two independent FastAPI/gRPC controllers behind HAProxy and
a PostgreSQL 18 synchronous primary/standby pair. Controllers share one immutable
artifact directory and one authoritative database. SQLite remains the simple
single-controller default. Set `INFERGRID_DATABASE_URL=postgresql://...` to select
the optional backend; install `infergrid[postgres]` first. An explicit `--db` wins
over the environment. Pass credentials through private environment/secret files.

The public HTTP and gRPC endpoints are the proxy's ports 8080 and 50051. All host
bindings are loopback, with Docker-assigned ports. Controller endpoints are also
published only on loopback for diagnostics. HTTP readiness checks automatically
remove failed controllers from both HTTP and gRPC routing. Existing gRPC streams
may fail and reconnect; worker sessions and leases live in PostgreSQL, so another
controller can complete a valid running lease. Database outages return sanitized
HTTP 503 / gRPC UNAVAILABLE, and the recovery task reconnects without restarting
the controller. Interrupted writes are never blindly replayed.

## Run the destructive, isolated validation

From the repository root, with Docker running:

```powershell
uv run --extra postgres python scripts/ha_validate.py
```

The script creates a unique `infergrid-ha-validation-*` Compose project, private
credentials/config under ignored `.local/`, and immutable reference artifacts.
It builds an InferGrid image, checks synchronous replication, registers the model
through HTTP, and executes actual typed gRPC lease/start/finish calls with real
reference inference. It kills one controller while one job is running and another
is admitted; the surviving controller completes both. It then stops the database
primary, promotes the synchronous standby, rebuilds the old service as a fresh
synchronous replica, changes the proxy writer route, and completes running,
admitted and newly submitted work. All accepted job IDs/results and exactly one
success event per job are checked, as are rejected duplicate publications.
If operator promotion exceeds a lease/session lifetime, the exercise rejects the
late publication and completes the durable job through a new fenced attempt.

The sanitized JSON report is `benchmarks/results/ha/summary.json`. The script
always removes its exact unique project's containers, network and data volumes;
it does not operate on unrelated InferGrid or user resources. Temporary secrets
are deleted. Private diagnostics stay under `.local/` if validation fails.

## Database promotion and fencing

Controller failover is automatic. Database promotion is an explicit operator
procedure; this two-node deployment does not provide consensus-based automatic
database failover. An unreachable primary is **not** proof that it is stopped.

1. Stop/fence the old primary and verify that it cannot serve writes. The exercise
   verifies the exact old container's stopped state before any promotion.
2. Promote the synchronous standby. Set its `synchronous_standby_names` to the
   replacement replica's application name and reload configuration.
3. Rebuild the old primary service from the new primary into a **fresh volume**.
   Never restart the old primary data directory as a writer. Keep its old volume
   fenced for investigation until scoped cleanup is authorized.
4. Wait for the replacement to report `sync` in `pg_stat_replication`, verify one
   writer and one recovering replica, then point the database proxy backend at the
   new writer and restart the proxy. Controllers reconnect automatically.

Synchronous commits block if no synchronous standby is available; this preserves
acknowledged durability at the cost of availability. The exercise restores a
synchronous replica before accepting writes after promotion. A lost commit
acknowledgment remains ambiguous: retry admission with the original idempotency
key and query job state; lease generations fence duplicate/stale results.

## Scope and limits

The Compose exercise proves the reported local failure scenarios. It does not
establish a production availability or latency SLO, network-partition safety for
an unfenced promotion, cross-host storage recovery, backups/PITR, or Kubernetes HA.
The single proxy is itself a failure domain; production needs redundant ingress
and a stable highly available PostgreSQL endpoint. Use managed PostgreSQL or an
operator with real fencing/consensus, TLS and secret management for deployment
across hosts. Clocks must stay synchronized for lease expiry. Scheduling writes
are intentionally serialized by one transaction-scoped PostgreSQL advisory lock.

The bundled database bootstrap account is privileged and the private Compose
network uses authenticated plaintext transport. This is an executable local HA
validation environment, not a claim that production hardening has been executed.
