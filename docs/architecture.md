# Architecture

Client → FastAPI admission → SQLite WAL transactions → gRPC pull scheduler →
worker session → validated immutable artifact → runtime/batcher → fenced result.

One control-plane service owns the database on local persistent storage. SQLite
`BEGIN IMMEDIATE` serializes claims and reservations; use one replica, never NFS.
This is a deliberate modest-scale baseline, not a highly available control plane.
Workers are independent processes. They share no database and use bounded gRPC
messages and deadlines. At-least-once execution, idempotent admission and fenced
publication do not imply exactly-once execution.

Workers advertise allocation-visible resources. Claims require runtime, precision,
accelerator, capacity and conservative memory compatibility. Deadline and heartbeat
expiration recover reservations and retry eligible jobs with bounded backoff.
Worker session tokens fence restarts; lease generations fence reassigned work.
Cancellation prevents publication but cannot undo completed external computation.

Artifacts are operator-provisioned under one approved root; registration validates
integrity, paths, formats, numerical shapes and smoke inference. Never load pickle
or trust remote model code. Runtime processes are trusted service code; structural
model checks do not provide a sandbox for hostile native parser vulnerabilities.

Loopback development transport is explicitly restricted. Networked deployment
requires bearer authentication and TLS or an approved private SSH tunnel. Public
unauthenticated worker endpoints are prohibited. Kubernetes has one persistent
control plane and separate CPU/GPU worker profiles; SLURM is a separate adapter.

Inference uses a numerical reference runtime, actual ONNX Runtime tensor inference,
and a vLLM server adapter. Tensor microbatching belongs to InferGrid; continuous
token batching and KV-cache management belong to vLLM.

An optional PostgreSQL mode serializes shared queue mutations with a
transaction-scoped advisory lock while serving independent read snapshots.
Multiple controllers can admit/claim/publish through a proxy. The
[HA decision](decisions/002-postgresql-ha.md) and retained failure experiment
separate automatic controller routing from safely fenced operator database
promotion. SQLite remains the single-controller local development deployment.
