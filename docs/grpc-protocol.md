# Worker protocol

Source: `proto/infergrid/proto/control.proto`. Regenerate using
`uv run python scripts/generate_proto.py`; CI checks no generated-code drift.

Register advertises typed allocation/capacity fields and bounded inventory JSON.
Field 8 adds a typed runtime-to-precision map. New controllers accept the older
flat precision list when the map is absent; new workers supply the matrix so
support from one backend cannot authorize another backend's precision.
Its returned random session fences earlier incarnations of the same worker id.
Heartbeat refreshes liveness and current leases, reports model locality/telemetry,
and returns task revocations. Acquire returns a typed lease or available=false;
workers wait 50 ms when idle. Start acknowledges execution. Finish publishes
one result or classified error. Drain prevents further claims.

Every RPC has an explicit client deadline and a 2 MB message bound. Database work
runs in threads so lock contention cannot block grpc.aio heartbeats. Both the
HTTP and gRPC services require the configured bearer token. TLS cert/key provide
server identity; workers use a configured CA. Insecure cross-host transport is an
explicit private-network/SSH-tunnel mode, not a public deployment default.

Reconnects re-register and fence older sessions. Finish retries transient network
errors at most three times; if its acknowledgment is lost, a duplicate publication
is rejected and the persisted result remains authoritative.
