# Delivery and failure semantics

Admission keys deduplicate identical canonical JSON requests. Reusing a key with
different content conflicts. This does not provide exactly-once execution.

Every claim transaction advances a generation and records a worker session, lease
expiration and resource reservation. Start and finish check all four plus deadline
and state. Only a current running lease can publish. Duplicate/stale results are
rejected; retrying work may have executed before the failure was detected.

SQLite WAL with FULL synchronous commits stores requests, pinned model manifests,
results and events. A process restart retains them. Disk destruction still loses
data; there is no replicated store or automatic leader failover. Use local storage,
one service replica and a backup/restore plan. External effects of model execution
are outside the transaction; inference backends should remain side-effect-free.

Worker sessions fence restarted processes. Heartbeat loss, elapsed leases and
session replacement recover assigned work. Execution timeout is an absolute
admission deadline including queue time. Retry delay is bounded exponential
backoff, subject to max_attempts and the same deadline. A network partition can
cause duplicate computation; fencing prevents the stale side publishing afterward.

Cancellation is durable and revokes publication immediately. Heartbeat acknowledgments
tell workers to cancel matching tasks. Already-running tensor kernels may finish;
vLLM cancellation closes the HTTP request, with server-side termination best effort.
No partially streamed response is transparently replayed. Public job APIs expose
final results; the runtime adapter separately supports SSE.
