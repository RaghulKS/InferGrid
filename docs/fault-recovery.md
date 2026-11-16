# Fault experiments

`infergrid demo` creates exact owned control-plane/worker PIDs, queues real
numerical inference, waits for running state and kills only its designated worker.
It measures heartbeat detection, retry delay and successful re-execution. Initial
failure occurs during model loading, not an interrupted long GPU kernel. Raw
events and results are retained in recovery.json. Cleanup uses exact Popen handles.

Store tests inject clock movement to deterministically cover heartbeat/lease
expiry, session restart, stale and duplicate result rejection, cancellation races,
retry exhaustion, deadlines, queue overflow and concurrent claim capacity.
These are unit/integration fault models; they are not hardware outage tests.

The isolated kind smoke deletes an owned worker pod, scales workers and restarts
the control plane, then checks retained results and fresh inference. A pod deletion
proves replacement; only an observed attempts>1 proves a specific job retried.
No long-term uptime/SLO, transparent streamed-response recovery, replicated
control-plane availability or real GPU OOM recovery claim is made without evidence.
