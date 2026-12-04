# Workers and owned processes

`infergrid worker --id unique-id --target host:50051 --artifacts artifacts` registers
and starts independent polling and heartbeat tasks. Capacity bounds outstanding
leases. Model-compatible requests share a bounded tensor batcher; different
versions wait until the current model has no users before unloading/loading.

Tensor runtime subprocesses load safe artifacts and return validated outputs.
Deadlines bound pipe waits. Only the exact owned child handle is terminated on a
hang; Linux parent-death signaling stops it when the worker is killed. Windows
children observe pipe closure after their current native call returns. vLLM is an
operator-owned server with concurrent HTTP calls; experiments own and clean up
their own server process group. InferGrid never kills external server processes.

`worker drain ID` stops new assignments and lets in-flight tasks finish. SIGTERM
drains with a 30-second shutdown budget. Readiness uses a private heartbeat file;
startup/liveness probes test its age. Heartbeat failures expire sessions and
recover work. Control-plane restart makes disconnected workers re-register.
Initial DNS/HTTP2 connection readiness has a separate 15-second budget before the
five-second registration RPC. Connection timeouts retry, and shutdown intent
persists across retries. This avoids repeatedly abandoning a slow cold connection
before any registration transaction reaches the controller.

Workers advertise a typed runtime/precision matrix in addition to the legacy
precision list. An ONNX precision cannot be borrowed from a vLLM capability.
Reference inference is CPU-only. ONNX registration requires the selected provider
to be available; vLLM precisions come from operator configuration
`INFERGRID_VLLM_PRECISIONS` (default `fp16`, set `gptq` for the validated GPTQ server).
This configuration does not remotely attest a separately managed server's weights.

Fresh heartbeat memory, artifact readability and runtime-temporary disk headroom
can defer placement with structured pressure reasons. Active leases still obey
transactional capacity/memory reservations. Idle reference/ONNX model switching
may credit its single evictable cached model's memory estimate; an external vLLM
server's memory is never credited as reclaimable by closing its HTTP adapter.
These conservative estimates reduce admission risk and cannot guarantee no OOM.
Operators can distinguish ready, busy, degraded, draining and unavailable workers.
