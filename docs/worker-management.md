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
