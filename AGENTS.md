# InferGrid

Project work only. Do not create interview, employer, application, or resume materials.
All commits must use author and committer `RaghulKS`, email
`163767982+RaghulKS@users.noreply.github.com`. Never add co-author trailers.
Keep user-facing updates very short.

Use Python 3.12+, SQLite WAL for the local baseline or PostgreSQL for HA, typed gRPC
worker transport, FastAPI admission, immutable validated artifacts, and fenced leases.
Never claim GPU/Kubernetes validation without execution evidence.
Keep credentials, private cluster details, SSH sockets and local ownership state out of Git.
Touch only InferGrid-owned resources. Never cancel jobs by account or kill by process name.

Validation: `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`.
Regenerate protocol bindings with `uv run python scripts/generate_proto.py`.
Record evidence and remaining work in docs/progress.md and .local/execution-state.json.

## Shared implementation contract

`src/infergrid/contracts.py` owns Pydantic models. Public tensor payloads are
`{"inputs": [[float, ...], ...]}`; text payloads are `{"prompt": "...", "max_tokens": N}`.
`ModelManifest` includes id, version, runtime (`reference`, `onnx`, `vllm`), path,
sha256, size_bytes, precision, input_width, output_width, memory_mb, accelerator,
license, provenance. Paths are relative to the configured artifact root.
`JobRequest`: model, version, payload, priority, timeout_s, max_attempts, memory_mb,
accelerator, precision. Job lease carries job_id, generation, worker_id, model
manifest, payload, deadline. Worker sessions are issued by registration; heartbeat,
acquire, start, finish, and drain require the session. Job state mutations and
reservations must be transactional. Stale sessions and generations are rejected.

`artifacts.validate_manifest(manifest, root)` returns the manifest after integrity,
safe-path, format and smoke checks; raises ValueError on rejection.
`runtimes.load_runtime(manifest, root, provider="CPUExecutionProvider")` returns
an object with `infer_batch(payloads: list[dict]) -> list[dict]` and `close()`.
`batching.DynamicBatcher(runtime, max_size=8, wait_ms=5, capacity=64)` exposes
`await submit(payload, deadline=<monotonic timestamp>)` and `await close()`.
Only compatible jobs share a batcher (one immutable model/provider per instance).
Optional runtime dependencies must be lazy imports. No pickle or remote code.
