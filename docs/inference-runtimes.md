# Inference runtimes

All backends implement `infer_batch(payloads) -> results` and `close()`. Each tensor
result is `{"outputs": [[...]]}` with rows associated with the original request.
Inputs are `{"inputs": [[feature, ...], ...]}`. Public inline admission is bounded to 256 rows;
a combined runtime batch permits at most 16384 rows and 128 requests.

- `reference`: NumPy dense linear classifier with stable softmax. Real CPU math,
  deterministic development artifact, no GPU claim and no task-quality claim.
- `onnx`: actual ONNX Runtime session. `CPUExecutionProvider` by default;
  `CUDAExecutionProvider` when installed and successfully initialized. A requested
  provider cannot silently fall back during session creation. Selected provider
  does not prove every graph operator executes on GPU. ORT owns its graph kernels.
  `INFERGRID_ORT_THREADS=1` defaults to constrained CPU execution; 1..128 supported.
- `vllm`: actual completions API adapter to an operator-managed local vLLM server.
  `INFERGRID_VLLM_URL` defaults to `http://127.0.0.1:18080/v1`; plaintext endpoints
  must be loopback. HTTPS endpoints can use the trusted service configuration.
  Optional token comes from `INFERGRID_VLLM_TOKEN`. Requests cannot choose a server
  or model. A validated snapshot index pins the served name and local file hashes.

vLLM payloads accept prompt, max_tokens (1..2048), temperature (0..2), and seed.
`VllmRuntime.stream` yields SSE chunks; closing its generator closes the HTTP
response. It does not replay partial responses after failures. The job API only
persists final generation output; SSE is a runtime-level interface. Keep vLLM
microbatch size at one: independent requests reach vLLM concurrently, and vLLM
owns continuous token batching, KV-cache management and PagedAttention.

Use a local snapshot, `trust_remote_code=False` (vLLM default), an explicit served
model name, loopback binding, a bounded model length and a supported GPU precision.
Discover allocated GPU capability before selecting a model/quantization format.
Installing this package does not install or launch vLLM. No vLLM GPU validation
is implied by adapter unit tests.

Sources: [ONNX Runtime providers](https://onnxruntime.ai/docs/execution-providers/),
[vLLM serving](https://docs.vllm.ai/en/stable/serving/openai_compatible_server/).
