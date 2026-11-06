# Artifact validation

`ModelManifest` pins model/version, runtime, relative path, SHA-256, file size,
tensor widths, precision, memory estimate, license and provenance. The registry
must reject changed contents under an existing version. Store model files under
an operator-controlled artifact root; workers need the same pinned bytes.

`validate_manifest` verifies path containment, file existence, exact size and hash,
format compatibility, structural loadability and real smoke inference. Runtime
load verifies integrity again. Absolute paths, drive paths, traversal, escaping
symlinks, pickle checkpoints and object NumPy arrays are rejected. NPZ expanded
size is capped at 10 MB. ONNX external data is deliberately unsupported, including
external tensors in nested graphs and functions, so the manifest covers every
model byte. Publish a self-contained ONNX file instead.

Tensor backends require a dynamic leading batch dimension, a single float input,
matching feature/output widths and finite numeric outputs. INT8 and FP16 manifests
must contain the corresponding tensor precision. Unavailable execution providers
fail explicitly. Hash/shape/smoke checks do not establish task accuracy: evaluation
quality gates are a separate, stricter stage.

vLLM manifests point to a JSON snapshot index:

```json
{"model":"pinned-served-name","files":[{"path":"snapshot/model.safetensors","sha256":"<64 hex>","size_bytes":123}]}
```

Every listed file is contained and integrity checked; only safetensors and known
tokenizer/config file extensions are accepted. A snapshot must include safetensors.
The operator must launch the matching local snapshot with remote code disabled.
The adapter verifies the advertised served name and performs real generation.
This is operator trust, not remote cryptographic attestation of the server weights.

Native model parsers are not a security sandbox. Keep artifacts operator-controlled,
dependencies patched, containers unprivileged and resource limits applied. Digest
checking cannot prevent a malicious writer changing a file after validation; the
artifact root must not be writable by clients or untrusted model submitters.
