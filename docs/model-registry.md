# Immutable model registry

An operator places artifacts under a configured root and registers a manifest via
`POST /v1/models` or `infergrid model register --manifest FILE`. The manifest pins
identity, version, size, SHA256, safe relative path, runtime, precision, dimensions,
accelerator estimate, license and provenance. Admission runs structural and real
smoke-inference checks before committing the version. Identical registration is
idempotent; differing metadata for the same version conflicts. An optional
numerical_gate contains bounded public golden inputs/outputs and a maximum error.
Admission recomputes actual inference and rejects versions exceeding that budget.
Generated Iris manifests use the held-out reference probabilities and0.05 budget;
raw failed variants stay in evaluation reports even when admission rejects them.

Workers verify bytes again before loading. Mount artifacts read-only during
execution. Distribute the same artifact bytes to each worker; database metadata
alone does not transfer models. Snapshot indexes hash every included safetensors
file. External ONNX tensor data is intentionally rejected rather than accepting
unhashed companions. An artifact replaced after registration fails its digest.

Compiler-produced ONNX files can use this same validation path. There is no custom
compiler, TensorRT engine adapter, upload server or remote-code execution feature.

`GET /v1/model-registry` adds durable approval/deprecation state, creation and
validation timestamps and the derived artifact format (`npz`, `onnx`, or
`snapshot-json`). Legacy versions have explicitly unknown timestamps.
`GET /v1/model-validations` returns durable successful and rejected validation
events, with digest and bounded reason; rejected bytes never become deployable.

`POST /v1/models/{name}/{version}/state` accepts `{"state":"deprecated"}` or
`{"state":"approved"}`. Approval through the API revalidates bytes. Deprecation
rejects new admission, fails queued work, and prevents expired in-flight leases
from being placed again. An already valid running lease may finish. Re-registering
identical bytes preserves deprecation; it cannot silently reactivate a version.
