# Job lifecycle

```mermaid
stateDiagram-v2
    [*] --> queued: validated admission
    queued --> scheduled: atomic claim
    scheduled --> running: worker acknowledgment
    running --> succeeded: current fenced publication
    running --> retrying: transient failure
    scheduled --> retrying: lost worker or lease
    running --> failed: permanent error or retry exhaustion
    retrying --> scheduled: backoff and compatible placement
    queued --> cancelled: cancellation
    scheduled --> cancelled: cancellation
    running --> cancelled: cancellation
    retrying --> cancelled: cancellation
    queued --> expired: absolute deadline
    scheduled --> expired: absolute deadline
    running --> expired: absolute deadline
    retrying --> expired: absolute deadline
```

Model validation precedes queue admission; there is no cosmetic validating job
state. Model versions are immutable. Invalid input never consumes queue capacity.
Terminal states do not transition. Resource release follows terminal/retry state
atomically. A finish before Start is rejected. Events retain the cause of each
admission, placement, retry, expiration and terminal publication.

An optional `correlation_id` contains 1..128 letters, digits, `_ . : -`; otherwise
the durable job ID becomes its correlation identity. It is returned with the job
and attached to subsequent job events. Client-provided correlation identity is
part of idempotency comparison. Replaying the original request/key returns the
original generated identity.

Tensor jobs may provide `input_artifact: {"path":"inputs.npz","sha256":"…",
"size_bytes":1234}` instead of inline `payload`. Operators provision that file in
the same approved artifact root on the controller and worker. NPZ must contain
only a numeric `inputs.npy`, at most 4 MB compressed and expanded, 1..256 rows and
the pinned feature width. Header bounds are checked before array allocation;
pickle, traversal, mismatched digests and nonfinite values are rejected. Admission
checks the file, then the worker independently verifies it before inference.
The reference crosses gRPC as bounded metadata; the service does not upload or
fetch arbitrary files/URLs. Inline payloads remain limited to 512 KB.
