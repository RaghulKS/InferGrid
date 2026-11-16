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
