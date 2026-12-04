# Dynamic batching

`DynamicBatcher` aggregates compatible requests for one immutable model/provider.
The worker must keep different model versions, precisions and providers in separate
instances. Input tensors have fixed feature width; only the number of rows varies.
The runtime concatenates input rows, executes once and splits outputs by each
original request's row count. There is no padding or cross-model batch mixing.

Defaults: 8 requests, 5 ms formation window, 64 queued requests. A full queue raises
`asyncio.QueueFull`. The earliest deadline shortens the formation window. Cancelled
or expired queued requests are removed from execution; result demultiplexing keeps
the surviving associations intact. Runtime exceptions fail every request in that
execution batch. Invalid input should be rejected at admission, before batching.

Execution runs outside the async event loop. A timeout suppresses the response;
Python cannot stop a native inference call already running in a thread. The worker
process supervisor must terminate an InferGrid-owned runtime process for hard
execution isolation. `close()` rejects queued work, waits for the active batch and
then releases the runtime. It is graceful shutdown, not a hard kill.

Prometheus histograms expose actual batch size, batch formation seconds and batch
execution seconds. The formation metric excludes the native call. Raw end-to-end
client latency must be measured separately; overlapping component timers must not
be added as an exact latency decomposition.

Static batching sends a prebuilt group. Dynamic microbatching waits briefly to form
a group. vLLM continuous batching schedules active tokens internally; InferGrid
does not replace that scheduler. Compare max_size=1/wait_ms=0 against configured
microbatching at the same workload, thread count, concurrency and warmup.

Formation also stops at 16,384 combined tensor rows, preserving the next request
for the following batch. Thus 128 valid 256-row requests become two batches while
keeping all associations. `infergrid_batch_queue_seconds` records each request's
full wait before execution, separately from the first request's formation window.
