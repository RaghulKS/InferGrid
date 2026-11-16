# Scheduling

Workers pull work over gRPC. A transaction checks all live, nondraining candidates
against runtime, precision, accelerator, available slots and reserved memory. The
selected caller claims a job only if it wins the policy score. Reservations are
the sum of active scheduled/running jobs; they are released by state transition.
One logical worker per CUDA-visible device prevents competing ownership records.

Policies: FIFO baseline; least loaded normalized by capacity; GPU memory best fit;
default locality, then normalized load, then remaining memory. Non-FIFO queues
combine priority with one aging point per five seconds. Ties are deterministic.
Structured events include eligible/rejected workers, rejection reasons and policy.

Worker memory budgets use 80% of initial free RAM/GPU memory and respect cgroup
RAM limits. Requested/model estimates are conservative, not guaranteed actual
peak usage. Other processes can consume memory later; runtime failures are bounded
and retried where transient. One cached tensor model per worker avoids accumulating
unreserved model weights. Current telemetry is observable but not an online
memory predictor. GPU memory reservations are estimates, not CUDA allocator quotas.

Kubernetes places worker pods and reserves devices. InferGrid places inference
requests among registered workers. Those are separate schedulers.

`scripts/scheduler_experiment.py` compares four policies on explicitly simulated
logical workers. Its virtual completion times are model assumptions; actual
scheduler call durations are measured. It establishes no physical fleet scale.
