# Kubernetes and SLURM topology

Local Kubernetes owns admission, durable queue state and observability. Remote
SLURM allocates GPU resources; InferGrid workers execute inside those allocations.
These are distinct schedulers: Kubernetes places pods; InferGrid places jobs;
SLURM grants the university hardware allocation.

Use a verified private route or authorized SSH forwarding for worker gRPC access.
Bind forwards to loopback and record exact InferGrid-owned forward processes in
the ownership manifest. Never expose worker control ports publicly. TLS secures
direct network transport; a correctly configured approved SSH tunnel can protect
loopback traffic. A remote compute node's loopback is not the login node's
loopback: test connectivity inside the allocation before claiming hybrid use.

If compute-node routing to the local control plane is prohibited, run a separate
control plane and workers inside the authorized SLURM allocation and retrieve
sanitized results afterward. Report this as two separate demonstrations, not an
integrated hybrid deployment. No Kubernetes or privileged runtime installation
on shared university nodes is required or authorized by this example.

GPU Kubernetes manifests, CPU Kubernetes execution and SLURM GPU execution are
separate validation categories. Only actual executed evidence changes status.

The retained [compute-to-login prerequisite check](../benchmarks/results/gpu/hybrid-path-preflight.json)
used a verified pinned SSH host key and failed noninteractive authentication.
No account authorization, public listener or shared network policy was changed.
This is evidence for the tested path only. The delivered deployment uses the
original brief's permitted alternative: real CPU Kubernetes locally, plus a real
authenticated control plane and GPU workers inside owned Slurm allocations.
