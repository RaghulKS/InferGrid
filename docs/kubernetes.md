# Kubernetes

The base is a private, token-authenticated **development** deployment: one
control-plane replica on local persistent storage, two CPU workers, ClusterIP
services, restricted containers, no service-account API credentials and namespace
network restrictions. The CNI must enforce NetworkPolicy for it to have effect.
Worker probes read the recent successful-heartbeat timestamp with a small standard
library process, avoiding expensive runtime imports in every probe. Live testing
found that importing the full worker stack in probes could cause false restarts
under constrained CPU load; stale heartbeat checks remain enforced.
The control plane and workers co-locate because the example artifacts PVC is RWO.
Do not increase control-plane replicas or put SQLite on a network filesystem.

Run in a dedicated local `kind-infergrid` context, never an unrelated cluster:

```sh
kind create cluster --name infergrid
docker build -f deploy/docker/Dockerfile -t infergrid:local .
kind load docker-image infergrid:local --name infergrid
kubectl --context kind-infergrid create namespace infergrid
kubectl --context kind-infergrid -n infergrid create secret generic infergrid-auth --from-file=token=.local/control-token
kubectl --context kind-infergrid apply -k deploy/kubernetes/base
kubectl --context kind-infergrid -n infergrid rollout status deployment/infergrid-control
kubectl --context kind-infergrid -n infergrid rollout status deployment/infergrid-worker
```

Create `.local/control-token` first with a cryptographically random token. Do not
commit it. Init generates a deterministic reference artifact on the dedicated PVC.
For a different artifact, provision the exact same validated files to all workers.

The CPU smoke script checks admission, registration, execution, an owned worker-pod
deletion, scaling, control-plane restart and result persistence. It restricts
destructive operations to `kind-infergrid` and namespace ownership labels. See
`python scripts/kubernetes/smoke.py --help`. Pod deletion under a short workload may
occur after completion; only measured retry/attempt evidence proves interrupted
job recovery. Separate process-level fault tests cover deterministic lease recovery.
`--require-retry` selects the worker from a job's live scheduled/running lease,
deletes that verified pod and fails unless a completed job has multiple attempts.
For a deterministic fault opportunity, the controlled recovery experiment uses a
1000 ms worker batch window and records that setting. Its timing is not a claim
about recovery with the default 5 ms window. Restore the base manifest after this
experiment; test deployments can be scaled to zero while retaining the PVCs.
Executed evidence is in `benchmarks/results/kubernetes/final-snapshot.json` for the
default configuration and `benchmarks/results/kubernetes/active-recovery.json` for
the controlled active-job fault. The latter verifies an active lease before pod
deletion and requires a successful retry. Exact image identities, source revision,
job attempts, batch window and restart results are preserved. Defaults were restored
and only InferGrid CPU deployments were scaled to zero; cluster/PVCs remain available.
GitHub Actions runs the same CPU deployment and smoke script in an ephemeral kind
cluster, using a fresh runtime-generated token. CI success must be observed on the
relevant commit before it is reported as passed.

GPU configuration:

```sh
docker build -f deploy/docker/Dockerfile.gpu -t infergrid:gpu .
kubectl --context YOUR_AUTHORIZED_CONTEXT kustomize deploy/kubernetes/overlays/gpu
```

This overlay requests one allocation-visible NVIDIA GPU for a worker and requires
the NVIDIA device plugin plus `nvidia.com/gpu.present=true` node labeling. It uses
an ONNX Runtime GPU image; it does not install cluster plugins. Verify driver,
CUDA/cuDNN compatibility and actual CUDA inference before claiming execution.
The GPU profile keeps control/artifacts on the same GPU-capable node for RWO
storage. Supply approved RWX/object artifact distribution for a multi-node fleet.
The CPU reference artifact does not prove GPU execution.

For networked production use, replace development cleartext with TLS/mTLS or a
private approved encrypted tunnel. Never publish these ports directly.

References: [security contexts](https://kubernetes.io/docs/tasks/configure-pod-container/security-context/),
[Kustomize](https://kubernetes.io/docs/tasks/manage-kubernetes-objects/kustomization/).
