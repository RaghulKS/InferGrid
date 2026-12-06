# GPU Kubernetes validation

Real GPU Kubernetes execution remains **unvalidated**. SLURM CUDA evidence and
CPU kind evidence do not establish CUDA execution under Kubernetes.

This is a **conditional stretch** experiment. The original brief explicitly
accepts real CPU Kubernetes plus GPU manifests and actual Amarel inference when
no authorized GPU Kubernetes service is available. That mandatory fallback has
executed, including current CPU pod recovery and two physical Amarel GPUs.
The blocked stretch does not prevent core delivery. See the
[Amarel policy check](amarel-kubernetes.md) and [current scope](remaining-requirements.md).

## Local hardware discovery (2026-12-06)

- Windows `Win32_VideoController`: Intel Iris Xe only; no NVIDIA adapter or
  `nvidia-smi` executable.
- WSL Ubuntu: `/dev/dxg` exists, but no NVIDIA `nvidia-smi` or WSL `libcuda`.
- Docker lists an NVIDIA runtime. The actual InferGrid-owned disposable
  `docker run --rm --name infergrid-gpu-discovery --gpus all --network none ...`
  probe failed before startup: `WSL environment detected but no adapters were found`.
  No probe container remains. A runtime entry alone is not GPU hardware evidence.
- No global Kubernetes context is configured. The project-owned kind kubeconfig
  provides CPU Kubernetes only; no other project's cluster was accessed.

An authorized NVIDIA Kubernetes cluster/namespace is required to finish this
validation. No GPU cluster was provisioned and no shared Amarel node was changed.

## Prerequisites

The operator must already provide a Linux NVIDIA GPU node, a compatible driver,
NVIDIA container runtime and device plugin, persistent storage, and an authorized
InferGrid namespace. The overlay requires the `nvidia.com/gpu.present=true` node
label, normally supplied by GPU Feature Discovery. The control plane and worker
share the artifact PVC and run on the same GPU node. The control plane itself
does not reserve a GPU. The worker requests and limits exactly one
`nvidia.com/gpu` resource and uses `CUDAExecutionProvider`.

Build the base and GPU images using `deploy/docker/Dockerfile` and
`deploy/docker/Dockerfile.gpu`, then make those images available to the approved
cluster. The GPU overlay generates the real ONNX Iris artifacts during init;
the base CPU overlay only generates a reference artifact. Apply
`deploy/kubernetes/overlays/gpu` only to the approved project namespace, with its
authentication secret and suitable storage already configured. Do not install
drivers or device-plugin DaemonSets on a shared cluster as part of validation.

## Run

Keep the actual kubeconfig, token and ownership record under `.local/`, outside
Git. Record the verified ownership in `.local/gpu-kubernetes-ownership.json`:

```json
{
  "context": "APPROVED_CONTEXT",
  "namespace": "infergrid",
  "namespace_uid": "UID_FROM_THE_OWNED_NAMESPACE",
  "worker_deployment_uid": "UID_FROM_THE_OWNED_WORKER_DEPLOYMENT"
}
```

```powershell
$env:KUBECONFIG = "$PWD/.local/approved-gpu-kubeconfig"
$env:INFERGRID_TOKEN_FILE = "$PWD/.local/control-token"
uv run python scripts/kubernetes/gpu_validate.py --context APPROVED_CONTEXT --restart-worker
```

The validator verifies namespace/deployment UIDs, the pod's ReplicaSet controller
chain, readiness, GPU resources, the allocated visible CUDA device, and real
CUDA kernel events. It invokes InferGrid's CUDA runtime inside that worker pod,
then registers the immutable CUDA manifest and submits an authenticated API
job, checks its executing worker and compares output to a CPU baseline.

The raw ORT kernel profile is from a **separate session in the same worker pod**;
it does not instrument the long-running worker's own session. The API job proves
the registered CUDA worker executes the request; the separate profile proves
that the artifact has CUDA kernels in that pod. Both facts are reported explicitly.

`--restart-worker` deletes only the UID/controller-verified worker pod and checks
inference on its replacement. It proves post-restart recovery, not an interrupted
job's retry. It does not delete nodes, namespaces, deployments or clusters.
Successful evidence is written to `.local/gpu-kubernetes-evidence.json` only after
all requested checks pass. Mock-based tests exercise guardrails, not GPU hardware.

## Official access routes and references

Rutgers' public research-computing documentation describes GPU HPC resources;
the reviewed sources do not establish an existing user-authorized GPU Kubernetes
namespace. Amarel access alone does not establish Kubernetes authorization.
[Rutgers research computing](https://it.rutgers.edu/research-computing/amarel/).

Nautilus is an external research Kubernetes option. Its access guide requires
institutional CILogon authentication and membership in an administrator-approved
namespace. No account, namespace entitlement or Rutgers-specific approval was
verified here. [NRP access](https://nrp.ai/documentation/userdocs/start/getting-started/).

Resource scheduling and GPU prerequisites follow the
[Kubernetes GPU guide](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)
and [NVIDIA device-plugin documentation](https://github.com/NVIDIA/k8s-device-plugin).
