# GPU Kubernetes validation

Actual GPU Kubernetes inference and recovery **passed on 2026-12-07** on a
single NVIDIA GeForce RTX 2060 (6 GiB) in an isolated Ubuntu 24.04 WSL2/K3s node.
The Amarel policy restriction remains unchanged; this is a separate local test.

Evidence: [`kubernetes-rtx2060`](../benchmarks/results/gpu/kubernetes-rtx2060/).

| Check | Observed result |
| --- | --- |
| Device-plugin allocation | One allocatable `nvidia.com/gpu`; worker requests/limits one device |
| Default 5 ms batching | Authenticated API/gRPC job succeeded on the verified CUDA worker |
| CUDA execution | 10 CUDA kernel events and one CPU node event in each retained pod probe |
| Numerical correctness | CUDA outputs matched CPU within absolute tolerance 0.0001 |
| Pod replacement | New pod UID, real CUDA profile and successful API inference |
| Active lease recovery | Attempt 1/generation 1 → attempt 2/generation 2 on replacement worker |
| Restored defaults | Fresh successful GPU inference after restoring the 5 ms batching window |

The active fault uses a **1000 ms test batching window**. The validator resolves
the host-local CRI task, verifies container ID, pod UID and process cgroup, pauses
that exact process from the owning Linux host, then force-deletes its Kubernetes
pod. This proves active-lease loss/retry, not interruption of a running GPU kernel.
An initial deletion race let the tiny fixture finish; those unsuccessful fault
attempts were rejected rather than counted as recovery evidence. A 5000 ms
diagnostic setting was rejected by the worker's supported 0..1000 ms bound.

ONNX Runtime 1.26.0 with CUDA 12 libraries was used for Windows driver 555.99.
The runtime container is the retained release base plus the tested inventory
correction. Source hashes, source patch, derived-image recipe and actual image
IDs are retained; these experiments are not relabeled as an unchanged final
release-commit image. WSL's older NVML returned invalid UTF-8 for the GPU name;
the inventory fallback queries the single visible CUDA device without replacing
the allocation UUID/memory checks. This is single-node development evidence,
not multi-node GPU networking or a production availability claim.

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

That historical discovery was on the first laptop. The RTX 2060 continuation
above closes local GPU-pod validation; no shared Amarel node was changed.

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

The GPU Dockerfile accepts `ONNXRUNTIME_GPU_VERSION` as a build argument; its
default remains `1.32.0`. Select a runtime whose CUDA requirements match the
actual host driver. For the RTX 2060 laptop's driver 555.99, the local
compatibility build uses `--build-arg ONNXRUNTIME_GPU_VERSION=1.26.0`, whose
published package metadata requests CUDA 12 libraries. The 1.32.0 package's
extras request CUDA 13 libraries. Record the image ID, actual installed library
versions, and executed validation evidence for any override; changing the
runtime version alone does not establish GPU validation.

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

## Reproduce the RTX 2060 checks

Use an isolated Linux/WSL2 GPU node with the Windows-provided CUDA driver,
NVIDIA Container Toolkit and device plugin. Do not install a Linux display
driver inside WSL. The executed versions are listed in the retained provenance.
The K3s API was bound to the private WSL node address with TLS/authentication;
pods must be able to reach that address. No Windows firewall or port-forward
exceptions were added. Keep kubeconfig and token files private.

Build the normal base image, then the compatible GPU image:

```sh
docker build -f deploy/docker/Dockerfile -t infergrid:local .
docker build --build-arg ONNXRUNTIME_GPU_VERSION=1.26.0 -f deploy/docker/Dockerfile.gpu -t infergrid:gpu .
```

Import both images into the owned cluster runtime. Apply the GPU overlay with
an authentication secret and provisioned storage. For WSL's single-device
allocation, the executed worker sets `CUDA_VISIBLE_DEVICES=0`; verify exactly one
CUDA-visible device and a real device-plugin reservation. The retained deployment
manifest records the image override used in this run. The GPU worker now uses
`Recreate` rollouts so the old pod releases the sole GPU before replacement.

Run the standard validator as documented above with `--restart-worker`.
For the additional controlled fault, configure `--batch-wait-ms 1000` on the
owned worker, wait for rollout and run from the owning Linux node:

```sh
uv run python scripts/kubernetes/gpu_validate.py --context APPROVED_CONTEXT --restart-worker --interrupt-worker --local-cri-endpoint unix:///run/k3s/containerd/containerd.sock --output .local/gpu-active-recovery.json
```

This optional fault command requires host-local CRI access; it rejects mismatched
pod/container/process identity. Restore `--batch-wait-ms 5`, wait for rollout,
and rerun the standard validator. Retain raw profiles and job records before
scaling owned deployments to zero. No other cluster's resources may be used.
