# Kubernetes on Amarel: executed prerequisite check

The user selected Amarel for all GPU work. An owned five-minute CPU Slurm job
tested the installed Apptainer path before attempting a private Kubernetes
deployment. [Sanitized results](../benchmarks/results/gpu/kubernetes-preflight/result.json)
retain the actual exit codes and policy error. No shared host configuration changed.

User namespaces work. Apptainer's fakeroot-network invocation fails with an
explicit administrator permission requirement: this account may use only
`--network=none`. There are no configured subordinate UID/GID ranges. The host
also exposes hybrid cgroup v1/v2 rather than a delegated pure-v2 hierarchy.
The separate Alpine fakeroot shared-library failure is image-specific and is
not presented as the networking blocker.

The documented [HPK](https://github.com/CARV-ICS-FORTH/HPK) route requires approved
fakeroot container networking and routable CNI addresses. Ordinary
[rootless K3s](https://docs.k3s.io/advanced#running-rootless-servers-experimental)
requires cgroup-v2 delegation. Those prerequisites are unavailable in the tested
configuration. An administrator-provided GPU Kubernetes service or approved
network/cgroup setup is required to validate that deployment here.

GPU Slurm inference, including multiple independent devices, remains a distinct
execution path. Neither the Slurm jobs nor the local CPU Kubernetes cluster count
as an executed GPU Kubernetes pod. The [GPU validator](gpu-kubernetes.md) is ready
for an approved context; its actual GPU execution requirement stays open.

Under the original brief's sections 18/19/35, this GPU Kubernetes run is a
conditional stretch. The mandatory alternative has executed: current local CPU
Kubernetes recovery, validated GPU scheduling manifests and real distributed
Amarel GPU workers, including two physical A100 devices. The verified-key
[hybrid authentication probe](../benchmarks/results/gpu/hybrid-path-preflight.json)
failed, so the explicitly permitted in-allocation controller/worker alternative
was used. These remain separate demonstrations, not an integrated cross-network
hybrid claim. Unsupported privilege, networking or host-policy changes are not
required or authorized to deliver the complete core fallback.
