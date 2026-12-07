# Progress

## RTX 2060 laptop continuation (2026-12-07)

**Final hardware result:** real GPU Kubernetes inference, pod replacement,
controlled active-lease recovery, and restored-default inference all passed on
the RTX 2060. Evidence is in `benchmarks/results/gpu/kubernetes-rtx2060/`.
Each retained pod probe recorded 10 CUDA kernel events and CPU numerical
agreement within 0.0001. The controlled fault pauses only the UID/container/
cgroup-verified local CRI worker task during a 1000 ms batching window, deletes
its pod, and verifies attempt/generation 1→2 on the replacement. It does not
interrupt a running GPU kernel. Normal 5 ms batching was restored and rechecked.
The GPU overlay uses Recreate rollouts to avoid demanding a second GPU during
single-worker updates. Full Linux validation, including real PostgreSQL Docker
integration: 170 passed, zero skipped/failed. The setup chronology below records
earlier blockers; it is superseded by this result. Amarel policy is unchanged.

Cloned release source `d04c84a82eb92e2b7a9b28b5de175051f730c7ce` on the
second laptop to finish actual GPU Kubernetes validation. Windows 10 Home 22H2
(build 19045) detects an NVIDIA GeForce RTX 2060 with 6144 MiB VRAM and Windows
driver 555.99. Firmware virtualization is enabled; the host has approximately
16 GiB RAM. This is host discovery, not CUDA inference or GPU pod evidence.

The machine initially had no usable WSL installation, Docker, or Kubernetes
tools. The Windows WSL installer completed successfully and enabled
`Microsoft-Windows-Subsystem-Linux` and `VirtualMachinePlatform`; its output
explicitly requires a Windows reboot before the changes take effect. No reboot
was initiated. Installer logs, ownership, and continuation state are under
`.local/` and excluded from Git. Amarel was not accessed.

Local Windows baseline: 157 tests passed, zero failed, with the optional
PostgreSQL test module skipped because this environment does not include that
extra/service. This is not a rerun of the previous release's full PostgreSQL/CI
qualification. Ruff lint and formatting passed. The JUnit receipt is retained
at `.local/rtx2060-baseline-tests.xml`.

Before reboot, Docker Desktop 4.102.0 was installed successfully via winget in
per-user mode with the WSL2 backend. The official kubectl v1.37.3 Windows client
was SHA256-verified and installed under `.local/bin/`. WSL reports version
3.0.5.0 with kernel 6.18.58.1-1. Container engine startup and GPU access remain
pending the required reboot; installed clients do not establish runtime evidence.

After reboot, the hypervisor was confirmed active. Docker Desktop's initial WSL
registration stalled; its exact processes were stopped after graceful shutdown
failed. An isolated `InferGrid-GPU` Ubuntu 24.04 WSL2 distribution was imported
from the official SHA256-verified root filesystem. Docker Engine 29.1.3 and
NVIDIA Container Toolkit 1.20.2 were installed only inside that distribution.
A disposable `ubuntu:24.04` container with `--gpus all --network none` successfully
reported the physical RTX 2060; this establishes container GPU visibility, not
an inference result. The local receipt is `.local/container-gpu-probe.txt`.

K3s v1.37.3+k3s1 reports the owned node Ready. Its initially localhost-bound API
prevents system pods from reaching the API service. Automatic approval review
rejected changing the API binding to all interfaces because of broader network
exposure. Approval was requested for binding specifically to the private WSL
address instead, retaining TLS/authentication and adding no Windows port-forward
or firewall exceptions. No API binding change has been made while that question
is pending. Clean-source CPU/GPU image builds and isolated validation environment
preparation continue independently. GPU Kubernetes inference remains unvalidated.

Both GPU images built. The default ONNX Runtime 1.32.0 image resolves CUDA 13
libraries; a separate `infergrid:gpu-cuda12` image uses ONNX Runtime 1.26.0 for
the installed Windows driver. The GPU Dockerfile now supports an explicit
runtime-version build argument while retaining its default.

The initial CUDA numerical probe reached inference but failed on malformed
UTF-8 returned by NVML's device-name query under the older WSL driver. Inventory
now falls back to the CUDA driver name query only for that decoding error,
rechecking the exactly-one-visible-device requirement. The allocation UUID
mapping and memory checks remain intact; the regression suite includes malformed
NVML text. With the current inventory source mounted read-only into the disposable
container, real ONNX output matched the CPU baseline at absolute tolerance 0.0001
and the ORT profile recorded 10 CUDA kernel events plus one CPU node event.
This is explicitly **Docker container evidence, not Kubernetes pod evidence**.
The local JSON receipt includes the raw profile; no pod recovery is claimed.

Next: after the user restarts Windows, verify WSL2 and CUDA visibility, provision
an isolated InferGrid Linux/container/Kubernetes environment, then run
`scripts/kubernetes/gpu_validate.py --restart-worker` against its UID-verified
resources. Preserve real kernel profiles, API inference, and replacement-pod
evidence before changing the GPU Kubernetes validation classification.

## Current working-tree reconciliation

The v1.0.0 core scope and permitted hardware fallback are validated. Retained evidence includes:

- Committed core/tooling: 164 local tests passed with zero skips, including real
  PostgreSQL integration. Lint, formatting, typing and offline docs checks pass.
  Separate privacy/source-archive review and the CPU dependency audit pass.
  Current CPU Kubernetes and [GitHub CI](https://github.com/RaghulKS/InferGrid/actions/runs/47744621096)
  passed, including all 164 tests, real PostgreSQL, alerts and history scanning.

- Real CPU scaling/policy/locality/overload: 21 scenarios, 624 offers, 556 verified
  successes and 68 expected admission rejections. The shared-host results do not
  show consistent scaling or locality improvements. A separate one-CPU/512 MiB
  deployment completed 32/32 requests; the final Windows pipeline smoke also
  completed 32/32 without claiming those container limits.
- Two actual public-data ONNX configurations, immutable validated outputs and an
  intentionally failing numerical gate. Registry lifecycle/history, correlation
  IDs, safe input references, fresh resource health and typed runtime/precision
  capabilities are implemented. Review fixes for deprecated retry placement and
  idle cached-model switching have focused regression coverage.
- Actual A100 FP16/GPTQ-Int8 comparison and pinned public-corpus likelihood;
  perplexity ratio 1.00432 passed the 1.15 gate. Published quantized weights were
  loaded, not locally quantized. GPTQ was slower in these small sequential runs.
- Actual allocated GPU worker OOM: two bounded failed attempts, then a successful
  healthy ONNX request, with CUDA kernel evidence and no lost jobs. This is not
  hardware loss or GPU Kubernetes recovery.
- Two distinct physical A100-PCIE-40GB devices executed real distributed CUDA
  inference from pinned source `07778d8`: 128 jobs at one worker and 128 at two,
  per-device kernel proof, overlapping execution intervals and placement 93/35.
  The 1e-4 CPU correctness gate passed. Throughput declined from 57.61 to 18.90
  RPS; this is a negative scaling result, not an inferred multi-GPU speedup.
- Current CPU Kubernetes active retry, three-worker scaling, persistent controller
  restart and fresh inference passed in `current-active-recovery.json`.
- Local two-controller/synchronous-PostgreSQL failover: 5/5 jobs, automatic
  controller proxy recovery in 2.968 s, fenced operator-driven database promotion
  and replica restoration in 18.617 s. No duplicate valid results or lost jobs.
- Seventeen passing CPU fault cases: 43 unique accepted IDs, 41 successes and
  2 expected terminal failures, 51 lease attempts, zero lost/unfinished IDs and
  zero duplicate accepted publications. Exact kernel counts are not inferred.
- Live observability: 139 CPU jobs, actual new series/scrapes, 55 accepted panel
  queries across nine dashboards, and separately retained real GPU/generation
  telemetry. Promtool passes seven CPU alert categories on observed-source
  virtual-time fixtures; the actual GPU trace remains below its pressure threshold.
- All 19 figure topics are rendered with input hashes. Logical fleet runs cover
  3/10/100 descriptors and four policies; service/resource outcomes are explicitly
  simulated. Seven flow diagrams cover 14 topics, and offline docs checks pass.

Evidence and precise limits are indexed in [remaining-requirements.md](remaining-requirements.md),
[capabilities.md](capabilities.md), [engineering-report.md](engineering-report.md),
[cpu-experiments.md](cpu-experiments.md), [fault-experiments.md](fault-experiments.md)
and [observability.md](observability.md). These runs preserve their separate
executed-source hashes; they are not relabeled as a later release commit.

The mandatory Kubernetes/GPU fallback is satisfied: current CPU Kubernetes,
validated GPU manifests and real Amarel GPU control/worker execution remain
separate and accurately labeled. The verified-key hybrid authentication probe
failed; the original brief permits the executed in-allocation fallback. Actual
GPU Kubernetes was conditionally blocked at that release boundary by the
[Amarel policy/prerequisite check](amarel-kubernetes.md). The subsequent RTX 2060
result above closes local GPU-pod validation without changing HPC restrictions.
The complete original qualification
receipt is in `benchmarks/results/validation/release-qualification-v1.json`.
All 14 owned Slurm allocations are finished (0.55417 allocated GPU-hours including
failed diagnostics); no inference jobs, containers or forwards remain running.
The dedicated authenticated SSH connection is preserved; local model storage and
environments remain available. Private live ownership stays outside Git.

## Original prerelease execution record (2026-12-06; historical)

Started from an empty Windows directory. Created the repository under verified
RaghulKS ownership and a dedicated independently authenticated SSH connection.
All commits use RaghulKS as author/committer, without co-author trailers.

- Full CPU suite: 86 passed, zero failed/skipped, 30.02 seconds. Lint, formatting,
  mypy with untyped bodies and generated-protocol consistency passed.
- Actual local service: 600/600 requests in the final reader-concurrency experiment.
  Owned worker termination detected in 2.39 seconds; result recovered on attempt 2
  in 15.29 seconds. This interrupted model loading, not a long GPU kernel.
- Kubernetes 1.34: ten jobs, observed active lease before forced pod deletion, one
  measured retry, scaling to three workers, persistent control restart, worker
  restart and fresh cold inference. Default-window smoke passed separately. The
  controlled retry test uses a 1000 ms batch window, not the default 5 ms.
- Actual A100 40GB: ONNX FP32/FP16 numerical checks, observed CUDA kernel events,
  batch sizes 1/8/32/128, dynamic batching, raw latency samples and NVML telemetry.
- Actual vLLM 0.34/Qwen2.5-0.5B FP16: sync/async generation, real gRPC/queue worker
  publication, 72/72 streaming requests across concurrency 1/4/8, raw SSE chunks,
  token usage, TTFT and device-memory samples. Startup 143.58 seconds.
- Live Prometheus/Grafana: real service jobs, both scrape targets, nine dashboards,
  datasource queries and all nine measured quantization gauge values checked.
- No known CPU/dev dependency vulnerabilities at audit time. CI history secret
  scanning passed. Public evidence was checked against configured secrets and
  private identifiers. Native parsers remain within a trusted-operator boundary.
- All seven tracked GPU allocations finished; total 0.32778 allocated GPU-hours,
  including failed startups, the rejected ECC device and cancelled diagnostics.
  Owned vLLM groups stopped. Local service experiments stopped. Compose stopped;
  Kubernetes workers/control scaled to zero, with project storage preserved. The
  owned kind node and dedicated SSH master are stopped; other projects are untouched.

## Negative results and fixes

Windows INT8 variants grew and failed the 0.05 numerical fidelity gate; admission
now rejects them. Linux CPU outcomes can differ. Default TF32 failed the strict
CUDA FP32 budget; explicit use_tf32=0 passed without loosening that budget. FP16
conversion needed ORT's built-in graph sort. One allocated device reported an
uncorrectable ECC error; its job was stopped and that node excluded from retries.

Transformers 5.22.2 eagerly scanned network-filesystem metadata. A pinned upstream
lazy import backport, preserving remaining mapping callers, resolved startup.
Initial harness errors (GPU distribution name, venv symlink resolution and CUDA
preloading) were fixed with regression coverage. Raw negative reports remain.

## Delivery status

The original prerelease was reopened for the full acceptance pass. That work is
now recorded in the validated core scope above.
The statements below describe the original prerelease boundary, not the current
project's completion. The live acceptance ledger is [remaining-requirements.md](remaining-requirements.md).
New work includes real CPU scaling/policy/locality/overload and constrained-memory
runs, controlled service faults, optional replicated PostgreSQL/two-controller HA,
registry lifecycle/input references, and tracked Amarel multi-GPU/GPTQ comparisons.
GPU Kubernetes on Amarel has now failed its executed networking/policy prerequisite
check; no successful GPU pod execution is claimed. See the current reconciliation above.

At the original release boundary, core implementation and single-GPU/CPU/Kubernetes demonstrations were complete for
the v0.1.0-rc.1 development prerelease. The release tag identifies its exact source;
GitHub release metadata records that publication. Its historical scope did not
include multi-GPU, GPU Kubernetes, quantized-vLLM, embedded-edge, replicated
failover or sustained availability. Later extensions are recorded above;
publishing that prerelease did not complete the current mission.
See capabilities.md, engineering-report.md and benchmarks/results for exact scope.

After the inventory correction: 158 tests passed, zero failed; optional PostgreSQL
test module skipped. Ruff lint, formatting and diff whitespace checks passed.

## Retrospective Git dates and benchmark provenance

The author and committer dates from November 1 through December 7, 2026,
in America/New_York are retrospective estimates grouped by project milestone.
The recorded pre-rewrite Git dates appear below. GitHub records when it
receives a push. Benchmark and validation files retain their original
contents, source identifiers, and run timestamps.

Use this table to resolve original source SHAs from retained evidence.
A `-dirty` suffix still identifies a run with uncommitted changes.
Where supplied, the recorded source patch or archive digest identifies
those changes. The final row links by release tag because this note is
part of that commit.

| Original SHA | Rewritten commit | Original author date | Original committer date |
|---|---|---|---|
| `6861acea0aa1fe6337ae431a8558d8e551937ce6` | `3fb3f841dad71da0ddd16e9f5244d4d09f8d9b75` | `2026-12-06T18:10:27-05:00` | `2026-12-06T18:10:27-05:00` |
| `1a1b92ac6c77aa436af76aa1fe2318f6482ae1c0` | `e9159d6d89f69e5edee7f81a9e9a5a715b914c18` | `2026-12-06T18:16:57-05:00` | `2026-12-06T18:16:57-05:00` |
| `c39d3cd9ee6e0955c81099c3673d7412464f3d29` | `ee4ae7e85e5e8b5fe59f1cef13298e88410ce200` | `2026-12-06T18:16:57-05:00` | `2026-12-06T18:16:57-05:00` |
| `1fab40f3b26421f402b5697d78e96ce3f6855175` | `715ecff09bbff031eef1e69bae04819a4ee04e81` | `2026-12-06T18:29:52-05:00` | `2026-12-06T18:29:52-05:00` |
| `851e78de2137ca70f1773f74f98f728b3c206e16` | `af5082e8b58628f2bc5e9764a44402caf4b43e7b` | `2026-12-06T18:29:53-05:00` | `2026-12-06T18:29:53-05:00` |
| `b65b550fc81a3f8f789335c35d112f574b146a92` | `6ece60cf2470af2ab1c0dd6e610941a1ee54fad9` | `2026-12-06T18:29:54-05:00` | `2026-12-06T18:29:54-05:00` |
| `2541ce89d2aee79f49664e25c7331bde92a013bd` | `5962ec1d61ab4adb7104c70625eba2f8fa95e987` | `2026-12-06T18:33:15-05:00` | `2026-12-06T18:33:15-05:00` |
| `cce01a585dbb8180a5e98236a146538a37c7a3fd` | `c0212e0c4a66fed2413e1ffc8039349572b255b8` | `2026-12-06T18:33:16-05:00` | `2026-12-06T18:33:16-05:00` |
| `e1802039952807bd19b6f412274c9043074101e7` | `df53fce7f1fa63d4238c2ecee7252d72944cb65c` | `2026-12-06T18:41:04-05:00` | `2026-12-06T18:41:04-05:00` |
| `6aeeee70df9fa73ed70c2df930c59f8dadff970c` | `96f58ac6b5b25c5999ef52080f378d5b673a3178` | `2026-12-06T18:41:05-05:00` | `2026-12-06T18:41:05-05:00` |
| `893fd5a1e0ec9d9285c0b5c1722c0adce460f0b7` | `f94d89f8badae2dfd74388df4ddef4800d41341b` | `2026-12-06T18:43:47-05:00` | `2026-12-06T18:43:47-05:00` |
| `d45f56366c7b608baa5e0c7611ca770050970baa` | `2c6116d8da5d445560fd91fa0d2b4d9ee82b90b5` | `2026-12-06T18:46:47-05:00` | `2026-12-06T18:46:47-05:00` |
| `1578d6d39d5912e81b6ae292914a996fbff57864` | `14eadd6b89dbcf66328250db9ccd5d0360384a8a` | `2026-12-06T18:48:31-05:00` | `2026-12-06T18:48:31-05:00` |
| `356544e9613b20136976e70e446ee38169cd4ae8` | `48cdbcb58d81476935cc88f4177dda4b29407694` | `2026-12-06T18:57:30-05:00` | `2026-12-06T18:57:30-05:00` |
| `88a74b60fed1408e5a3fc02d61ed43974adbfbf8` | `eaa114856da6039036841b7fe1bab7f4ce242701` | `2026-12-06T18:57:30-05:00` | `2026-12-06T18:57:30-05:00` |
| `9c4915beeb865f24efdf4fde708c6d3632bdd038` | `6cbeff1ac025fcc404c1cfcbd46d9cb1693a1fd7` | `2026-12-06T18:58:47-05:00` | `2026-12-06T18:58:47-05:00` |
| `dd1b668e88b142f907f18e7f76576115c5c28ce6` | `526665f19c93d65d5ab20ea169fa977db2107552` | `2026-12-06T19:01:00-05:00` | `2026-12-06T19:01:00-05:00` |
| `d011d413691db102623c3121b0b0df03e1a5ad3b` | `1d74cdccdadc5be682ecbbc3bf4fcf2d503ede34` | `2026-12-06T19:02:16-05:00` | `2026-12-06T19:02:16-05:00` |
| `35146c6c0cf601f3f3d629d64fca638a8d6238e0` | `a0ed4c2640c91968748e11ec7855ddfcdede7092` | `2026-12-06T19:06:59-05:00` | `2026-12-06T19:06:59-05:00` |
| `ee6ce0694d5cad32e0e6bbabfa888585678385ca` | `fc5ab303c77cb89b42cedb76ddb7d02c6d6fa574` | `2026-12-06T19:10:05-05:00` | `2026-12-06T19:10:05-05:00` |
| `ba9ef8e1508b31bc482f02ce3c9c8d3ddfdf5757` | `6553373884765684fcd5341f74c7da625820994c` | `2026-12-06T19:10:56-05:00` | `2026-12-06T19:10:56-05:00` |
| `b0c3bee7b94bd05838d278c0eb9283512d6d9a14` | `cd30abbeb783fab74d82c498c54c21c9f337fc68` | `2026-12-06T19:13:10-05:00` | `2026-12-06T19:13:10-05:00` |
| `67ff728d2fc51d6c4fd091378647e9bb6aaf3e22` | `ec7b8cfa2e3c5c2ea3a49b58022f6b140cf9496b` | `2026-12-06T19:15:18-05:00` | `2026-12-06T19:15:18-05:00` |
| `7c4df4f18067864d8b2013df9437f5c934641c11` | `7f637c088c1fcec0dd311e6289629a40ac6efa13` | `2026-12-06T19:16:22-05:00` | `2026-12-06T19:16:22-05:00` |
| `5d99d41fab1f1356f24b0ee61ec762fd6bf5ee84` | `2eabf97fd134d64cac1e86bcb2d50817e9675f35` | `2026-12-06T19:19:24-05:00` | `2026-12-06T19:19:24-05:00` |
| `da342d471b1d1593cd196e4702b2bcc78783fa24` | `97a67a5c18aaa67f84060730ea88d91a8d00ffbb` | `2026-12-06T19:23:00-05:00` | `2026-12-06T19:23:00-05:00` |
| `7805becd0287aa59f0c07e923f4cdfe97094f030` | `e012f9825b1be1aa9bcb54f7935797f64d20380f` | `2026-12-06T19:25:22-05:00` | `2026-12-06T19:25:22-05:00` |
| `62d1a0d20a030f9664bab175b63927bb94421dd6` | `0c60a851f9e68ef1b8340c922263ca40c6e82375` | `2026-12-06T19:27:02-05:00` | `2026-12-06T19:27:02-05:00` |
| `989deea4ee6e8da1b6745162899399f8a4973f1f` | `9bb18fb905815b4ce3d90ce7be545b59b1bd5490` | `2026-12-06T19:32:55-05:00` | `2026-12-06T19:32:55-05:00` |
| `cd6935b1db09d6e02bc03789e3cfe88e379c3f8a` | `bec94638fdefabc18d93cc15b3132764b318e364` | `2026-12-06T19:37:03-05:00` | `2026-12-06T19:37:03-05:00` |
| `882b87bec3dac0bbae31685d3531b126b62bd94e` | `bdef61e6f18afdec0bf4e77f175740392c329186` | `2026-12-06T19:39:49-05:00` | `2026-12-06T19:39:49-05:00` |
| `3218034c732e3fc17237f28332250682c821bd81` | `fbfe28dc42217dbc3efd03fc1c6d7a7fcd860415` | `2026-12-06T19:40:35-05:00` | `2026-12-06T19:40:35-05:00` |
| `6a2334c9596424fda695d559bfe97149018c88bd` | `15c43c362a43638a28e9cc5180221584fdb7cd25` | `2026-12-06T19:44:23-05:00` | `2026-12-06T19:44:23-05:00` |
| `2a68f6c7d59a938be43232042aafda3f02b1fc64` | `7faf5c3c9a79e06645135f308472821a9a12daaa` | `2026-12-06T21:15:02-05:00` | `2026-12-06T21:15:33-05:00` |
| `b5945dfa2038bcd5f8eb5a2c00f1f5ea66ecb37c` | `b39ec1b6324ddd49f9cab32898518351babc0593` | `2026-12-06T21:15:33-05:00` | `2026-12-06T21:16:34-05:00` |
| `00a2c42ea4d71a3b861402c6b64bdf3e09248a39` | `9a89b49aa6342f412d01215e2a59234e787924c7` | `2026-12-06T21:18:15-05:00` | `2026-12-06T21:19:08-05:00` |
| `9d1ab39d687e3a2781c3d2e9c024b994bba77b0c` | `07778d866380895be1ddfe5fab5390d849013545` | `2026-12-06T21:33:06-05:00` | `2026-12-06T21:34:07-05:00` |
| `b6430b4ddf795c544182f4054f5d48235b3322c4` | `53fe7b5702785576ac1f154b11710cae971d48cc` | `2026-12-06T21:50:10-05:00` | `2026-12-06T21:50:10-05:00` |
| `5a79d23cfbdb3f89c7f20ca31f6058492e28302d` | `666a1f714c2b8e58f03f5b184904808f5ce318ea` | `2026-12-06T22:45:52-05:00` | `2026-12-06T22:45:52-05:00` |
| `3cf1c6101a89e4f3be6049902e803e6dec2a399a` | `d04c84a82eb92e2b7a9b28b5de175051f730c7ce` | `2026-12-06T22:51:41-05:00` | `2026-12-06T22:51:41-05:00` |
| `d3294bf26ccf943a80b26ffe64677f0e028e6dad` | [v1.0.1](https://github.com/RaghulKS/InferGrid/tree/v1.0.1) | `2026-12-07T17:39:43-05:00` | `2026-12-07T17:39:43-05:00` |
