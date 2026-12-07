# Limits and unverified scope

- SQLite/local-disk mode remains a single controller and volume. Optional PostgreSQL
  mode has two-controller/synchronous-replica failure evidence; database promotion
  requires fencing and operator action. It has no automatic database election or SLO.
- No multi-tenant isolation, per-client authorization, user billing or public upload service.
  Control-plane participants share one administrative trust domain.
- Small, conservative GPU memory estimates and one cached tensor model per worker.
  External memory pressure can still produce OOM. No allocator-fragmentation predictor.
- One CUDA-visible GPU per worker. No validated MIG topology, cross-node GPU networking,
  custom accelerator provisioning, firmware operations or large physical fleet deployment.
- Tensor runtime subprocesses provide owned-process supervision, not a hostile-code sandbox.
  Approved model roots should be immutable/read-only; hashes do not remove native parser risks.
- Final-result job API; SSE is a runtime/benchmark feature. No transparent replay of partial
  streams. Cancellation fences publication; already-started kernels can still complete.
- The vLLM adapter trusts an operator-launched local server advertising the pinned name.
  Snapshot hashes verify local bytes but cannot cryptographically attest server-loaded weights.
- ONNX supports one dynamic-rank2 float input and one dense rank2 output; external tensor
  data is rejected. No arbitrary multimodal schema, TensorRT engine or custom compiler adapter.
- Tiny Iris model/data and authored LLM prompts are not representative production quality
  benchmarks. Failed INT8 fidelity gates prohibit a blanket compression-success claim.
- GPU SLURM and CPU Kubernetes evidence are separate unless an actual tunnel-integrated run
  is recorded. GPU Kubernetes profiles alone do not validate GPU pods.
- Short controlled experiments do not establish long-term availability, SLOs or scaling gains.
  A CPU-constrained container is not embedded hardware. Two physical GPUs executed;
  pruning and large physical fleets remain unvalidated. GPTQ has a small pinned
  public-corpus likelihood comparison; it does not establish general task quality.
- Amarel's executed container-network prerequisite check was explicitly denied by
  administrator policy. Separate RTX 2060 WSL2/K3s GPU pod inference and controlled
  recovery now pass; this does not grant Kubernetes networking access on Amarel.
  See gpu-kubernetes.md and amarel-kubernetes.md.
- CLI focuses on supported operations; it does not implement every illustrative command in
  the initial brief. See `infergrid --help` for actual syntax.
- The tested vLLM environment needs a pinned upstream metadata-import backport to
  Transformers 5.22.2 on the tested shared filesystem. Reproduce the recorded patch;
  an unpatched environment can have multi-minute startup. CPU installs do not need it.
- vLLM pins an older setuptools with two known medium/low packaging advisories.
  Their macOS/Windows build/install paths were not used by the validated Linux
  runtime. The GPU dependency audit is not clean; details are in security.md.
