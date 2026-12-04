# Reproduction

## CPU and quality gates

```sh
uv sync --locked --extra evaluation --extra gpu
uv run pytest -q
uv run infergrid demo --requests 100 --output benchmarks/results/demo
uv run python scripts/prepare_models.py --output artifacts --repetitions 1000
```

Generated FP32 and quantized manifests contain held-out numerical gates. The report
retains failing variants; model admission rejects them. Regenerate in a new output
directory when changing dependency/model versions. Existing artifact bytes are not
silently overwritten. The development reference model is real numerical inference;
it is not trained on Iris and has no classification-quality claim.

## Kubernetes and monitoring

Follow `docs/kubernetes.md` for the isolated kind context/namespace. Run
`scripts/kubernetes/smoke.py --context kind-infergrid --require-retry` to observe an
active lease before deleting its owned worker pod. The controlled fault window is
1000 ms; its measured recovery is not a default-batch-window latency claim. The
script also exercises scaling, persistent restart and fresh cold inference.

Follow `docs/observability.md` for Compose. The optional benchmark overlay mounts
an existing evaluation report and exports its actual values to Grafana. Empty GPU
panels remain empty on CPU-only infrastructure. Monitoring validation uses real
service jobs, Prometheus API queries and the Grafana datasource proxy.

## Isolated GPU environment

Prepare one InferGrid-owned workspace and cache directories. Use a reusable private
SSH connection, discover authorized partitions, and submit only named/tracked jobs.
Never run inference on a login node. The tested GPU environment uses Python3.12,
ONNX Runtime GPU1.32.0, vLLM0.34.0, PyTorch2.14.0/CUDA13 and an A10040GB with
driver580.126.09. These are observed combinations, not compatibility promises for
arbitrary devices. Keep CPU/ONNX and vLLM environments separate:

```sh
export UV_CACHE_DIR="$PWD/.local/uv-cache"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[evaluation,gpu]'
uv pip uninstall --python .venv/bin/python onnxruntime
uv pip install --python .venv/bin/python 'onnxruntime-gpu[cuda,cudnn]==1.32.0'
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python 'vllm==0.34.0' 'transformers==5.22.2' huggingface-hub
```

Transformers5.22.2 eagerly scans distribution file metadata on import. This caused
multi-minute startup on the tested network filesystem. The isolated environment
uses a reproducible, pinned upstream lazy-metadata backport with compatibility for
remaining mapping callers:

```sh
.venv/bin/python scripts/amarel/backport_transformers_import.py --venv .venv-vllm
```

The script verifies the target version, keeps an original backup, records before/
after SHA256 and refuses to overwrite an unrecorded modification. It changes only
the supplied virtual environment. Review the [pinned upstream source](https://github.com/huggingface/transformers/blob/fbdb715c41eba47b8e507e3688f55a375be27b0e/src/transformers/utils/import_utils.py).
The CPU application environment is not patched.

Download the Apache2.0 Qwen snapshot with the vLLM environment before the GPU job:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    local_dir="artifacts/qwen",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE"],
)
```

Within the authorized allocation, with only its assigned GPU visible:

```sh
export INFERGRID_COMMIT="$(git rev-parse HEAD)"
export INFERGRID_VLLM_PYTHON="$PWD/.venv-vllm/bin/python"
export INFERGRID_MODEL_REVISION=7ae557604adf67be50417f59c2c2f167def9a775
export HF_HOME="$PWD/.local/huggingface"
export XDG_CACHE_HOME="$PWD/.local/cache"
export TRITON_CACHE_DIR="$PWD/.local/triton"
export OMP_NUM_THREADS=2 INFERGRID_ORT_THREADS=2
.venv/bin/python scripts/gpu_experiment.py --artifacts artifacts/gpu-run --output benchmarks/results/gpu/onnx.json --repetitions 1000
.venv/bin/python scripts/llm_experiment.py --model artifacts/qwen --output benchmarks/results/gpu/vllm.json --requests 24
```

Strict FP32 explicitly sets CUDA `use_tf32=0`; the original default-TF32 run failed
its numerical budget. FP16 conversion uses ORT's graph topological sort before
checking/loading. A requested CUDA provider must initialize, and the raw ORT
profile must contain CUDA kernel events. Numerical failures remain failed reports.
See the [official CUDA provider options](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32).

The vLLM experiment owns a loopback-only authenticated server process group, uses
FlashAttention/eager execution, disables prefix caching, checks sync/async adapters
and real gRPC worker publication, then measures SSE requests. Cleanup stops only
that owned group. Snapshot hashes do not remotely attest a separately operated server.

## Reports

```sh
uv run infergrid report --results benchmarks/results/read-concurrency --output benchmarks/report.html
uv run --with matplotlib python scripts/render_evidence.py
```

Raw JSON/JSONL, configuration, source SHA and dirty-tree markers remain alongside
figures. Dirty markers are retained honestly when documentation/evidence changed
concurrently. Kubernetes reports pin the actual image digest separately from the
local script Git SHA. Private remote logs, socket paths and credentials stay ignored.

## Extended validation

```sh
uv sync --locked --extra evaluation --extra gpu --extra postgres
INFERGRID_TEST_POSTGRES_DOCKER=1 uv run pytest -q
uv run python scripts/validate_docs.py
```

The [CPU experiment runner](cpu-experiments.md), [fault suite](fault-experiments.md)
and [HA procedure](decisions/002-postgresql-ha.md) describe their exact owned
resource commands. Use a separate local filesystem for SQLite, including inside
an Amarel allocation; do not put a live WAL database on a shared model filesystem.

For the licensed quantized model, download
`Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8` at revision
`c68601e5424e69cdaa6e073673e3c94db27b4397`. Run the existing LLM script inside an
owned GPU allocation with `INFERGRID_LLM_PRECISION=gptq` and that exact
`INFERGRID_MODEL_REVISION`. It selects GPTQ Marlin and configures the worker's
precision advertisement. The FP16 baseline uses the original pinned revision.
The public [quantized results](../benchmarks/results/gpu/quantized/comparison.json)
link file digests; their adjacent executed-source ZIP preserves the relevant
source bytes without compiled caches. The quality corpus URL and SHA256 are
recorded in both reports; set `INFERGRID_QUALITY_CORPUS` to its verified local copy.

`scripts/gpu_worker_fault.py` separately requires a single owned allocated CUDA
device and a real ONNX artifact root. Its tiny validation input is safe; only the
controlled fault request asks its CUDA allocator for more than physical memory.
It verifies two bounded failures and a healthy subsequent real GPU job. Run only
in a bounded owned allocation. The scalar GPU allocation probe in
`scripts/gpu_memory_fault.py` is a separate direct-runtime negative.
