"""Launch one owned vLLM server in SLURM and measure actual streamed generation."""

import argparse
import asyncio
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np

from infergrid.artifacts import safe_path, sha256_file, validate_manifest, validate_snapshot
from infergrid.contracts import JobRequest, ModelManifest
from infergrid.inventory import discover
from infergrid.runtimes import load_runtime

SERVED_MODEL = "infergrid-qwen"
ENDPOINT = "http://127.0.0.1:18080/v1/"
PROMPTS = [
    "Explain why a distributed queue needs lease fencing in three short sentences.",
    "Write a short paragraph comparing latency and throughput for model inference.",
    "List four checks to perform before loading a machine learning model artifact.",
    "Describe how a worker heartbeat helps recover a failed inference request.",
]


def public_inventory():
    info = discover("CUDAExecutionProvider")
    return {
        "cpu_count": info["cpu_count"],
        "driver": str(info.get("driver", "unavailable")),
        "gpus": [
            {key: value for key, value in device.items() if key != "uuid"}
            for device in info["gpus"]
        ],
    }


def prepare_snapshot(model: Path, revision: str, memory_mb: int, precision="fp16"):
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("INFERGRID_MODEL_REVISION must be the downloaded 40-character HF commit")
    model = model.resolve(strict=True)
    root = model.parent
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen2" or config.get("hidden_size") != 896:
        raise ValueError("local model is not the expected Qwen2.5-0.5B architecture")
    quantization = config.get("quantization_config", {})
    if (
        precision not in {"fp16", "gptq"}
        or (
            precision == "gptq"
            and (quantization.get("quant_method") != "gptq" or quantization.get("bits") != 8)
        )
        or (precision == "fp16" and quantization)
    ):
        raise ValueError("precision must match FP16 or GPTQ-Int8 snapshot configuration")
    files = []
    for path in sorted(model.rglob("*")):
        if not path.is_file() or ".cache" in path.relative_to(model).parts:
            continue
        if path.suffix not in {".json", ".txt", ".safetensors", ".model", ".tiktoken"}:
            continue
        relative = path.relative_to(root).as_posix()
        safe_path(root, relative)
        files.append(
            {"path": relative, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    path = root / (model.name + ".snapshot.json")
    encoded = json.dumps({"model": SERVED_MODEL, "files": files}, sort_keys=True, indent=2)
    if path.exists() and path.read_text(encoding="utf-8") != encoded:
        raise ValueError("snapshot contents changed; use a new artifact root/version")
    path.write_text(encoded, encoding="utf-8")
    validate_snapshot(path, root)
    manifest = ModelManifest(
        id="qwen",
        version=revision[:12] + "-" + precision,
        runtime="vllm",
        path=path.name,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        precision=precision,
        accelerator="cuda",
        memory_mb=memory_mb,
        license="Apache-2.0",
        provenance=(
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
            + ("-GPTQ-Int8" if precision == "gptq" else "")
            + f"/tree/{revision}"
        ),
    )
    (root / (model.name + ".manifest.json")).write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return root, manifest


def server_command(python: Path, model: Path):
    quantized = os.getenv("INFERGRID_LLM_PRECISION", "fp16") == "gptq"
    return [
        str(python),
        "-c",
        "import faulthandler,runpy; faulthandler.dump_traceback_later(90,repeat=True); "
        "runpy.run_module('vllm.entrypoints.openai.api_server',run_name='__main__')",
        "--model",
        str(model),
        "--served-model-name",
        SERVED_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(urlparse(ENDPOINT).port),
        "--gpu-memory-utilization",
        "0.35",
        "--max-model-len",
        "1024",
        "--max-num-seqs",
        "8",
        "--enforce-eager",
        "--dtype",
        "half",
        "--generation-config",
        "vllm",
        "--disable-log-requests",
        "--disable-prefix-caching",
        "--attention-backend",
        "FLASH_ATTN",
    ] + (["--quantization", "gptq_marlin"] if quantized else [])


def vllm_interpreter():
    # Resolving a venv's Python symlink selects the base interpreter and loses its packages.
    python = Path(os.environ["INFERGRID_VLLM_PYTHON"]).absolute()
    if not python.is_file():
        raise ValueError("INFERGRID_VLLM_PYTHON must name an existing interpreter")
    return python


def wait_ready(process, headers, timeout_s=600):
    until = time.monotonic() + timeout_s
    with httpx.Client(headers=headers, timeout=2, trust_env=False) as client:
        while time.monotonic() < until:
            if process.poll() is not None:
                raise RuntimeError("owned vLLM server exited before readiness; inspect private log")
            try:
                response = client.get(ENDPOINT + "models")
                if response.status_code == 200 and SERVED_MODEL in {
                    item["id"] for item in response.json()["data"]
                }:
                    return
            except (httpx.HTTPError, ValueError, KeyError):
                pass
            time.sleep(1)
    raise TimeoutError("vLLM server did not become ready within startup budget")


async def stream_request(client, index, max_tokens=64):
    began = time.perf_counter()
    chunks, usage, text = [], None, ""
    try:
        async with asyncio.timeout(60):
            async with client.stream(
                "POST",
                "completions",
                json={
                    "model": SERVED_MODEL,
                    "prompt": PROMPTS[index % len(PROMPTS)],
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": max_tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices", []):
                        delta = choice.get("text", "")
                        if delta:
                            chunks.append(
                                {"elapsed_seconds": time.perf_counter() - began, "text": delta}
                            )
                            text += delta
        elapsed = time.perf_counter() - began
        if not chunks or not usage or usage.get("completion_tokens", 0) <= 0:
            raise ValueError("stream lacks text or authoritative completion-token usage")
        times = [chunk["elapsed_seconds"] for chunk in chunks]
        tokens = usage["completion_tokens"]
        return {
            "ok": True,
            "prompt_index": index % len(PROMPTS),
            "text": text,
            "usage": usage,
            "latency_seconds": elapsed,
            "ttft_seconds": times[0],
            "inter_chunk_seconds": [
                second - first for first, second in zip(times, times[1:], strict=False)
            ],
            "mean_inter_token_seconds_estimate": (times[-1] - times[0]) / (tokens - 1)
            if tokens > 1
            else None,
            "chunks": chunks,
        }
    except Exception as exc:
        return {
            "ok": False,
            "prompt_index": index % len(PROMPTS),
            "latency_seconds": time.perf_counter() - began,
            "error": f"{type(exc).__name__}: {exc}"[:1024],
        }


def percentiles(values):
    return (
        {f"p{percentile}": float(np.percentile(values, percentile)) for percentile in (50, 95, 99)}
        if values
        else {}
    )


async def stream_suite(headers, count):
    suites = []
    async with httpx.AsyncClient(
        base_url=ENDPOINT, headers=headers, timeout=60, trust_env=False
    ) as client:
        for concurrency in (1, 4, 8):
            semaphore = asyncio.Semaphore(concurrency)

            async def one(index, semaphore=semaphore):
                async with semaphore:
                    return await stream_request(client, index)

            began = time.perf_counter()
            results = await asyncio.gather(*(one(index) for index in range(count)))
            elapsed = time.perf_counter() - began
            successes = [item for item in results if item["ok"]]
            tokens = sum(item["usage"]["completion_tokens"] for item in successes)
            suites.append(
                {
                    "concurrency": concurrency,
                    "offered_requests": count,
                    "completed_requests": len(successes),
                    "failed_requests": count - len(successes),
                    "elapsed_seconds": elapsed,
                    "requests_per_second": len(successes) / elapsed,
                    "output_tokens": tokens,
                    "output_tokens_per_second": tokens / elapsed,
                    "latency_seconds": percentiles([item["latency_seconds"] for item in successes]),
                    "ttft_seconds": percentiles([item["ttft_seconds"] for item in successes]),
                    "raw_requests": results,
                }
            )
    return suites


def quality_suite(headers, corpus: Path):
    """Small pinned public-corpus likelihood probe, not a task-accuracy benchmark."""
    if not 1 <= corpus.stat().st_size <= 4_000_000:
        raise ValueError("quality corpus must contain 1..4000000 bytes")
    if sha256_file(corpus) != "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed":
        raise ValueError("quality corpus does not match the pinned public corpus digest")
    text = corpus.read_text(encoding="utf-8")
    if len(text) < 32_000:
        raise ValueError("quality corpus is too short for the fixed sample plan")
    samples = []
    with httpx.Client(base_url=ENDPOINT, headers=headers, timeout=60, trust_env=False) as client:
        for index in range(16):
            prompt = text[index * 2048 : index * 2048 + 384]
            response = client.post(
                "completions",
                json={
                    "model": SERVED_MODEL,
                    "prompt": prompt,
                    "max_tokens": 1,
                    "temperature": 0,
                    "seed": 42,
                    "echo": True,
                    "logprobs": 1,
                },
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            # Echo logprobs cover prompt plus generated output; exclude that last token.
            values = choice["logprobs"]["token_logprobs"][:-1]
            scored = [v for v in values if v is not None]
            if len(scored) < 8 or not all(math.isfinite(v) and v <= 0 for v in scored):
                raise ValueError("server did not return finite echoed prompt logprobs")
            samples.append(
                {
                    "sample": index,
                    "scored_tokens": len(scored),
                    "negative_log_likelihood": -sum(scored),
                    "raw_logprobs": values,
                }
            )
    tokens = sum(row["scored_tokens"] for row in samples)
    nll = sum(row["negative_log_likelihood"] for row in samples) / tokens
    return {
        "source": "https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt",
        "corpus_sha256": sha256_file(corpus),
        "samples": samples,
        "scored_tokens": tokens,
        "mean_negative_log_likelihood": nll,
        "perplexity": math.exp(nll),
        "sample_plan": "16 contiguous 384-character excerpts, offsets i*2048; first token unscored",
        "scope": "English public-domain drama likelihood proxy; no general task-accuracy claim",
    }


async def distributed_smoke(root, manifest, private):
    """Actual queue -> gRPC -> CUDA worker -> vLLM -> fenced result publication."""
    from infergrid.store import Store
    from infergrid.transport import start_grpc
    from infergrid.worker import Worker

    previous_health = os.environ.get("INFERGRID_HEALTH_FILE")
    os.environ["INFERGRID_HEALTH_FILE"] = str(private / "worker-health")
    server, worker, task, state = None, None, None, None
    try:
        # SQLite needs compute-node local disk, not the remote model filesystem.
        state = tempfile.TemporaryDirectory(prefix="infergrid-llm-state-")
        store = Store(Path(state.name) / "queue.db", heartbeat_s=6, lease_s=10)
        await asyncio.to_thread(validate_manifest, manifest, root)
        await asyncio.to_thread(store.register_model, manifest)
        server, port = await start_grpc(store, port=0)
        worker = Worker(
            f"127.0.0.1:{port}",
            root,
            "infergrid-llm-gpu",
            capacity=1,
            batch_size=1,
            provider="CUDAExecutionProvider",
        )
        task = asyncio.create_task(worker.run())
        submitted = store.submit(
            JobRequest(
                model=manifest.id,
                version=manifest.version,
                payload={"prompt": "The capital of France is", "max_tokens": 8},
                accelerator="cuda",
                precision=manifest.precision,
                timeout_s=60,
            )
        )
        until = time.monotonic() + 65
        while time.monotonic() < until:
            if task.done():
                await task
                raise RuntimeError("distributed worker stopped before result publication")
            await asyncio.to_thread(store.recover)
            row = await asyncio.to_thread(store.get, submitted["id"])
            if row["state"] in {"succeeded", "failed", "expired", "cancelled"}:
                return {
                    "state": row["state"],
                    "attempts": row["attempts"],
                    "generation": row["generation"],
                    "result": row["result"],
                    "error": str(row["error"]).replace(str(root), "<artifact-root>")
                    if row["error"]
                    else None,
                    "passed": row["state"] == "succeeded" and bool(row["result"]["text"]),
                }
            await asyncio.sleep(0.1)
        raise TimeoutError("distributed vLLM job did not finish within its deadline")
    finally:
        if worker:
            worker.stop.set()
        if task:
            try:
                await asyncio.wait_for(task, 10)
            except Exception:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        if server:
            await server.stop(0)
        if state:
            state.cleanup()
        if previous_health is None:
            os.environ.pop("INFERGRID_HEALTH_FILE", None)
        else:
            os.environ["INFERGRID_HEALTH_FILE"] = previous_health


def run(model, output, requests=24):
    global ENDPOINT
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("requires an authorized InferGrid SLURM GPU allocation")
    if requests < 8 or requests > 10000:
        raise ValueError("requests must be 8..10000 per concurrency setting")
    python = vllm_interpreter()
    model = model.resolve(strict=True)
    hardware = public_inventory()
    memory_mb = math.ceil(hardware["gpus"][0]["total_bytes"] * 0.35 / 2**20)
    revision = os.environ.get("INFERGRID_MODEL_REVISION", "")
    precision = os.getenv("INFERGRID_LLM_PRECISION", "fp16")
    root, manifest = prepare_snapshot(model, revision, memory_mb, precision)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        ENDPOINT = f"http://127.0.0.1:{probe.getsockname()[1]}/v1/"
    private = Path(tempfile.mkdtemp(prefix="infergrid-llm-", dir=root))
    token = secrets.token_urlsafe(32)
    headers = {"Authorization": f"Bearer {token}"}
    environment = os.environ.copy()
    environment.update(
        VLLM_API_KEY=token,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        PATH=str(python.parent) + os.pathsep + environment.get("PATH", ""),
    )
    previous = {
        name: os.environ.get(name)
        for name in ("INFERGRID_VLLM_URL", "INFERGRID_VLLM_TOKEN", "INFERGRID_VLLM_PRECISIONS")
    }
    os.environ.update(INFERGRID_VLLM_URL=ENDPOINT, INFERGRID_VLLM_TOKEN=token)
    os.environ["INFERGRID_VLLM_PRECISIONS"] = precision
    telemetry, stop = [], threading.Event()
    process, runtime = None, None
    owner = {
        "kind": "infergrid-vllm-experiment",
        "created": datetime.now(UTC).isoformat(),
        "state": "starting",
    }
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "commit": os.environ.get("INFERGRID_COMMIT", "unavailable"),
        "source_archive_sha256": os.getenv("INFERGRID_SOURCE_SHA256", "unavailable"),
        "model": "Qwen/Qwen2.5-0.5B-Instruct" + ("-GPTQ-Int8" if precision == "gptq" else ""),
        "precision": precision,
        "revision": revision,
        "license": "Apache-2.0",
        "manifest": manifest.model_dump(),
        "hardware": hardware,
        "runtime_versions": json.loads(
            subprocess.check_output(
                [
                    str(python),
                    "-c",
                    "import importlib.metadata as m,json; "
                    "print(json.dumps({n:m.version(n) "
                    "for n in ('vllm','torch','transformers')}))",
                ],
                text=True,
                timeout=15,
            )
        ),
        "gpu_count": 1,
        "configuration": {
            "gpu_memory_utilization": 0.35,
            "max_model_len": 1024,
            "max_num_seqs": 8,
            "enforce_eager": True,
            "dtype": "float16",
            "max_output_tokens": 64,
            "temperature": 0,
            "seed": 42,
            "prefix_caching": False,
            "attention_backend": "FLASH_ATTN",
        },
        "limits": [
            "Short controlled run on one allocated GPU; no production availability claim.",
            "Public authored prompts are not a quality evaluation dataset.",
            "SSE chunks can coalesce tokens; exact per-token latency is not observable.",
            "Mean inter-token estimate: first-to-last content time / (output tokens - 1).",
            "Request latency excludes client semaphore waiting; throughput includes all requests.",
            "Small sample P95/P99 estimates are unreliable; raw requests/chunks are retained.",
            "NVML memory is allocated-device total, not per-process memory.",
            "vLLM owns continuous batching and KV cache; InferGrid measures its adapter.",
        ],
    }

    def sample():
        began = time.monotonic()
        while not stop.is_set():
            try:
                telemetry.append(
                    {"elapsed_seconds": time.monotonic() - began, **public_inventory()}
                )
            except Exception as exc:
                telemetry.append({"error": type(exc).__name__})
            stop.wait(0.2)

    sampler = threading.Thread(target=sample, daemon=True)
    try:
        with (private / "server.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                server_command(python, model),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
            owner.update(pid=process.pid, process_group=process.pid)
            (private / "ownership.json").write_text(json.dumps(owner, indent=2), encoding="utf-8")
            began = time.perf_counter()
            wait_ready(process, headers)
            report["startup_seconds"] = time.perf_counter() - began
            runtime = load_runtime(manifest, root)
            # Both sync and cancellable async adapters must execute real generation.
            report["sync_smoke"] = runtime.infer_batch(
                [{"prompt": "The capital of France is", "max_tokens": 8}]
            )[0]
            report["async_smoke"] = asyncio.run(
                runtime.ainfer({"prompt": "The capital of France is", "max_tokens": 8}, 60)
            )
            report["adapter_stream_smoke"] = list(
                runtime.stream({"prompt": "The capital of France is", "max_tokens": 8})
            )
            if not any(
                choice.get("text")
                for event in report["adapter_stream_smoke"]
                for choice in event.get("choices", [])
            ):
                raise ValueError("adapter stream returned no content")
            report["distributed_smoke"] = asyncio.run(distributed_smoke(root, manifest, private))
            if os.getenv("INFERGRID_QUALITY_CORPUS"):
                report["quality"] = quality_suite(
                    headers, Path(os.environ["INFERGRID_QUALITY_CORPUS"])
                )
            sampler.start()
            report["suites"] = asyncio.run(stream_suite(headers, requests))
            report["passed"] = (
                all(
                    suite["failed_requests"] == 0 and suite["output_tokens"] > 0
                    for suite in report["suites"]
                )
                and report["distributed_smoke"]["passed"]
            )
    except (Exception, KeyboardInterrupt) as exc:
        report.update(
            passed=False,
            error=f"{type(exc).__name__}: {exc}".replace(str(root), "<artifact-root>")[:2048],
        )
    finally:
        stop.set()
        if sampler.is_alive():
            sampler.join(5)
        if runtime:
            runtime.close()
        if process:
            # This session/group was created exclusively by this experiment.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            owner.update(state="stopped", returncode=process.returncode)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        (private / "ownership.json").write_text(json.dumps(owner, indent=2), encoding="utf-8")
    report["telemetry"] = telemetry
    report["cleanup"] = {
        "owned_server_stopped": process is None or process.poll() is not None,
        "private_log": str(private.relative_to(root) / "server.log"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    from prometheus_client import generate_latest

    output.with_suffix(".prom").write_bytes(generate_latest())
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/qwen"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/vllm.json"))
    parser.add_argument("--requests", type=int, default=24)
    args = parser.parse_args()

    def interrupted(_signal, _frame):
        raise KeyboardInterrupt("SLURM termination requested")

    signal.signal(signal.SIGTERM, interrupted)
    result = run(args.model, args.output, args.requests)
    print(json.dumps({"passed": result["passed"], "output": str(args.output)}))
    raise SystemExit(0 if result["passed"] else 1)
