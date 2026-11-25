"""Real allocated-GPU ONNX correctness, precision, batching and NVML measurements."""

import argparse
import asyncio
import json
import os
import platform
import subprocess
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from infergrid.artifacts import sha256_file
from infergrid.batching import DynamicBatcher
from infergrid.compression import prepare_models
from infergrid.contracts import ModelManifest
from infergrid.inventory import discover
from infergrid.runtimes import load_runtime


def inventory():
    info = discover("CUDAExecutionProvider")
    return {
        "os": info["os"],
        "cpu_count": info["cpu_count"],
        "ram_available_bytes": info["ram_available_bytes"],
        "driver": str(info.get("driver", "unavailable")),
        "gpus": [
            {key: value for key, value in gpu.items() if key != "uuid"} for gpu in info["gpus"]
        ],
    }


def summarize(timings, rows):
    return {
        "raw_seconds": timings,
        "count": len(timings),
        "p50_seconds": float(np.percentile(timings, 50)),
        "p95_seconds": float(np.percentile(timings, 95)),
        "p99_seconds": float(np.percentile(timings, 99)),
        "rows_per_second": rows * len(timings) / sum(timings),
    }


def kernel_evidence(root, manifest, inputs):
    """Provider registration alone cannot prove any kernel ran on GPU."""
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise ValueError("CUDAExecutionProvider is unavailable for kernel profiling")
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(root / "infergrid-cuda-profile")
    session = ort.InferenceSession(
        str(root / manifest.path), options, providers=[("CUDAExecutionProvider", {"use_tf32": "0"})]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise ValueError("CUDA provider failed to initialize for kernel profiling")
    session.disable_fallback()
    session.run(None, {session.get_inputs()[0].name: inputs[:1].astype(np.float32)})
    profile_path = Path(session.end_profiling())
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    providers = Counter(
        event["args"]["provider"]
        for event in events
        if event.get("cat") == "Node" and "provider" in event.get("args", {})
    )
    session = None
    return {
        "kernel_events_by_provider": dict(providers),
        "gpu_kernel_observed": providers["CUDAExecutionProvider"] > 0,
        "raw_profile_file": profile_path.name,
    }


class CountingRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.sizes = []

    def infer_batch(self, payloads):
        self.sizes.append(len(payloads))
        return self.runtime.infer_batch(payloads)

    def close(self):
        self.runtime.close()


async def microbatch_run(root, manifest, inputs, expected, size, count):
    runtime = CountingRuntime(load_runtime(manifest, root, "CUDAExecutionProvider"))
    runtime.infer_batch([{"inputs": inputs[:1].tolist()}])
    runtime.sizes.clear()
    batcher = DynamicBatcher(runtime, max_size=size, wait_ms=5 if size > 1 else 0, capacity=64)
    sem = asyncio.Semaphore(32)
    latencies = []
    began = time.perf_counter()

    async def one(index):
        async with sem:
            start = time.perf_counter()
            output = await batcher.submit(
                {"inputs": [inputs[index % len(inputs)].tolist()]}, time.monotonic() + 60
            )
            latencies.append(time.perf_counter() - start)
            return float(
                np.max(np.abs(np.asarray(output["outputs"])[0] - expected[index % len(inputs)]))
            )

    try:
        errors = await asyncio.gather(*(one(index) for index in range(count)))
        elapsed = time.perf_counter() - began
    finally:
        await batcher.close()
    return {
        **summarize(latencies, 1),
        "achieved_requests_per_second": count / elapsed,
        "elapsed_seconds": elapsed,
        "concurrency": 32,
        "max_batch_size": size,
        "wait_ms": 5 if size > 1 else 0,
        "actual_batch_sizes": runtime.sizes,
        "max_abs_error_vs_cpu": max(errors),
        "passed": max(errors) <= 0.0001,
    }


def run(root: Path, repetitions=1000):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("run this experiment inside an authorized InferGrid SLURM GPU allocation")
    if repetitions < 10:
        raise ValueError("use at least 10 measured repetitions")
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "platform": platform.system(),
        "gpu_count": 1,
        "cuda_provider_options": {"use_tf32": "0"},
        "hardware": inventory(),
        "versions": {
            name: version(name) for name in ("numpy", "onnx", "onnxruntime-gpu", "scikit-learn")
        },
        "limits": [
            "Tiny Iris MLP on repeated held-out data, not a production workload.",
            "session.run returns host outputs; timings include device transfer and validation.",
            "Runtime-only measurements; no network/API or Kubernetes validation.",
            "NVML memory/utilization are allocated-device totals, not process attribution.",
            "CUDA provider may assign some operators to CPU; kernel profile is included.",
            "Microbatch latency starts after concurrency admission; offered-load queue excluded.",
        ],
    }
    try:
        report["commit"] = (
            os.environ.get("INFERGRID_COMMIT")
            or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        )
        report["working_tree_dirty"] = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        )
    except (subprocess.SubprocessError, FileNotFoundError):
        report["commit"] = os.environ.get("INFERGRID_COMMIT", "unavailable")
    prepare_models(root, repetitions=10)
    with np.load(root / "evaluation-inputs.npz", allow_pickle=False) as data:
        inputs, labels = data["inputs"], data["labels"]
    cpu_manifest = ModelManifest.model_validate_json((root / "iris-fp32.manifest.json").read_text())
    cpu = load_runtime(cpu_manifest, root)
    try:
        expected = np.asarray(cpu.infer_batch([{"inputs": inputs.tolist()}])[0]["outputs"])
    finally:
        cpu.close()
    gpu_manifest = cpu_manifest.model_copy(update={"accelerator": "cuda", "version": "fp32-cuda"})
    report["kernel_profile"] = kernel_evidence(root, gpu_manifest, inputs)
    if not report["kernel_profile"]["gpu_kernel_observed"]:
        raise ValueError("no actual CUDA kernel observed; refusing GPU validation claim")
    manifests = [gpu_manifest]
    report["fp16_conversion"] = {"status": "pending"}
    try:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16
        from onnxruntime.transformers.onnx_model import OnnxModel

        model = convert_float_to_float16(onnx.load(root / cpu_manifest.path), keep_io_types=True)
        OnnxModel(model).topological_sort()
        path = root / "iris-fp16.onnx"
        encoded = model.SerializeToString()
        if path.exists() and path.read_bytes() != encoded:
            raise ValueError("refusing to overwrite an existing different FP16 model")
        path.write_bytes(encoded)
        manifests.append(
            gpu_manifest.model_copy(
                update={
                    "version": "fp16-cuda",
                    "path": path.name,
                    "precision": "fp16",
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
        )
        report["fp16_conversion"] = {"status": "implemented"}
    except Exception as exc:
        report["fp16_conversion"] = {
            "status": "unsupported",
            "reason": str(exc).replace(str(root), "<artifact-root>")[:1024],
        }
    samples, stop = [], threading.Event()

    def sample():
        began = time.monotonic()
        while not stop.is_set():
            try:
                samples.append({"elapsed_seconds": time.monotonic() - began, **inventory()})
            except Exception as exc:
                samples.append({"error": type(exc).__name__})
            stop.wait(0.1)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    report["configurations"] = []
    try:
        for manifest in manifests:
            item = {"manifest": manifest.model_dump(), "status": "pending", "batches": []}
            report["configurations"].append(item)
            runtime = None
            try:
                began = time.perf_counter()
                runtime = load_runtime(manifest, root, "CUDAExecutionProvider")
                item["load_seconds"] = time.perf_counter() - began
                output = np.asarray(
                    runtime.infer_batch([{"inputs": inputs.tolist()}])[0]["outputs"]
                )
                item["accuracy"] = float(np.mean(output.argmax(axis=1) == labels))
                item["max_abs_error_vs_cpu_fp32"] = float(np.max(np.abs(output - expected)))
                item["quality_limit"] = 0.0001 if manifest.precision == "fp32" else 0.02
                item["passed"] = item["max_abs_error_vs_cpu_fp32"] <= item["quality_limit"]
                for size in (1, 8, 32, 128):
                    payloads = [
                        {"inputs": [inputs[index % len(inputs)].tolist()]} for index in range(size)
                    ]
                    for _ in range(10):
                        runtime.infer_batch(payloads)
                    timings = []
                    for _ in range(repetitions):
                        began = time.perf_counter()
                        runtime.infer_batch(payloads)
                        timings.append(time.perf_counter() - began)
                    item["batches"].append({"batch_size": size, **summarize(timings, size)})
                item["status"] = "passed" if item["passed"] else "quality_gate_failed"
            except Exception as exc:
                item.update(
                    status="failed",
                    passed=False,
                    error=f"{type(exc).__name__}: {exc}".replace(str(root), "<artifact-root>")[
                        :2048
                    ],
                )
            finally:
                if runtime:
                    runtime.close()
        report["dynamic_batching"] = [
            asyncio.run(
                microbatch_run(root, gpu_manifest, inputs, expected, size, max(128, repetitions))
            )
            for size in (1, 8)
        ]
    finally:
        stop.set()
        sampler.join(5)
    report["telemetry"] = samples
    report["passed"] = report["configurations"][0]["passed"] and all(
        item["passed"] for item in report["dynamic_batching"]
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/gpu"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/gpu.json"))
    parser.add_argument("--repetitions", type=int, default=1000)
    args = parser.parse_args()
    output = args.output if args.output.suffix == ".json" else args.output / "gpu.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = run(args.artifacts.resolve(), args.repetitions)
    except Exception as exc:
        result = {
            "timestamp": datetime.now(UTC).isoformat(),
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}".replace(
                str(args.artifacts.resolve()), "<artifact-root>"
            )[:2048],
        }
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"passed": result["passed"], "output": str(output)}))
    raise SystemExit(0 if result["passed"] else 1)
