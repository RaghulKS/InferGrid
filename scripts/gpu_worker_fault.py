"""Controlled real CUDA allocation failure through a fenced worker, then recovery."""

import argparse
import asyncio
import json
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from infergrid.artifacts import sha256_file, validate_manifest
from infergrid.contracts import JobRequest, ModelManifest
from infergrid.inventory import discover
from infergrid.store import Store
from infergrid.transport import start_grpc
from infergrid.worker import Worker
from scripts.gpu_experiment import kernel_evidence


def fault_model(root, total_bytes):
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as n

    # Validation uses one row; two rows deliberately request over physical GPU memory.
    initializers = [
        n.from_array(np.asarray(v, dtype=np.int64), name)
        for name, v in (
            ("index", [0]),
            ("one", [1]),
            ("three", [3]),
            ("oversized", [total_bytes // 2]),
        )
    ]
    nodes = [
        h.make_node("Shape", ["x"], ["shape"]),
        h.make_node("Gather", ["shape", "index"], ["rows"], axis=0),
        h.make_node("Equal", ["rows", "one"], ["single"]),
        h.make_node("Where", ["single", "one", "oversized"], ["columns"]),
        h.make_node("Concat", ["rows", "columns", "three"], ["allocation_shape"], axis=0),
        h.make_node(
            "ConstantOfShape",
            ["allocation_shape"],
            ["allocation"],
            name="fault-allocation",
            value=h.make_tensor("fill", T.FLOAT, [1], [1.0]),
        ),
        h.make_node("ReduceSum", ["allocation", "one"], ["reduced"], keepdims=0),
        h.make_node("Softmax", ["reduced"], ["y"], axis=1),
    ]
    graph = h.make_graph(
        nodes,
        "infergrid-controlled-gpu-oom",
        [h.make_tensor_value_info("x", T.FLOAT, ["batch", 4])],
        [h.make_tensor_value_info("y", T.FLOAT, ["batch", 3])],
        initializer=initializers,
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
    path = root / "oom.onnx"
    onnx.save(model, path)
    return ModelManifest(
        id="controlled-oom",
        version="1",
        runtime="onnx",
        path=path.name,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        precision="fp32",
        accelerator="cuda",
        memory_mb=16,
        license="MIT",
        provenance="Project-generated input-dependent allocator fault; validation workload only",
    )


async def exercise(root, manifest, healthy_manifest):
    store = Store(root / "queue.db", heartbeat_s=10, lease_s=15)
    store.register_model(manifest)
    store.register_model(healthy_manifest)
    server, port = await start_grpc(store, port=0)
    worker = Worker(
        f"127.0.0.1:{port}",
        root,
        "gpu-fault-worker",
        capacity=1,
        batch_size=1,
        provider="CUDAExecutionProvider",
    )
    task = asyncio.create_task(worker.run())

    async def one(model, rows):
        job = store.submit(
            JobRequest(
                model=model.id,
                version=model.version,
                payload={"inputs": [[5.1, 3.5, 1.4, 0.2]] * rows},
                accelerator="cuda",
                precision="fp32",
                max_attempts=2,
                timeout_s=90,
            )
        )
        until = time.monotonic() + 95
        while time.monotonic() < until:
            if task.done():
                await task
                raise RuntimeError("worker exited before durable terminal publication")
            store.recover()
            current = store.get(job["id"])
            if current["state"] in {"succeeded", "failed", "expired", "cancelled"}:
                return current, store.events(job["id"])
            await asyncio.sleep(0.1)
        raise TimeoutError("controlled GPU job did not terminate")

    try:
        failed, events = await one(manifest, 2)
        healthy, healthy_events = await one(healthy_manifest, 1)
        error = (failed["error"] or "").replace(str(root), "<artifact-root>")
        oom = bool(
            re.search(r"out.of.memory|failed to allocate|cudaErrorMemoryAllocation", error, re.I)
        )
        return {
            "fault_state": failed["state"],
            "attempts": failed["attempts"],
            "error": error,
            "cuda_oom_observed": oom,
            "healthy_next_job_state": healthy["state"],
            "healthy_output": healthy["result"],
            "fault_events": events,
            "healthy_events": healthy_events,
            "lost_jobs": int(failed["state"] not in {"failed", "expired"})
            + int(healthy["state"] != "succeeded"),
            "passed": failed["state"] == "failed"
            and failed["attempts"] == 2
            and oom
            and healthy["state"] == "succeeded",
        }
    finally:
        worker.stop.set()
        try:
            await asyncio.wait_for(task, 10)
        except Exception:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop(0)


def run(healthy_root, output):
    if not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURM_JOB_NAME", "").startswith(
        "infergrid-"
    ):
        raise ValueError("requires an owned GPU SLURM allocation")
    inventory = discover("CUDAExecutionProvider")
    with tempfile.TemporaryDirectory(prefix="infergrid-gpu-fault-") as temporary:
        root = Path(temporary)
        previous = os.environ.get("INFERGRID_HEALTH_FILE")
        os.environ["INFERGRID_HEALTH_FILE"] = str(root / "health")
        try:
            manifest = fault_model(root, inventory["gpus"][0]["total_bytes"])
            validate_manifest(manifest, root)
            proof = kernel_evidence(root, manifest, np.asarray([[1, 2, 3, 4]], dtype=np.float32))
            raw = json.loads((root / proof["raw_profile_file"]).read_text())
            allocation_on_cuda = any(
                e.get("args", {}).get("op_name") == "ConstantOfShape"
                and e.get("args", {}).get("provider") == "CUDAExecutionProvider"
                for e in raw
            )
            if not allocation_on_cuda:
                raise ValueError(
                    "fault allocation kernel was not assigned to CUDA; refusing oversized execution"
                )
            healthy = ModelManifest.model_validate_json(
                (healthy_root / "iris-fp32.manifest.json").read_text()
            )
            source = healthy_root / healthy.path
            (root / source.name).write_bytes(source.read_bytes())
            report = asyncio.run(exercise(root, manifest, healthy))
            report.update(
                source_archive_sha256=os.getenv("INFERGRID_SOURCE_SHA256"),
                commit=os.getenv("INFERGRID_COMMIT"),
                allocation_kernel_cuda=allocation_on_cuda,
                gpu_model=inventory["gpus"][0]["model"],
                kernel_profile=proof,
            )
            from prometheus_client import generate_latest

            output.parent.mkdir(parents=True, exist_ok=True)
            output.with_suffix(".prom").write_bytes(generate_latest())
            output.write_text(json.dumps(report, indent=2))
            return report
        finally:
            if previous is None:
                os.environ.pop("INFERGRID_HEALTH_FILE", None)
            else:
                os.environ["INFERGRID_HEALTH_FILE"] = previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--healthy-artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.healthy_artifacts, args.output)
    print(json.dumps({"passed": result["passed"]}))
    raise SystemExit(0 if result["passed"] else 1)
