"""Explicit logical-fleet simulation; measures scheduling code, not physical GPUs."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from infergrid.benchmarks import provenance
from infergrid.contracts import JobRequest, ModelManifest, WorkerInfo
from infergrid.store import Store


def run_policy(policy, count=60):
    with tempfile.TemporaryDirectory(prefix="infergrid-scheduler-") as directory:
        clock = [1000.0]
        store = Store(
            Path(directory) / "state.db",
            clock=lambda: clock[0],
            policy=policy,
            heartbeat_s=10000,
            lease_s=10000,
        )
        for name in ("small", "large"):
            store.register_model(
                ModelManifest(
                    id=name,
                    version="1",
                    runtime="reference",
                    path="simulation-only.npz",
                    sha256="0" * 64,
                    size_bytes=1,
                    memory_mb=4 if name == "small" else 12,
                    accelerator="cuda",
                    license="MIT",
                    provenance="logical scheduler simulation only",
                )
            )
        sessions = {}
        for index, memory in enumerate((16, 24, 48)):
            info = WorkerInfo(
                id=f"logical-{index}",
                runtimes=["reference"],
                capacity=2,
                memory_mb=memory,
                accelerator="cuda",
            )
            sessions[info.id] = store.register_worker(info)
        submitted = []
        for index in range(count):
            name = "small" if index % 3 else "large"
            job = store.submit(
                JobRequest(
                    model=name,
                    version="1",
                    accelerator="cuda",
                    payload={"inputs": [[1, 2, 3, 4]]},
                    timeout_s=1000,
                    priority=index % 5,
                )
            )
            submitted.append(job["id"])
        running, loaded, placement, overheads = [], {}, [], []
        for _ in range(2000):
            for worker, session in sessions.items():
                store.heartbeat(worker, session, [loaded[worker]] if worker in loaded else [])
                for _slot in range(2):
                    start = time.perf_counter()
                    lease = store.acquire(worker, session)
                    overheads.append(time.perf_counter() - start)
                    if lease is None:
                        break
                    key = f"{lease['model']['id']}:1"
                    duration = 2 if loaded.get(worker) == key else 6
                    loaded[worker] = key
                    store.start(worker, session, lease["job_id"], lease["generation"])
                    running.append((clock[0] + duration, worker, lease))
                    placement.append(
                        {"worker": worker, "model": key, "at_simulated_s": clock[0] - 1000}
                    )
            assert all(w["reserved_memory_mb"] <= w["memory_mb"] for w in store.workers())
            for done, worker, lease in list(running):
                if done <= clock[0]:
                    store.finish(
                        worker,
                        sessions[worker],
                        lease["job_id"],
                        lease["generation"],
                        result={"simulation": True},
                    )
                    running.remove((done, worker, lease))
            if store.counts().get("succeeded", 0) == count:
                break
            clock[0] += 1
        else:
            raise AssertionError("simulation failed to drain")
        return {
            "policy": policy,
            "completed": count,
            "simulated_makespan_s": clock[0] - 1000,
            "actual_scheduler_call_seconds": overheads,
            "placements": placement,
            "physical_gpus": 0,
            "simulation": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/scheduling.json"))
    args = parser.parse_args()
    results = {
        "provenance": provenance(),
        "simulation": True,
        "assumptions": "3 logical descriptors, 2 slots each; warm service2s/cold6s",
        "runs": [run_policy(p) for p in ("fifo", "least-loaded", "best-fit", "locality")],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(json.dumps({"output": str(args.output), "simulation": True}))
