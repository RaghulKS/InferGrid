"""Logical descriptors, real scheduler-call timings, explicitly fictional service times."""

import argparse
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from infergrid.benchmarks import provenance
from infergrid.contracts import JobRequest, ModelManifest, WorkerInfo
from infergrid.store import Store

POLICIES = ("fifo", "least-loaded", "best-fit", "locality")
ASSUMPTIONS = {
    "descriptor_runtime": "onnx metadata only; no artifact or accelerator is loaded",
    "service_seconds": {"warm": 2, "cold": 6},
    "service_times_are_fictional": True,
    "memory_mb_cycle": [16, 24, 48],
    "model_memory_mb": {"small": 4, "large": 12},
    "slots_per_descriptor": 2,
    "arrival": "all jobs queued at simulated time zero",
    "cache": "last claimed model per descriptor; instant heartbeat update",
    "concurrency": "two abstract slots; runtime model-switch serialization is not modeled",
}


def percentiles(values):
    return {str(q): float(np.percentile(values, q)) if values else None for q in (50, 95, 99)}


def run_policy(policy, count=24, fleet_size=3):
    if policy not in POLICIES or not 1 <= count <= 120 or not 1 <= fleet_size <= 100:
        raise ValueError("require a supported policy, 1..120 jobs and 1..100 logical workers")
    temporary_root = Path(__file__).resolve().parents[1] / ".local"
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="logical-fleet-", dir=temporary_root) as directory:
        clock = [1000.0]
        began = time.perf_counter()
        store = Store(
            Path(directory) / "state.db",
            clock=lambda: clock[0],
            policy=policy,
            heartbeat_s=10000,
            lease_s=10000,
        )
        for name, memory in ASSUMPTIONS["model_memory_mb"].items():
            store.register_model(
                ModelManifest(
                    id=name,
                    version="1",
                    runtime="onnx",
                    path="simulation-only.onnx",
                    sha256="0" * 64,
                    size_bytes=1,
                    memory_mb=memory,
                    accelerator="cuda",
                    license="MIT",
                    provenance="logical descriptors only; no artifact is loaded",
                )
            )
        sessions = {}
        for index in range(fleet_size):
            worker = WorkerInfo(
                id=f"logical-{index:03d}",
                runtimes=["onnx"],
                capacity=2,
                memory_mb=(16, 24, 48)[index % 3],
                accelerator="cuda",
            )
            sessions[worker.id] = store.register_worker(worker)
        pending = {}
        for index in range(count):
            name = "large" if index % 3 == 0 else "small"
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
            pending[job["id"]] = ASSUMPTIONS["model_memory_mb"][name]
        running, loaded, placements, calls, samples, completions = [], {}, [], [], [], []
        for _ in range(4 * count + 10):
            for done, worker, lease in list(running):
                if done <= clock[0]:
                    store.finish(
                        worker,
                        sessions[worker],
                        lease["job_id"],
                        lease["generation"],
                        result={"simulation": True},
                    )
                    completions.append(
                        {
                            "job_id": lease["job_id"],
                            "worker": worker,
                            "at_simulated_s": clock[0] - 1000,
                        }
                    )
                    running.remove((done, worker, lease))
            if len(completions) == count:
                break
            # Quiesce dispatch, then advance virtual time to the next completion.
            while pending:
                claimed = 0
                for worker, session in sessions.items():
                    if not pending:
                        break
                    for _slot in range(2):
                        if not pending:
                            break
                        start = time.perf_counter()
                        lease = store.acquire(worker, session)
                        calls.append(
                            {"seconds": time.perf_counter() - start, "claimed": lease is not None}
                        )
                        if lease is None:
                            break
                        pending.pop(lease["job_id"])
                        key = f"{lease['model']['id']}:1"
                        warm = loaded.get(worker) == key
                        virtual_service = 2 if warm else 6
                        loaded[worker] = key
                        store.heartbeat(worker, session, [key])
                        store.start(worker, session, lease["job_id"], lease["generation"])
                        running.append((clock[0] + virtual_service, worker, lease))
                        placements.append(
                            {
                                "job_id": lease["job_id"],
                                "worker": worker,
                                "model": key,
                                "at_simulated_s": clock[0] - 1000,
                                "warm": warm,
                                "fictional_service_s": virtual_service,
                                "reserved_mb": lease["model"]["memory_mb"],
                            }
                        )
                        claimed += 1
                if not claimed:
                    break
            workers = store.workers()
            assert all(w["reserved_memory_mb"] <= w["memory_mb"] for w in workers)
            assert all(w["active_jobs"] <= w["capacity"] for w in workers)
            total = sum(w["memory_mb"] for w in workers)
            used = sum(w["reserved_memory_mb"] for w in workers)
            active = sum(w["active_jobs"] for w in workers)
            minimum = min(pending.values(), default=0)
            stranded = sum(
                w["memory_mb"] - w["reserved_memory_mb"]
                for w in workers
                if minimum
                and w["active_jobs"] < w["capacity"]
                and 0 < w["memory_mb"] - w["reserved_memory_mb"] < minimum
            )
            if not running:
                raise AssertionError("logical scheduler deadlocked with queued jobs")
            next_time = min(entry[0] for entry in running)
            samples.append(
                {
                    "at_simulated_s": clock[0] - 1000,
                    "interval_s": next_time - clock[0],
                    "queue_depth": len(pending),
                    "active_slots": active,
                    "slot_utilization": active / (fleet_size * 2),
                    "reserved_memory_mb": used,
                    "total_memory_mb": total,
                    "memory_utilization": used / total,
                    "stranded_memory_mb": stranded,
                    "stranded_fraction_of_free": stranded / (total - used) if total > used else 0,
                }
            )
            clock[0] = next_time
        else:
            raise AssertionError("logical simulation did not drain")
        assert store.counts().get("succeeded") == count
        assert all(w["reserved_memory_mb"] == 0 for w in store.workers())
        counts = Counter(row["worker"] for row in placements)
        makespan = clock[0] - 1000
        overheads = [call["seconds"] for call in calls]
        return {
            "policy": policy,
            "fleet_size": fleet_size,
            "completed": count,
            "simulated_makespan_s": makespan,
            "actual_total_wall_s": time.perf_counter() - began,
            "actual_scheduler_call_seconds": overheads,
            "actual_scheduler_calls": calls,
            "scheduler_call_s": percentiles(overheads),
            "scheduler_calls": len(calls),
            "successful_claims": count,
            "placements": placements,
            "completions": completions,
            "simulated_queue_wait_s": percentiles([r["at_simulated_s"] for r in placements]),
            "simulated_completion_s": percentiles([r["at_simulated_s"] for r in completions]),
            "placement_counts": {worker: counts[worker] for worker in sessions},
            "placement_jain_fairness_all_descriptors": count
            * count
            / (fleet_size * sum(n * n for n in counts.values())),
            "time_weighted_simulated_slot_utilization": sum(
                s["interval_s"] * s["slot_utilization"] for s in samples
            )
            / makespan,
            "time_weighted_simulated_memory_utilization": sum(
                s["interval_s"] * s["memory_utilization"] for s in samples
            )
            / makespan,
            "samples": samples,
            "physical_gpus": 0,
            "simulation": True,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/logical-fleet/suite.json")
    )
    parser.add_argument("--fleet-sizes", type=int, nargs="+", default=[3, 10, 100])
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite evidence; choose a new output file")
    results = {
        "provenance": provenance(),
        "simulation": True,
        "physical_gpus": 0,
        "assumptions": ASSUMPTIONS,
        "jobs_per_run": args.jobs,
        "limitations": [
            "Real timings measure SQLite scheduler calls, including storage and Python overhead.",
            "Service, queue, utilization and completion values are simulated, not GPU data.",
            "24 jobs underfill a 100-descriptor fleet; fairness includes idle descriptors.",
            "One run per policy/scale; no statistical scaling or production-fleet claim.",
        ],
        "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for size in args.fleet_sizes:
        for policy in args.policies:
            result = run_policy(policy, args.jobs, size)
            results["runs"].append(result)
            args.output.write_text(json.dumps(results, indent=2))
            print(
                json.dumps(
                    {"fleet_size": size, "policy": policy, "completed": result["completed"]}
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
