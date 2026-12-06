"""Render the measured/simulated evidence portfolio, with an explicit 19-topic index."""

import argparse
import hashlib
import html
import importlib.util
import json
import os
import platform
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    inputs = {}
    rendered = set()

    def read(name):
        path = root / name
        if not path.is_file():
            return None
        encoded = path.read_bytes()
        inputs[name] = hashlib.sha256(encoded).hexdigest()
        return json.loads(encoded)

    def save(fig, name, title):
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output / name)
        rendered.add((output / name).resolve())
        plt.close(fig)

    sibling("render_evidence").main(root, output)
    for name, image in (
        ("cpu/evaluation.json", "cpu-quantization.svg"),
        ("gpu/vllm.json", "gpu-vllm.svg"),
        ("gpu/onnx.json", "gpu-onnx.svg"),
    ):
        data = read(name)
        if data and data.get("passed", True):
            rendered.add((output / image).resolve())
    baselines = list((root / "read-concurrency").glob("*/summary.json"))
    for path in baselines:
        read(path.relative_to(root).as_posix())
    if baselines:
        rendered.add((output / "cpu-throughput-tail.svg").resolve())
    cpu = root / "cpu-service"
    if any(cpu.glob("*/suite.json")):
        rendered.update(Path(p).resolve() for p in sibling("cpu_experiments").plot(cpu))
        for path in cpu.glob("*/analysis.json"):
            read(path.relative_to(root).as_posix())

    onnx = read("gpu/onnx.json")
    if onnx and onnx.get("passed") and onnx.get("dynamic_batching"):
        rows = onnx["dynamic_batching"]
        labels = [f"cap {r['max_batch_size']}" for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].bar(labels, [r["achieved_requests_per_second"] for r in rows], color="#196b80")
        axes[0].set_ylabel("Aggregate successful requests / second")
        for key, offset in (("p95_seconds", -0.15), ("p99_seconds", 0.15)):
            axes[1].bar(
                np.arange(len(rows)) + offset,
                [1000 * r[key] for r in rows],
                0.3,
                label=key[:3].upper(),
            )
        axes[1].set_xticks(range(len(rows)), labels)
        axes[1].set_ylabel("Per-request latency (ms)")
        axes[1].legend()
        save(
            fig,
            "gpu-dynamic-batching.svg",
            "Actual single-A100 tensor batching; concurrency 32, tiny Iris model",
        )

    comparison = read("gpu/quantized/comparison.json")
    if comparison and comparison.get("results"):
        rows = comparison["results"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for row in rows:
            suites = row["suites"]
            x = [s["concurrency"] for s in suites]
            axes[0].plot(
                x, [s["output_tokens_per_second"] for s in suites], "o-", label=row["precision"]
            )
            axes[1].plot(x, [s["latency_seconds"]["p50"] for s in suites], "o-")
            axes[2].plot(x, [1000 * s["ttft_seconds"]["p50"] for s in suites], "o-")
        axes[0].set_ylabel("Output tokens / second")
        axes[1].set_ylabel("Median request latency (seconds)")
        axes[2].set_ylabel("Median first-content latency (ms)")
        axes[0].legend()
        for axis in axes:
            axis.set_xlabel("Concurrent requests")
        save(
            fig,
            "vllm-quantization.svg",
            "Actual A100 Qwen0.5B FP16 vs published GPTQ-Int8; 24 samples/point",
        )
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        labels = [row["precision"] for row in rows]
        axes[0].bar(labels, [r["startup_seconds"] for r in rows])
        axes[0].set_ylabel("Observed startup seconds")
        axes[1].bar(labels, [r["peak_device_memory_bytes"] / 2**30 for r in rows])
        axes[1].set_ylabel("Peak sampled device memory (GiB)")
        axes[2].bar(labels, [r["perplexity"] for r in rows])
        quality = (read("gpu/quantized/fp16.json") or {}).get("quality", {})
        token_label = f"{quality['scored_tokens']}-token" if "scored_tokens" in quality else "fixed"
        axes[2].set_ylabel(f"Perplexity, {token_label} drama probe")
        save(
            fig,
            "vllm-quantization-quality-memory.svg",
            "Sequential actual runs; memory includes KV reservation; no general quality claim",
        )

    multi = read("gpu/multi-gpu/result.json")
    if multi and multi.get("passed"):
        read("gpu/multi-gpu/source-manifest.json")
        rows = sorted(multi["suites"], key=lambda row: row["worker_count"])
        x = [row["worker_count"] for row in rows]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].bar(x, [row["requests_per_second"] for row in rows], color="#196b80")
        axes[0].set_ylabel("Successful service requests / second")
        for quantile in ("p50", "p95", "p99"):
            axes[1].plot(
                x, [row["latency_seconds"][quantile] for row in rows], "o-", label=quantile.upper()
            )
        axes[1].set_ylabel("Client latency including client wait (seconds)")
        axes[1].legend()
        workers = sorted({worker for row in rows for worker in row["placement_counts"]})
        bottom = np.zeros(len(rows))
        for worker in workers:
            counts = [row["placement_counts"].get(worker, 0) for row in rows]
            axes[2].bar(x, counts, bottom=bottom, label=worker)
            bottom += np.asarray(counts)
        axes[2].set_ylabel("Completed requests by worker")
        axes[2].legend()
        for axis in axes:
            axis.set_xlabel("Independent allocated GPU workers")
            axis.set_xticks(x)
        model = ", ".join(sorted({device["device"]["model"] for device in multi["devices"]}))
        save(
            fig,
            "gpu-worker-scaling.svg",
            f"Actual {model}: 128 jobs/point, least-loaded, tiny ONNX workload; two workers slower",
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plotted = False
    for name, label in (
        ("gpu/onnx.json", "ONNX"),
        ("gpu/quantized/fp16.json", "vLLM FP16"),
        ("gpu/quantized/gptq.json", "vLLM GPTQ"),
    ):
        data = read(name)
        telemetry = data.get("telemetry", []) if data else []
        samples = [(r["elapsed_seconds"], r["gpus"][0]) for r in telemetry if r.get("gpus")]
        if samples:
            plotted = True
            axes[0].plot(
                [t for t, _ in samples],
                [100 * d.get("utilization", float("nan")) for _, d in samples],
                label=label,
            )
            axes[1].plot(
                [t for t, _ in samples], [d["used_bytes"] / 2**30 for _, d in samples], label=label
            )
    if plotted:
        axes[0].set_ylabel("Sampled device GPU utilization (%)")
        axes[1].set_ylabel("Sampled device memory used (GiB)")
        for axis in axes:
            axis.set_xlabel("Elapsed seconds within that experiment")
            axis.legend()
        save(
            fig,
            "gpu-telemetry.svg",
            "Actual allocation-visible NVML samples; loading and execution share the timeline",
        )
    else:
        plt.close(fig)

    faults = []
    for path in sorted((root / "faults").glob("*.json")):
        data = read(path.relative_to(root).as_posix())
        if not data or "metrics" not in data:
            continue
        details = {k: v for k, v in data.get("details", {}).items() if type(v) in (int, float)}
        faults.append((path.stem, data["metrics"], details))
    timings = [
        (name, key, value)
        for name, _, details in faults
        for key, value in details.items()
        if "recovery" in key or "detection" in key or "reschedul" in key
    ]
    if timings:
        fig, axis = plt.subplots(figsize=(13, 6))
        labels = [name + ": " + key.replace("_seconds", "") for name, key, _ in timings]
        axis.barh(labels, [value for _, _, value in timings], color="#196b80")
        axis.set_xlabel("Actually observed seconds")
        save(
            fig,
            "fault-recovery-times.svg",
            "Controlled real CPU process/network/runtime fault measurements",
        )
    accepted = [(name, metrics) for name, metrics, _ in faults if metrics.get("unique_accepted", 0)]
    if accepted:
        fig, axis = plt.subplots(figsize=(13, 5))
        succeeded = [m["succeeded"] / m["unique_accepted"] for _, m in accepted]
        axis.bar(range(len(accepted)), succeeded, label="successful")
        axis.bar(
            range(len(accepted)),
            [1 - v for v in succeeded],
            bottom=succeeded,
            label="other terminal outcome",
        )
        axis.set_xticks(
            range(len(accepted)), [name for name, _ in accepted], rotation=55, ha="right"
        )
        axis.set_ylabel("Fraction of unique admitted jobs")
        axis.legend()
        save(
            fig,
            "fault-job-outcomes.svg",
            "Actual fault outcomes; timeout/load-failure terminal cases are intentionally expected",
        )

    ha = read("ha/summary.json")
    if ha and ha.get("passed"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].bar(
            ["Controller routing", "Fenced DB promotion\n+ replica rebuild"],
            [
                ha["controller_failover_seconds"],
                ha["database_failover_and_replica_rebuild_seconds"],
            ],
        )
        axes[0].set_ylabel("Observed seconds")
        axes[1].bar(
            ["Succeeded", "Lost", "Duplicate valid", "Stale rejected"],
            [
                ha["succeeded_jobs"],
                ha["lost_durable_jobs"],
                ha["duplicate_accepted_results"],
                ha["duplicate_results_rejected"],
            ],
        )
        axes[1].set_ylabel("Observed counts (different outcome categories)")
        axes[1].tick_params(axis="x", rotation=20)
        save(
            fig,
            "ha-failover.svg",
            "Actual local controller failure + operator-orchestrated PostgreSQL promotion; no SLO",
        )

    oom = read("gpu/worker-oom/gpu-worker-oom.json")
    if oom and oom.get("passed"):
        fig, axis = plt.subplots(figsize=(12, 4))
        events = [(0, event) for event in oom.get("fault_events", [])]
        events += [(1, event) for event in oom.get("healthy_events", [])]
        if events:
            origin = min(event["at"] for _, event in events)
            for index, (row, event) in enumerate(events):
                elapsed = event["at"] - origin
                axis.scatter([elapsed], [row], color="#196b80")
                axis.annotate(
                    event["kind"],
                    (elapsed, row),
                    xytext=(0, 12 if index % 2 else -22),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            axis.set_yticks([0, 1], ["Expected OOM job", "Healthy next job"])
            axis.set_ylim(-0.6, 1.6)
            axis.set_xlabel("Actual durable-event seconds after first admission")
            save(
                fig,
                "gpu-worker-oom.svg",
                "Actual CUDA allocation failure: two bounded attempts, next ONNX GPU job succeeds",
            )
        else:
            plt.close(fig)

    logical = read("logical-fleet/suite.json")
    if logical and logical.get("runs"):
        runs = logical["runs"]
        policies = sorted({r["policy"] for r in runs})
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for policy in policies:
            selected = sorted(
                (r for r in runs if r["policy"] == policy), key=lambda r: r["fleet_size"]
            )
            x = [r["fleet_size"] for r in selected]
            axes[0].plot(
                x, [1000 * r["scheduler_call_s"]["50"] for r in selected], "o-", label=policy
            )
            axes[1].plot(
                x, [r["simulated_queue_wait_s"]["95"] for r in selected], "o-", label=policy
            )
        axes[0].set_ylabel("MEASURED median SQLite scheduler-call ms")
        axes[1].set_ylabel("SIMULATED P95 queue wait seconds")
        for axis in axes:
            axis.set_xlabel("Logical descriptors, zero physical GPUs")
            axis.set_xscale("log")
            axis.legend()
        save(
            fig,
            "logical-fleet-scheduler.svg",
            "24 jobs per policy/scale; fictional warm 2 s / cold 6 s service",
        )
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for policy in policies:
            selected = sorted(
                (r for r in runs if r["policy"] == policy), key=lambda r: r["fleet_size"]
            )
            x = [r["fleet_size"] for r in selected]
            for axis, key in zip(
                axes,
                [
                    "time_weighted_simulated_slot_utilization",
                    "time_weighted_simulated_memory_utilization",
                    "placement_jain_fairness_all_descriptors",
                ],
                strict=True,
            ):
                axis.plot(x, [r[key] for r in selected], "o-", label=policy)
        for axis, label in zip(
            axes,
            [
                "Time-weighted slot use",
                "Time-weighted reserved memory",
                "Jain placement-count fairness",
            ],
            strict=True,
        ):
            axis.set_ylabel(label + " (SIMULATED)")
            axis.set_xlabel("Logical descriptor count")
            axis.set_xscale("log")
            axis.set_ylim(0, 1.05)
        axes[0].legend()
        save(
            fig,
            "logical-fleet-resources.svg",
            "SIMULATION: heterogeneous 16/24/48 MiB descriptors; 100-descriptor fleet underfilled",
        )
        sizes = sorted({r["fleet_size"] for r in runs})
        fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4), squeeze=False)
        for axis, size in zip(axes[0], sizes, strict=True):
            for policy in policies:
                selected = next(
                    r for r in runs if r["fleet_size"] == size and r["policy"] == policy
                )
                usage = []
                for tier in (16, 24, 48):
                    capacity = sum(
                        (16, 24, 48)[i % 3] for i in range(size) if (16, 24, 48)[i % 3] == tier
                    )
                    occupied = sum(
                        p["reserved_mb"] * p["fictional_service_s"]
                        for p in selected["placements"]
                        if (16, 24, 48)[int(p["worker"].split("-")[-1]) % 3] == tier
                    )
                    usage.append(
                        occupied / (capacity * selected["simulated_makespan_s"])
                        if capacity
                        else None
                    )
                axis.plot([16, 24, 48], usage, "o-", label=policy)
            axis.set_title(f"{size} logical descriptors")
            axis.set_xlabel("Fictional memory capacity per descriptor (MiB)")
            axis.set_ylabel("SIMULATED reserved memory-time / capacity-time")
            axis.set_ylim(0, 1.05)
        axes[0][0].legend()
        save(
            fig,
            "logical-fleet-heterogeneity.svg",
            "SIMULATION: heterogeneous memory-tier reservations; zero physical GPUs",
        )

    cpu_fig = root / "cpu-service/figures"
    specifications = [
        (
            1,
            "Throughput versus concurrency",
            [output / "cpu-throughput-tail.svg", output / "gpu-vllm.svg"],
        ),
        (2, "P50/P95/P99 versus observed offered load", [cpu_fig / "cpu-offered-load.svg"]),
        (3, "Dynamic batching throughput", [output / "gpu-dynamic-batching.svg"]),
        (4, "Dynamic batching tail latency", [output / "gpu-dynamic-batching.svg"]),
        (5, "Queue wait versus arrival rate", [cpu_fig / "cpu-overload-queue.svg"]),
        (
            6,
            "Scheduling policies",
            [cpu_fig / "cpu-policies.svg", output / "logical-fleet-scheduler.svg"],
        ),
        (
            7,
            "Actual CPU/GPU-worker scaling",
            [cpu_fig / "cpu-worker-scaling.svg", output / "gpu-worker-scaling.svg"],
        ),
        (8, "Actual GPU utilization", [output / "gpu-telemetry.svg"]),
        (9, "Actual GPU device memory", [output / "gpu-telemetry.svg"]),
        (
            10,
            "Quantized versus unquantized performance",
            [output / "cpu-quantization.svg", output / "vllm-quantization.svg"],
        ),
        (11, "ONNX artifact sizes", [output / "cpu-quantization.svg"]),
        (
            12,
            "Compression numerical/task quality",
            [output / "cpu-quantization.svg", output / "vllm-quantization-quality-memory.svg"],
        ),
        (13, "Cold versus warm runtime", [cpu_fig / "cpu-cold-warm.svg"]),
        (14, "Time to first content", [output / "gpu-vllm.svg", output / "vllm-quantization.svg"]),
        (
            15,
            "Output tokens per second",
            [output / "gpu-vllm.svg", output / "vllm-quantization.svg"],
        ),
        (
            16,
            "Failure detection and recovery",
            [
                output / "fault-recovery-times.svg",
                output / "ha-failover.svg",
                output / "gpu-worker-oom.svg",
            ],
        ),
        (
            17,
            "Job success during faults",
            [output / "fault-job-outcomes.svg", output / "gpu-worker-oom.svg"],
        ),
        (18, "Overload outcomes", [cpu_fig / "cpu-offered-load.svg"]),
        (
            19,
            "Heterogeneous logical resources (SIMULATED)",
            [output / "logical-fleet-resources.svg", output / "logical-fleet-heterogeneity.svg"],
        ),
    ]
    topics = [
        {
            "id": number,
            "title": title,
            "figures": [
                os.path.relpath(p, output).replace("\\", "/")
                for p in paths
                if p.is_file() and p.resolve() in rendered
            ],
            "available": any(p.is_file() and p.resolve() in rendered for p in paths),
        }
        for number, title, paths in specifications
    ]
    index = {
        "rendered_at": datetime.now(UTC).isoformat(),
        "topics": topics,
        "input_sha256": inputs,
        "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tool_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "limits": [
            "Missing result files produce no placeholder data.",
            "Simulation is labeled separately from observed hardware execution.",
        ],
    }
    (output / "index.json").write_text(json.dumps(index, indent=2))
    body = "".join(
        f"<li>{row['id']}. {html.escape(row['title'])}: "
        + ", ".join(f'<a href="{html.escape(path)}">figure</a>' for path in row["figures"])
        + ("" if row["available"] else "pending evidence")
        + "</li>"
        for row in topics
    )
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>InferGrid evidence figures</title>'
        "<h1>Evidence figure index</h1><p>Actual observations and explicitly labeled "
        "logical simulations. Raw provenance is in index.json.</p><ul>" + body + "</ul>",
        encoding="utf-8",
    )
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    result = main(args.results, args.output)
    print(
        json.dumps(
            {
                "topics_available": sum(row["available"] for row in result["topics"]),
                "topics": len(result["topics"]),
            }
        )
    )
