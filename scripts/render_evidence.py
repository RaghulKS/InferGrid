"""Render standard static figures from retained measured result files only."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(root, output):
    output.mkdir(parents=True, exist_ok=True)
    summaries = [
        json.loads(path.read_text()) for path in (root / "read-concurrency").glob("*/summary.json")
    ]
    if summaries:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for size in sorted({row["config"]["batch_size"] for row in summaries}):
            rows = sorted(
                (r for r in summaries if r["config"]["batch_size"] == size),
                key=lambda r: r["config"]["concurrency"],
            )
            x = [r["config"]["concurrency"] for r in rows]
            axes[0].plot(
                x,
                [r["summary"]["throughput_rps"] for r in rows],
                marker="o",
                label=f"batch cap {size}",
            )
            axes[1].plot(
                x,
                [r["summary"]["latency_s"]["95"] for r in rows],
                marker="o",
                label=f"batch cap {size}",
            )
        for ax in axes:
            ax.set_xlabel("Concurrent clients")
            ax.grid(alpha=0.25)
            ax.legend()
        axes[0].set_ylabel("Successful requests / second")
        axes[1].set_ylabel("End-to-end P95 latency (seconds)")
        fig.suptitle(
            "Measured CPU service run: 2 real workers, 100 requests per point\n"
            "Shared desktop; one repetition; short-run tail estimates"
        )
        fig.savefig(output / "cpu-throughput-tail.svg")
        plt.close(fig)
    path = root / "cpu/evaluation.json"
    if path.exists():
        rows = json.loads(path.read_text())["results"]
        names = [r["version"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
        axes[0].bar(names, [r["artifact_bytes"] for r in rows], color="#1e687b")
        axes[0].set_ylabel("Artifact bytes")
        axes[1].bar(names, [1000 * r["p50_seconds"] for r in rows], color="#1e687b")
        axes[1].set_ylabel("Median whole-test-batch latency (ms)")
        axes[2].bar(names, [r["max_abs_error_vs_sklearn_fp32"] for r in rows], color="#a24736")
        axes[2].axhline(0.05, color="black", linestyle="--", label="admission gate")
        axes[2].set_ylabel("Maximum probability error")
        axes[2].legend()
        for ax in axes:
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle(
            "Measured Windows CPU Iris compression: tiny model, 30 held-out examples\n"
            "INT8 artifacts grow and fail probability-fidelity gates on this CPU"
        )
        fig.savefig(output / "cpu-quantization.svg")
        plt.close(fig)
    path = root / "gpu/onnx.json"
    if path.exists():
        data = json.loads(path.read_text())
        if data.get("passed"):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
            for item in data["configurations"]:
                if not item.get("passed"):
                    continue
                rows = item["batches"]
                axes[0].plot(
                    [r["batch_size"] for r in rows],
                    [r["rows_per_second"] for r in rows],
                    marker="o",
                    label=item["manifest"]["precision"],
                )
                axes[1].plot(
                    [r["batch_size"] for r in rows],
                    [1000 * r["p95_seconds"] for r in rows],
                    marker="o",
                    label=item["manifest"]["precision"],
                )
            axes[0].set_ylabel("Rows / second")
            axes[1].set_ylabel("P95 batch latency (ms)")
            for ax in axes:
                ax.set_xlabel("Batch rows")
                ax.grid(alpha=0.25)
                ax.legend()
            fig.suptitle("Actual allocated GPU ONNX runtime: synchronous host-output timings")
            fig.savefig(output / "gpu-onnx.svg")
            plt.close(fig)
    path = root / "gpu/vllm.json"
    if path.exists():
        data = json.loads(path.read_text())
        if data.get("passed"):
            rows = data["suites"]
            x = [row["concurrency"] for row in rows]
            fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
            axes[0].plot(x, [row["output_tokens_per_second"] for row in rows], marker="o")
            axes[0].set_ylabel("Output tokens / second")
            axes[1].plot(x, [row["latency_seconds"]["p95"] for row in rows], marker="o")
            axes[1].set_ylabel("P95 request latency (seconds)")
            axes[2].plot(x, [1000 * row["ttft_seconds"]["p50"] for row in rows], marker="o")
            axes[2].set_ylabel("Median first-content latency (ms)")
            for ax in axes:
                ax.set_xlabel("Concurrent requests")
                ax.grid(alpha=0.25)
            fig.suptitle(
                "A10040GB: Qwen2.5-0.5B, vLLM FP16, eager FlashAttention\n"
                "24 requests per point, 64 output tokens, prefix caching off; uncertain tails"
            )
            fig.savefig(output / "gpu-vllm.svg")
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    main(args.results, args.output)
