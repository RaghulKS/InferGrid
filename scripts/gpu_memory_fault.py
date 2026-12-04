"""An allocation-local CUDA OOM negative, followed by a device health calculation."""

import argparse
import json
import os
from pathlib import Path


def run():
    if not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURM_JOB_NAME", "").startswith(
        "infergrid-"
    ):
        raise ValueError("requires an owned SLURM allocation")
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("requires exactly one allocation-visible GPU")
    free, total = torch.cuda.mem_get_info()
    # A request larger than physical memory fails without filling the device first.
    try:
        allocation = torch.empty(total * 2, device="cuda", dtype=torch.uint8)
    except torch.cuda.OutOfMemoryError:
        oom = True
    else:
        del allocation
        raise RuntimeError("oversized allocation unexpectedly succeeded")
    values = torch.ones((16, 16), device="cuda")
    healthy = bool(torch.all(values @ values == 16).item())
    return {
        "fault": "oversized CUDA allocation",
        "expected_oom_observed": oom,
        "device_healthy_after_fault": healthy,
        "total_bytes": total,
        "free_bytes_before": free,
        "scope": "Runtime OOM then CUDA health check; no worker recovery claim",
        "passed": oom and healthy,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({"passed": result["passed"]}))
