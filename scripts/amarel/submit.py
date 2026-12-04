"""Submit and track only InferGrid-owned SLURM jobs. Run on the remote login host."""

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def write_state(manifest: Path, state: dict) -> None:
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(temporary, manifest)


def submit(script: Path, manifest: Path, partition: str, minutes: int, gpus: int) -> str:
    """Create a short owned allocation without guessing partition or account names."""
    if not script.is_file() or not 1 <= minutes <= 240 or not 0 <= gpus <= 2:
        raise ValueError("need an existing script, 1..240 minutes, and 0..2 GPUs")
    if not partition or not all(c.isascii() and (c.isalnum() or c in "_-") for c in partition):
        raise ValueError("partition must be a discovered SLURM partition name")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lock = manifest.with_suffix(".lock")
    lock.open("x").close()
    try:
        return submit_locked(script, manifest, partition, minutes, gpus)
    finally:
        lock.unlink()


def submit_locked(script: Path, manifest: Path, partition: str, minutes: int, gpus: int) -> str:
    state = json.loads(manifest.read_text()) if manifest.exists() else {"jobs": []}
    if any(
        job["script"] == str(script.resolve()) and not job.get("finished") for job in state["jobs"]
    ):
        raise ValueError(
            "this script already has a tracked active job; inspect it before resubmitting"
        )
    name = f"infergrid-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    job = {
        "id": None,
        "name": name,
        "script": str(script.resolve()),
        "submitted_at": datetime.now(UTC).isoformat(),
        "finished": False,
    }
    state["jobs"].append(job)
    # Persist intent before sbatch: an interrupted submission must not silently duplicate work.
    write_state(manifest, state)
    result = subprocess.run(
        [
            "sbatch",
            "--parsable",
            f"--job-name={name}",
            f"--partition={partition}",
            f"--time={minutes}",
            *([f"--gres=gpu:{gpus}"] if gpus else []),
            "--cpus-per-task=4",
            "--mem=16G",
            f"--output={manifest.parent / (name + '-%j.log')}",
            str(script.resolve()),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdecimal():
        raise RuntimeError(
            f"unexpected sbatch result: {result.stdout!r}; inspect SLURM before retry"
        )
    job["id"] = job_id
    write_state(manifest, state)
    return job_id


def cancel(job_id: str, manifest: Path) -> None:
    """Fence cleanup by exact recorded job ID and scheduler-confirmed job name."""
    if not job_id.isdecimal():
        raise ValueError("job ID must be numeric")
    state = json.loads(manifest.read_text())
    owned = next((j for j in state["jobs"] if j["id"] == job_id), None)
    if not owned or not owned["name"].startswith("infergrid-"):
        raise ValueError("job ID is not in InferGrid ownership manifest")
    result = subprocess.run(
        ["squeue", "-h", "-j", job_id, "-o", "%j"], check=True, capture_output=True, text=True
    )
    if result.stdout.strip() != owned["name"]:
        raise ValueError("scheduler ownership does not match; refusing cancellation")
    subprocess.run(["scancel", job_id], check=True)


def status(job_id: str, manifest: Path) -> dict:
    """Reconcile exact tracked jobs with accounting before allowing a new submission."""
    if not job_id.isdecimal():
        raise ValueError("job ID must be numeric")
    lock = manifest.with_suffix(".lock")
    lock.open("x").close()
    try:
        state = json.loads(manifest.read_text())
        owned = next((job for job in state["jobs"] if job["id"] == job_id), None)
        if not owned or not owned["name"].startswith("infergrid-"):
            raise ValueError("job ID is not in InferGrid ownership manifest")
        result = subprocess.run(
            [
                "sacct",
                "-n",
                "-P",
                "-j",
                job_id,
                "--format=JobIDRaw,JobName%100,State,ElapsedRaw,AllocTRES%200",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        row = next(
            (
                line.split("|")
                for line in result.stdout.splitlines()
                if line.split("|")[0] == job_id
            ),
            None,
        )
        if row:
            if row[1] != owned["name"]:
                raise ValueError("accounting job ownership does not match")
            owned.update(state=row[2], elapsed_s=int(row[3]), allocated_resources=row[4])
            owned["finished"] = row[2].split()[0] in {
                "COMPLETED",
                "FAILED",
                "CANCELLED",
                "TIMEOUT",
                "OUT_OF_MEMORY",
                "NODE_FAIL",
                "PREEMPTED",
                "BOOT_FAIL",
                "DEADLINE",
                "REVOKED",
            }
            write_state(manifest, state)
        return owned
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "cancel", "status"])
    parser.add_argument("--manifest", type=Path, default=Path(".local/slurm-ownership.json"))
    parser.add_argument("--script", type=Path)
    parser.add_argument("--partition")
    parser.add_argument("--minutes", type=int, default=15)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--job-id")
    args = parser.parse_args()
    if args.action == "submit":
        if args.script is None or args.partition is None:
            parser.error("submit requires --script and --partition")
        print(submit(args.script, args.manifest, args.partition, args.minutes, args.gpus))
    else:
        if args.job_id is None:
            parser.error("cancel requires --job-id")
        if args.action == "cancel":
            cancel(args.job_id, args.manifest)
        else:
            print(json.dumps(status(args.job_id, args.manifest), indent=2))


if __name__ == "__main__":
    main()
