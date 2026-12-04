"""Read exact owned allocation states without modifying the submission manifest."""

import argparse
import json
import subprocess
from pathlib import Path


def snapshot(manifest: Path) -> dict:
    jobs = [j for j in json.loads(manifest.read_text())["jobs"] if not j.get("finished")]
    for job in jobs:
        if not str(job["id"]).isdecimal() or not job["name"].startswith("infergrid-"):
            raise ValueError("unreconciled or unowned allocation; inspect submission manifest")
    if not jobs:
        return {"jobs": []}
    result = subprocess.run(
        [
            "sacct",
            "-n",
            "-P",
            "-j",
            ",".join(str(j["id"]) for j in jobs),
            "--format=JobIDRaw,JobName%100,State",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    rows = {r[0]: r for line in result.stdout.splitlines() if len(r := line.split("|")) >= 3}
    states = []
    for job in jobs:
        row = rows.get(str(job["id"]))
        if row and row[1] != job["name"]:
            raise ValueError("scheduler ownership does not match")
        state = row[2].split()[0].rstrip("+") if row else "ACCOUNTING_PENDING"
        if not state.replace("_", "").isalpha():
            raise ValueError("invalid scheduler state")
        states.append({"id": str(job["id"]), "state": state})
    return {"jobs": states}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    print(json.dumps(snapshot(parser.parse_args().manifest)))
