# Isolated SLURM execution

Authenticate directly in a dedicated visible SSH terminal. Use an InferGrid-only
OpenSSH control socket, strict host-key verification and approved MFA. Never
record passwords, keys or MFA input. Keep socket location and private cluster
metadata in the ignored local ownership manifest.

Run `bash scripts/amarel/discover.sh` through that connection. This is read-only;
it discovers partitions and environment tools without touching other projects.
Choose an authorized GPU partition from actual scheduler output. Create a private
InferGrid workspace, virtual environment, artifact directory and cache directories.
Do not install into shared environments or run inference on login nodes.

`scripts/amarel/submit.py` runs on the remote login host. It submits a short job
with a unique `infergrid-` name, writes the exact scheduler job ID atomically and
rejects duplicate active submissions of the same script. Example after discovery:

```sh
python scripts/amarel/submit.py submit --script scripts/amarel/worker.sbatch --partition VERIFIED_PARTITION --minutes 15 --gpus 1
```

Set `INFERGRID_WORKSPACE`, `INFERGRID_TARGET` and `INFERGRID_TOKEN_FILE` to private
InferGrid-owned paths/address. GPU dependencies must be installed and smoke-tested
inside an allocation before running long experiments. The batch script verifies
SLURM ownership, respects scheduler GPU visibility and starts only its own worker.
Check status using `squeue -j EXACT_ID` and accounting using `sacct -j EXACT_ID`.
Reconcile a completed job in the local manifest before resubmitting its script.

Cancellation requires both a recorded exact ID and a matching live SLURM name:
`python scripts/amarel/submit.py cancel --job-id EXACT_ID`. Never cancel by account
or kill processes by name. If submission succeeds but output or manifest persistence
fails, inspect SLURM manually before any retry; the script must not guess ownership.
Submission intent is persisted before calling `sbatch`; uncertain submissions keep
a pending record. An exclusive manifest lock prevents concurrent duplicate submits.
After a crash, reconcile the recorded name/ID with SLURM before marking the record
finished or removing that exact InferGrid-owned stale lock.

Export only sanitized hardware/model/runtime/measurement metadata for publication.
Keep private hostnames, account allocation details, ports and job logs in `.local/`.
