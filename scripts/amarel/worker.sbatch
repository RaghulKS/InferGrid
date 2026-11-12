#!/usr/bin/env bash
set -euo pipefail
# Submit with submit.py, which supplies verified partition/resources and tracks ID.
: "${SLURM_JOB_ID:?must run inside an authorized SLURM allocation}"
: "${INFERGRID_WORKSPACE:?absolute InferGrid-owned workspace required}"
: "${INFERGRID_TARGET:?private control-plane address required}"
: "${INFERGRID_TOKEN_FILE:?private token file required}"
case "${SLURM_JOB_NAME:-}" in infergrid-*) ;; *) echo 'wrong job ownership' >&2; exit 2 ;; esac
cd "$INFERGRID_WORKSPACE"
export HF_HOME="$INFERGRID_WORKSPACE/.local/huggingface"
export XDG_CACHE_HOME="$INFERGRID_WORKSPACE/.local/cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
exec .venv/bin/infergrid worker --target "$INFERGRID_TARGET" \
  --id "infergrid-slurm-$SLURM_JOB_ID" --artifacts "$INFERGRID_WORKSPACE/artifacts" \
  --provider CUDAExecutionProvider --capacity 8
