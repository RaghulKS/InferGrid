#!/usr/bin/env bash
set -euo pipefail
# Read-only login-node discovery. Do not run inference here.
printf 'Storage\n'
df -h "$HOME"
printf 'Partitions\n'
sinfo -h -o '%P %a %l %G'
printf 'Available environment tools\n'
command -v python3 || true
command -v uv || true
command -v sbatch
if type module >/dev/null 2>&1; then
  module -t avail cuda python 2>&1
fi
