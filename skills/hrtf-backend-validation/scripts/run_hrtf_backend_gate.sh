#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../" && pwd)"

python "${REPO_ROOT}/scripts/validation/hrtf_backend_gate.py" \
  --backends tf,torch \
  "$@"

