#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../" && pwd)"

# Default to TF/Torch parity on the canonical three-site subset.
# Extra args can override mode/scope/hyperparameters.
python "${REPO_ROOT}/scripts/validation/hrtf_real_data_parity.py" \
  --backends tf,torch \
  --siteids PRN043a,PRN044a,PRN050a \
  "$@"

