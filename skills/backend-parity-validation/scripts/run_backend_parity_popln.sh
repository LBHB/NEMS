#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../" && pwd)"

if [[ -z "${NEMS_DB_RECORDING_URI:-}" ]]; then
  echo "NEMS_DB_RECORDING_URI is not set." >&2
  echo "Set it to a nems_db recording URI, e.g. /auto/data/nems_db/recordings/...tgz" >&2
  exit 2
fi

# PopLN parity preset with STRF plotting enabled by default.
# Extra args are appended and can override defaults.
python "${REPO_ROOT}/scripts/validation/backend_validation.py" \
  --mode parity \
  --backends tf,torch \
  --recording-uri "${NEMS_DB_RECORDING_URI}" \
  --max-timebins 1600 \
  --max-cells 10 \
  --rank 8 \
  --fir-taps 15 \
  --strf-top-k 10 \
  --seed 123 \
  --two-stage-fit \
  "$@"
