#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../" && pwd)"

if [[ -z "${NEMS_DB_RECORDING_URI:-}" ]]; then
  echo "NEMS_DB_RECORDING_URI is not set." >&2
  echo "Set it to a nems_db recording URI, e.g. http://potoroo/baphy/271/gus016c-a2" >&2
  exit 2
fi

BACKEND="${1:-tf}"
shift || true

python "${REPO_ROOT}/scripts/validation/backend_validation.py" \
  --mode smoke \
  --backend "${BACKEND}" \
  --recording-uri "${NEMS_DB_RECORDING_URI}" \
  "$@"
