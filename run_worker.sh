#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
JOB_FILE="${SCRIPT_DIR}/musescore_omr_job.json"
STATUS_FILE="${SCRIPT_DIR}/musescore_omr_status.json"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  cat > "${STATUS_FILE}" <<EOF
{
  "status": "error",
  "stage": "missing_venv",
  "message": "Local .venv not found. Run install_mac.command (macOS) or ./install_linux.sh (Linux) first."
}
EOF
  exit 1
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/omr_worker.py" --job-file "${JOB_FILE}"


