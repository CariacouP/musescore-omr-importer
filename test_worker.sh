#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
INPUT_FILE="${1:-${SCRIPT_DIR}/tests/fixtures/sample_scale-1.png}"
OUTPUT_DIR="${2:-${SCRIPT_DIR}/omr_output}"
STATUS_FILE="${OUTPUT_DIR}/.omr_status.json"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Local venv not found at ${PYTHON_BIN}. Run: uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt" >&2
  exit 1
fi

if [[ ! -f "${INPUT_FILE}" ]]; then
  echo "ERROR: Input file not found: ${INPUT_FILE}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
echo "[test_worker] Running omr_worker.py on: ${INPUT_FILE}"
MUSICXML_PATH="$("${PYTHON_BIN}" "${SCRIPT_DIR}/omr_worker.py" "${INPUT_FILE}" "${OUTPUT_DIR}" --engine homr --status-file "${STATUS_FILE}")"

echo "[test_worker] Generated: ${MUSICXML_PATH}"
if [[ ! -s "${MUSICXML_PATH}" ]]; then
  echo "ERROR: MusicXML output is missing or empty." >&2
  exit 1
fi

"${PYTHON_BIN}" -c "
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path
xml_path = Path(sys.argv[1])
status_path = Path(sys.argv[2])
root = ET.parse(xml_path).getroot().tag.split('}')[-1]
assert root in {'score-partwise', 'score-timewise'}, f'Unexpected root: {root}'
status = json.loads(status_path.read_text(encoding='utf-8'))
assert status['status'] == 'done', f'Unexpected status: {status}'
print(f'[test_worker] OK: valid <{root}> ({xml_path.stat().st_size} bytes), status=done')
" "${MUSICXML_PATH}" "${STATUS_FILE}"
