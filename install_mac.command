#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "=== MuseScore 4 OMR Importer — macOS Installer ==="

if ! command -v uv >/dev/null 2>&1; then
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[1/3] Installing uv (manages standalone Python 3.11 automatically)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

echo "[2/3] Creating local Python 3.11 environment (.venv)..."
uv venv .venv --python 3.11

echo "[3/3] Installing OMR engine (homr) and PDF dependencies..."
UV_HTTP_TIMEOUT=300 uv pip install --python .venv/bin/python -r requirements.txt

echo ""
echo "Installation complete!"
echo "Open MuseScore 4 -> Plugins -> Manage Plugins -> Enable 'OMR Importer (PDF / Image)'."
read -r -p "Press Enter to close..."
