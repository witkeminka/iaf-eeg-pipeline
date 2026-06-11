#!/usr/bin/env bash
# One-time setup — run this if you see: ModuleNotFoundError: No module named 'iaf_pipeline'
set -euo pipefail
cd "$(dirname "$0")"

echo "==> Creating virtual environment (if needed)..."
python3 -m venv .venv

echo "==> Activating venv..."
source .venv/bin/activate

echo "==> Installing project + dashboard..."
pip install ".[dashboard]"

echo ""
echo "Setup OK. Test with:"
echo "  source .venv/bin/activate"
echo "  iaf-pipeline demo"
echo "  iaf-pipeline dashboard"
