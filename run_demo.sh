#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install ".[dashboard]" -q
python -c "import iaf_pipeline" 2>/dev/null || {
  echo "Package missing — reinstalling..."
  pip install ".[dashboard]"
}

iaf-pipeline demo --limit 5
echo ""
echo "Static demo:  open demo/index.html"
echo "Dashboard:    iaf-pipeline dashboard"
