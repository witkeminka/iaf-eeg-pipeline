#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -f outputs/band_scores.csv ]]; then
  echo "No outputs yet — running demo first..."
  bash run_demo.sh
fi

source .venv/bin/activate
iaf-pipeline dashboard
