#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python scripts/bootstrap_demo_data.py
python src/run_pipeline.py
python app/server.py
