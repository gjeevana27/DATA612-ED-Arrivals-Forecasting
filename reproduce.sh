#!/usr/bin/env bash
# Set up a clean environment and run the full pipeline.
#   bash reproduce.sh            full run (all experiments + one-time test evaluation)
#   bash reproduce.sh --quick    smoke test, about 10 minutes on a 2-core CPU
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python run_pipeline.py "$@"
