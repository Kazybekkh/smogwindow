#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
if [ ! -f models/quantile_models.joblib ]; then
  python3 scripts/fetch_and_train.py
fi
python3 app.py
