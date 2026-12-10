#!/usr/bin/env bash
# Extra timing points for the cost estimate, kept apart from the benchmark results.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run fec embed --datasets climate_detection banking77 --encoders granite_small_r2 gte_modernbert
uv run fec --results results/calibration run --folds 0 \
  --datasets climate_detection banking77 --encoders granite_small_r2 gte_modernbert
uv run python scripts/estimate_cost.py
uv run python scripts/diagnose_c_grid.py
