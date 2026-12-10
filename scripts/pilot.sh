#!/usr/bin/env bash
# Validation pilot: one small dataset, one encoder, every method and ratio, one fold.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run pytest -q
uv run fec prepare
uv run fec tokens --encoders granite_small_r2
uv run fec embed --datasets climate_detection --encoders granite_small_r2
uv run fec run --datasets climate_detection --encoders granite_small_r2 --folds 0
