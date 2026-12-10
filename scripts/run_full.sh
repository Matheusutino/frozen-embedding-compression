#!/usr/bin/env bash
# Full benchmark. Safe to interrupt and restart: finished conditions are reused.
# Do not run other heavy jobs, or two copies, at the same time: timings are results here.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run fec prepare
uv run fec tokens
uv run fec embed
uv run fec run --all
