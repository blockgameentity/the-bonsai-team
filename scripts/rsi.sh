#!/usr/bin/env bash
# Single entry point for bounded autonomous Continual Recursive Self-Improvement (CRSI) campaigns.
#
# Examples:
#   scripts/rsi.sh --domain harness --rounds 3 --memory-mode full_sim
#   scripts/rsi.sh --domain harness --rounds 3 --memory-mode none
#   scripts/rsi.sh --resume rsi/checkpoints/<campaign>.json
#
# Stopping safely: create `rsi/STOP` (or pass --rounds / --max-duration-minutes).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3
exec "$PY" -I rsi/campaign.py "$@"
