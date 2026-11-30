#!/usr/bin/env bash
# Validation of THE config (configs/bonsai2.5-agents.ini), then the audit benchmark last.
# Real circumstances: thinking xhigh, caveman, default sampling, 65,536-token answer cap.
# The thinking itself is bounded by the config, not by this script: `default-thinking-budget = 98304` and
# `preserve-thinking = false` in configs/bonsai2.5-agents.ini, so a run here measures the settings an agent
# actually gets. Pass --default-thinking-budget 0 (unlimited) on the server to reproduce the older numbers.
set -uo pipefail
cd "$(dirname "$0")/.."
py() { nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#python3 -c python3 -I bench/harness.py "$@"; }
F=configs/bonsai2.5-agents.ini
py startup     --config "$F" --label final-startup
py concurrency --config "$F" --label final-fullanswers --levels 1 8 --reps 1 --max-tokens 65536
py context     --config "$F" --label final-context --depths 32768 131072 262144
py stress      --config "$F" --label final-stress --burst 28 --agents 8 --pool-sizes 98304
py soak        --config "$F" --label final-soak --agents 8 --seconds 300 --max-tokens 65536
py caveman     --config "$F" --label final-caveman --max-tokens 65536
/nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3 -I bench/audit/run_all.py --config "$F" --reps 2
