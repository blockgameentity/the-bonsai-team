#!/usr/bin/env bash
# Past the native 262,144 window on the MTP config: what YaRN costs at short prompts, and recall /
# speed at 384K and ~512K with YaRN (factor 2) and with linear interpolation (factor 2, exact below
# the native window). VRAM guard on every run.
set -uo pipefail
cd "$(dirname "$0")/.."
py() { nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#python3 -c python3 -I bench/harness.py "$@"; }
A=models/Ternary-Bonsai-2.5-27B-Uncensored-Caveman-PQ2_0-ninfer-v3.ninfer
M=configs/bonsai2.5-mtp-agents.ini
py perplexity --config "$A" --kv-dtype rk4v4 --label ppl-uncensored-rk4v4-yarn2 --server-arg=--rope-yarn-factor=2
py context --config "$M" --label longctx-yarn --depths 393216 516096 \
  --server-arg=--max-context=524288 --server-arg=--rope-yarn
py context --config "$M" --label longctx-linear --depths 516096 \
  --server-arg=--max-context=524288 --server-arg=--rope-scaling-factor=2
