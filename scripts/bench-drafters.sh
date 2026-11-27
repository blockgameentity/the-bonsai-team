#!/usr/bin/env bash
# A/B on this card: Tencent's DSpine (trained on base Qwen3.8-27B) vs PrismML's Bonsai-trained MTP
# head vs no drafter, single agent and 1/2/4/8 agents. Runs through bench/harness.py, so every
# server runs under the VRAM guard (killed if free VRAM < 1 GiB; Wayfire shares this GPU).
# Results: bench/results/*.json. Stop your own server first.
set -euo pipefail
cd "$(dirname "$0")/.."
py() { nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#python3 -c python3 -I bench/harness.py "$@"; }
D=configs/bonsai2.5-dspine-agents.ini
M=configs/bonsai2.5-mtp-agents.ini
for phase in single concurrency; do  # single: caveman on and off, 1024-token cap
  py "$phase" --config "$D" --label "$phase-dspine7" --max-tokens 1024
  py "$phase" --config "$D" --label "$phase-dspine15" --max-tokens 1024 --server-arg=--draft-tokens=15 --server-arg=--ngram-draft-tokens=15
  py "$phase" --config "$M" --label "$phase-mtp3" --max-tokens 1024
  py "$phase" --config "$M" --label "$phase-none" --max-tokens 1024 --server-arg=--spec=none
done
