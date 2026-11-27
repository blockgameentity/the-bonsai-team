#!/usr/bin/env bash
# Speed sweep on the MTP config (thinking xhigh, caveman on, default sampling), one server at a time
# under the VRAM guard. Each variant changes one thing against the base config.
set -uo pipefail
cd "$(dirname "$0")/.."
py() { nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#python3 -c python3 -I bench/harness.py "$@"; }
M=configs/bonsai2.5-mtp-agents.ini
C="concurrency --config $M --reps 2 --max-tokens 1024 --levels 1 4"
py $C --label speed-base
py $C --label speed-gumbel   --server-arg=--gumbel-sampling
py $C --label speed-mtp2     --server-arg=--draft-tokens=2
py $C --label speed-mtp4     --server-arg=--draft-tokens=4
py $C --label speed-mtp5     --server-arg=--draft-tokens=5
py $C --label speed-adaptive5 --server-arg=--draft-tokens=5 --server-arg=--adaptive-mtp
py $C --label speed-a8       --server-arg=--mlp-a8-decode
py concurrency --config $M --reps 2 --max-tokens 1024 --levels 1 4 8 --label speed-lanes8 --server-arg=--max-concurrency=8
py context --config $M --depths 131072 --label speed-ctx128k-base
py context --config $M --depths 131072 --label speed-ctx128k-window --server-arg=--mtp-attention-window=4096
