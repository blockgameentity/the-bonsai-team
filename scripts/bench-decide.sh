#!/usr/bin/env bash
# Trimmed decision runs (MTP config, xhigh, caveman on, default sampling, VRAM guard on each):
#  1) speed sweep: base, Gumbel, MTP 2 / 4, adaptive up to 5, and 8 lanes at 1/4/8 agents
#  2) past 256K: YaRN's cost on short prompts, then ~512K recall/speed with YaRN, with and without
#     the 4,096-key MTP draft window, on 8 lanes; linear interpolation only if YaRN costs > 0.1%.
set -uo pipefail
cd "$(dirname "$0")/.."
py() { nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#python3 -c python3 -I bench/harness.py "$@"; }
M=configs/bonsai2.5-mtp-agents.ini
A=models/Ternary-Bonsai-2.5-27B-Uncensored-Caveman-PQ2_0-ninfer-v3.ninfer
C="concurrency --config $M --reps 2 --max-tokens 1024 --levels 1 4"
py $C --label speed-base
py $C --label speed-gumbel    --server-arg=--gumbel-sampling
py $C --label speed-mtp2      --server-arg=--draft-tokens=2
py $C --label speed-mtp4      --server-arg=--draft-tokens=4
py $C --label speed-adaptive5 --server-arg=--draft-tokens=5 --server-arg=--adaptive-mtp
py concurrency --config $M --reps 2 --max-tokens 1024 --levels 1 4 8 --label speed-lanes8 --server-arg=--max-concurrency=8

py perplexity --config "$A" --kv-dtype rk4v4 --label ppl-uncensored-rk4v4-yarn2 --server-arg=--rope-yarn-factor=2
L="context --config $M --depths 516096 --server-arg=--max-concurrency=8 --server-arg=--max-context=524288"
py $L --label longctx-yarn        --server-arg=--rope-yarn
py $L --label longctx-yarn-window --server-arg=--rope-yarn --server-arg=--mtp-attention-window=4096
base=$(jq -r '.report.overall.ppl' bench/results/ppl-uncensored-rk4v4.json)
yarn=$(jq -r '.report.overall.ppl // empty' bench/results/ppl-uncensored-rk4v4-yarn2.json)
if [ -z "$yarn" ] || awk -v b="$base" -v y="$yarn" 'BEGIN{exit !((y-b)/b > 0.001)}'; then
  echo "YaRN short-prompt cost > 0.1% (or unmeasured): running linear interpolation at 512K"
  py $L --label longctx-linear --server-arg=--rope-scaling-factor=2
else
  echo "YaRN short-prompt cost <= 0.1%: linear interpolation skipped"
fi
