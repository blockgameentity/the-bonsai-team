#!/usr/bin/env bash
# The long measurement phases on both final configs (thinking xhigh, caveman on, default sampling),
# all through bench/harness.py under the VRAM guard. Results: bench/results/<phase>-<cfg>.json.
set -uo pipefail
cd "$(dirname "$0")/.."
py() { nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#python3 -c python3 -I bench/harness.py "$@"; }
D=configs/bonsai2.5-dspine-agents.ini
M=configs/bonsai2.5-mtp-agents.ini
for c in "dspine7:$D" "mtp3:$M"; do
  n=${c%%:*}; f=${c#*:}
  py startup --config "$f" --label "startup-$n"
  py context --config "$f" --label "context-$n"
  py prefix  --config "$f" --label "prefix-$n"
  py stress  --config "$f" --label "stress-$n"
  py soak    --config "$f" --label "soak-$n" --seconds 600 --max-tokens 1024
done
# caveman on vs off is a template effect, independent of the drafter: measured once, with DSpine 7
py caveman --config "$D" --label caveman-dspine7 --max-tokens 8192
