#!/usr/bin/env bash
# N-gram copy drafting on THE config (docs/ngram.md, "Evaluate"): off vs the default (15-token copies,
# 12-token minimum match) vs a looser 8-token minimum match, on the same agent-shaped requests at xhigh.
# The default arm also runs the 3-turn session test for the RAM archive (X-NInfer-Draft-Session).
# Copies wider than 15 tokens are only allowed at --max-concurrency 1, so 15 is the ceiling for 8 lanes.
set -uo pipefail
cd "$(dirname "$0")/.."
py() { nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#python3 -c python3 -I bench/harness.py "$@"; }
F=configs/bonsai2.5-agents.ini
py ngram --config "$F" --label ngram-default --ngram-archive
py ngram --config "$F" --label ngram-off --server-arg=--ngram-draft-tokens=0
py ngram --config "$F" --label ngram-match8 --server-arg=--ngram-min-match=8
