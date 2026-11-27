#!/usr/bin/env bash
# The overnight run (~8-9 h on this machine), in the order the measurements depend on:
#
#   1 ladder   renai ladder A-E on renai's dev-v1 corpus      scripts/bench-renai-ladder.sh  ~3-4 h
#   2 aa       AA-style evals, single Bonsai vs Bonsai team   bench/aa/{run,judge,score}.py  ~3-4 h
#   3 ngram    n-gram copy drafting A/B, last                 scripts/bench-ngram.sh         ~40 min
#
#   scripts/overnight.sh                 # all three
#   STAGES="aa ngram" scripts/overnight.sh
#
# Before starting: nothing else on the GPU (the server sizes its KV pool from the VRAM free
# at startup, and the watchdog stops it below 1 GiB free), and for HLE-Diamond the gated
# data fetched once: HF_TOKEN=... python3 -I bench/aa/fetch.py --hle
#
# AA subset sizes (stratified, deterministic): AA_OMNI_SINGLE=300 (all) AA_OMNI_TEAM=60
# AA_HLE_SINGLE=250 AA_HLE_TEAM=30. Every stage resumes where it stopped when rerun.
set -uo pipefail
cd "$(dirname "$0")/.."
. scripts/lib-server.sh
PY=/nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3
STAGES="${STAGES:-ladder aa ngram}"
mkdir -p bench/logs
log="bench/logs/overnight-$(date +%Y%m%d-%H%M).log"
exec > >(tee -a "$log") 2>&1
echo "overnight: stages [$STAGES], log $log, started $(date)"
nvidia-smi --query-gpu=memory.free --format=csv,noheader 2>/dev/null | sed 's/^/free VRAM at start: /'

trap 'stop_server' EXIT

for stage in $STAGES; do
  echo "== stage $stage ($(date +%H:%M))"
  case "$stage" in
    ladder)
      scripts/bench-renai-ladder.sh || echo "stage ladder failed; continuing" ;;
    aa)
      [ -f bench/aa/data/prompts.json ] || $PY -I bench/aa/fetch.py
      # The team arm runs renai's release build, which the ladder builds; build it if not.
      ( cd /home/desu/proj/renai && nix develop -c cargo build -q --release -p renai-cli ) \
        > bench/logs/aa-build.log 2>&1 || { echo "renai release build failed"; continue; }
      STAGE=aa start_server || { echo "stage aa: no server"; continue; }
      runs=("omniscience single ${AA_OMNI_SINGLE:-300}" "omniscience team ${AA_OMNI_TEAM:-60}")
      if [ -f bench/aa/data/hle-diamond.jsonl ]; then
        runs+=("hle single ${AA_HLE_SINGLE:-250}" "hle team ${AA_HLE_TEAM:-30}")
      else
        echo "HLE-Diamond not fetched (gated): skipping it"
      fi
      for spec in "${runs[@]}"; do
        set -- $spec
        limit_arg=(--limit "$3")
        stem="$1-$2-$3"
        [ "$1" = omniscience ] && [ "$3" = 300 ] && { limit_arg=(); stem="$1-$2"; }
        echo "-- $1 / $2 / ${3} questions ($(date +%H:%M))"
        $PY -I bench/aa/run.py --eval "$1" --arm "$2" "${limit_arg[@]}"
        $PY -I bench/aa/judge.py "bench/results/aa/$stem.answers.jsonl"
      done
      $PY -I bench/aa/score.py
      stop_server ;;
    ngram)
      stop_server
      scripts/bench-ngram.sh || echo "stage ngram failed" ;;
    *) echo "unknown stage $stage" ;;
  esac
done
echo "overnight: done $(date)"
