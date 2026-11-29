#!/usr/bin/env bash
# Start ninfer-serve with a config (default: configs/bonsai2.5-agents.ini) under the VRAM watchdog
# (scripts/guarded-serve.py: the server is stopped if free VRAM falls below 1 GiB, so the Wayfire
# session never runs out). Extra args override the config.
#   scripts/serve.sh                                   # configs/bonsai2.5-agents.ini (8-agent MTP 3)
#   scripts/serve.sh --mode team                       # 8-agent MTP 3 (512K KV, max c=8 tok/s)
#   scripts/serve.sh --mode fast                       # c=1 Bonsai-LoRA DSpine (max c=1 tok/s)
#   scripts/serve.sh --mode dspine15                   # full 15-draft-token Bonsai-LoRA DSpine
#   scripts/serve.sh configs/bonsai2.5-agents.ini --max-concurrency 4
set -euo pipefail
cd "$(dirname "$0")/.."
config=configs/bonsai2.5-agents.ini
if [ $# -ge 2 ] && [ "$1" = "--mode" ]; then
  case "$2" in
    team)     config=configs/bonsai2.5-agents.ini ;;
    fast)     config=configs/bonsai2.5-dspine-lora.ini ;;
    dspine15) config=configs/bonsai2.5-dspine15-lora.ini ;;
    *) echo "Unknown --mode '$2' (expected team|fast|dspine15)" >&2; exit 2 ;;
  esac
  shift 2
elif [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
  config=$1; shift
fi
# Pinned host memory (prefix cache, mapped embedding, vision tower) prefers an unlimited memlock limit;
# CUDA's own pinning works without it.
ulimit -l unlimited 2>/dev/null || true
# Paired A/B on i7-14700K + RTX 4090: spin sync gives +3.9% c=1, +5.7% c=4, +11.2% c=8 decode tok/s.
export NINFER_CUDA_SYNC="${NINFER_CUDA_SYNC:-spin}"
serve="${NINFER_SERVE_BIN:-}"
if [ -z "$serve" ]; then
  if [ -x /home/desu/proj/ninfer-all/build-sm89-gcc16-sfu/apps/ninfer-serve ]; then
    serve=/home/desu/proj/ninfer-all/build-sm89-gcc16-sfu/apps/ninfer-serve
  elif [ -x /home/desu/proj/ninfer-all/build-sm89-gcc16/apps/ninfer-serve ]; then
    serve=/home/desu/proj/ninfer-all/build-sm89-gcc16/apps/ninfer-serve
  else
    serve="$(nix build ./nix --no-link --print-out-paths)/bin/ninfer-serve"
  fi
fi
exec /nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3 -I scripts/guarded-serve.py \
  "$serve" --config "$config" "$@"
