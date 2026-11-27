#!/usr/bin/env bash
# Start ninfer-serve from this flake with a config (default: configs/bonsai2.5-agents.ini). Extra args override it.
#   scripts/serve.sh                                   # configs/bonsai2.5-agents.ini (measured best)
#   scripts/serve.sh configs/bonsai2.5-mtp-agents.ini  # MTP fallback
#   scripts/serve.sh configs/bonsai2.5-dspine-agents.ini --max-concurrency 8 --max-context 65536
set -euo pipefail
cd "$(dirname "$0")/.."
config=configs/bonsai2.5-agents.ini
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then config=$1; shift; fi
# Pinned host memory (prefix cache, mapped embedding) needs an unlimited memlock limit.
ulimit -l unlimited 2>/dev/null || echo "warning: could not raise memlock limit ($(ulimit -l)); pinned host cache may fail" >&2
# The device profile is measured or loaded from the user cache; the RTX 4090 has a built-in one.
exec nix run ./nix#serve -- --config "$config" "$@"
