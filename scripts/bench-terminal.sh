#!/usr/bin/env bash
# Terminal-Bench 4.1 and Terminal-Bench-Science 0.1 through Harbor, on rootless Podman.
# SETUP ONLY, NOT VALIDATED ON THIS MACHINE: running Harbor was not permitted during setup.
# Run the oracle check first; it proves the container side works before any model time is spent.
#
#   scripts/bench-terminal.sh oracle     # Harbor's reference solutions, 1 attempt: environment check
#   scripts/bench-terminal.sh single     # one Bonsai through mini-swe-agent (AA's harness), 3 attempts
#
# Prerequisites (yours to run):
#   uv tool install harbor               # https://github.com/harbor-framework/harbor
#   the Bonsai server reachable from containers (see NETWORK below)
#
# Datasets follow AA v5.0.2: Terminal-Bench 4.1 (66 tasks, 3 repeats, pass@1) and
# Terminal-Bench-Science 0.1 (70 tasks, 3 repeats). Check the exact names with
# `harbor datasets list`; override with TB_DATASETS.
#
# NETWORK: mini-swe-agent runs in the task container and calls the model there, but NInfer
# listens on 127.0.0.1 (configs/bonsai2.5-agents.ini). Rootless Podman's default network
# does not reach the host's loopback. Either start the server with `--host 0.0.0.0`
# (reachable from your LAN too: firewall it) or use a Podman network option that maps the
# host loopback; then set MODEL_BASE_URL to the address the containers see.
#
# The Bonsai *team* arm is not set up for Terminal-Bench: it needs renai inside every task
# container (a renai build runnable without /nix/store, plus the plugin), which Harbor's
# installed-agent mechanism can provide but nothing here has built or tested.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-oracle}"
TB_DATASETS="${TB_DATASETS:-terminal-bench/terminal-bench@4.1 terminal-bench-science/terminal-bench-science@0.1}"
MODEL_BASE_URL="${MODEL_BASE_URL:-http://host.containers.internal:8080/v1}"
JOBS="$PWD/bench/results/terminal"
command -v harbor >/dev/null || { echo "harbor is not installed: uv tool install harbor" >&2; exit 1; }

# Rootless Podman as the Docker endpoint Harbor's local environment talks to, with the
# project's own image policy (bench/containers), not a change to user or system config.
export XDG_CONFIG_HOME="$PWD/bench/containers/xdg"
mkdir -p "$XDG_CONFIG_HOME/containers"
cp bench/containers/policy.json bench/containers/registries.conf "$XDG_CONFIG_HOME/containers/"
socket="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/podman/bonsai-bench.sock"
podman_bin=(nix shell github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f#podman -c podman)
"${podman_bin[@]}" system service --time=0 "unix://$socket" &
service=$!
trap 'kill $service 2>/dev/null || true' EXIT
for _ in $(seq 30); do [ -S "$socket" ] && break; sleep 1; done
export DOCKER_HOST="unix://$socket"

mkdir -p "$JOBS"
for dataset in $TB_DATASETS; do
  name=$(echo "$dataset" | tr '/@' '__')
  case "$mode" in
    oracle)
      harbor run -d "$dataset" --agent oracle -k 1 --n-concurrent 2 --jobs-dir "$JOBS/oracle-$name" ;;
    single)
      # AA: mini-swe-agent, its default config and prompts, 3 attempts, pass@1.
      OPENAI_API_BASE="$MODEL_BASE_URL" OPENAI_BASE_URL="$MODEL_BASE_URL" OPENAI_API_KEY=unused \
        harbor run -d "$dataset" --agent mini-swe-agent \
        --model "openai/bonsai2.5-27b-uncensored-caveman" -k 3 --n-concurrent 4 \
        --jobs-dir "$JOBS/single-$name" ;;
    *) echo "usage: $0 oracle|single" >&2; exit 2 ;;
  esac
done
