#!/usr/bin/env bash
# The renai ladder: one change per arm, measured on renai's own corpora with renai-bench
# (renai AGENTS.md §27: baseline, one change per experiment, paired dev runs, held-out once).
#
#   A  a-baseline   renai on the bonsai-team branch, nothing Bonsai-specific on
#   B  b-verify     A + agent.verify_before_done
#   C  c-team       B + the bonsai-team plugin (fixed 8-worker fan-out)
#   D  d-best-of-2  C with the plugin's DEFAULT_BEST_OF = 2
#   E  e-loop       C, served with NInfer's --reasoning-loop conclude
#
# Environment (all optional):
#   ARMS="a b c d e"   CORPUS=dev-v1   REPS=1   HELDOUT=0 (1: also run HELDOUT_ARM on held-v1)
#   HELDOUT_ARM=c-team   RENAI=/home/desu/proj/renai   WORK=/var/tmp/bonsai-renai-bench
#
# Writes bench/results/renai-ladder.json (arm -> renai-bench report) and bench/logs/ladder-*.
# The server is started and stopped here; nothing else may hold the GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
. scripts/lib-server.sh
ARMS="${ARMS:-a b c d e}"
CORPUS="${CORPUS:-dev-v1}"
REPS="${REPS:-1}"
HELDOUT="${HELDOUT:-0}"
HELDOUT_ARM="${HELDOUT_ARM:-c-team}"
RENAI="${RENAI:-/home/desu/proj/renai}"
WORK="${WORK:-/var/tmp/bonsai-renai-bench}"
ROOT="$PWD"
RESULTS="$ROOT/bench/results/renai-ladder.json"
mkdir -p "$WORK" bench/results bench/logs

# The plugin as installed, and a best-of-2 copy that differs in exactly one constant.
PLUGINS="$WORK/plugins"
PLUGINS_BEST2="$WORK/plugins-best-of-2"
rm -rf "$PLUGINS" "$PLUGINS_BEST2"
mkdir -p "$PLUGINS/bonsai-team" "$PLUGINS_BEST2/bonsai-team"
cp .renai/plugins/bonsai-team/init.luau "$PLUGINS/bonsai-team/init.luau"
sed 's/^local DEFAULT_BEST_OF = 1$/local DEFAULT_BEST_OF = 2/' .renai/plugins/bonsai-team/init.luau \
  > "$PLUGINS_BEST2/bonsai-team/init.luau"
grep -q '^local DEFAULT_BEST_OF = 2$' "$PLUGINS_BEST2/bonsai-team/init.luau" \
  || { echo "ladder: could not make the best-of-2 plugin copy" >&2; exit 1; }

arm_name() {
  case "$1" in
    a) echo a-baseline ;; b) echo b-verify ;; c) echo c-team ;; d) echo d-best-of-2 ;; e) echo e-loop ;;
    *) echo "$1" ;;
  esac
}

# One renai-bench campaign; prints the report it wrote.
campaign() {
  local arm="$1" corpus="$2" split="$3"
  local settings="$ROOT/bench/renai/arm-$arm.toml"
  local plugins=""
  case "$arm" in c-team|e-loop) plugins="$PLUGINS" ;; d-best-of-2) plugins="$PLUGINS_BEST2" ;; esac
  # renai-bench names its report report.md unless told otherwise, so each arm gets its own.
  local out="$ROOT/bench/results/renai-ladder/$arm-$corpus.md"
  mkdir -p "$(dirname "$out")"
  rm -f "$out" "${out%.md}.json"
  (
    cd "$RENAI" || exit 1
    # Any value: the engine checks no key. Distinctive, so renai-bench's own check that no
    # credential reaches a report cannot mistake ordinary words in it for the key.
    export RENAI_BENCH_RENAI_SETTINGS="$settings" LLAMA_API_KEY=bonsai-bench-placeholder-7f3a9c
    if [ -n "$plugins" ]; then export RENAI_BENCH_RENAI_PLUGINS="$plugins"; fi
    nix develop -c cargo run -q --release -p renai-bench-autonomous --bin renai-bench -- \
      --live --corpus "bench/autonomous/$corpus" ${split:+--split "$split"} --harness renai \
      --model local/bonsai2.5-27b --repetitions "$REPS" --budget-usd 1 --work "$WORK/trials" \
      --out "$out"
  ) > "bench/logs/ladder-$arm-$corpus.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -f "$out" ]; then
    echo "ladder: $arm on $corpus failed (rc $rc); see bench/logs/ladder-$arm-$corpus.log" >&2
    echo ""
    return 1
  fi
  echo "$out"
}

record() {  # arm corpus report
  /nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3 -I - "$RESULTS" "$@" <<'EOF'
import json, sys, time
from pathlib import Path
path, arm, corpus, report = Path(sys.argv[1]), *sys.argv[2:5]
data = json.loads(path.read_text()) if path.exists() else {"runs": []}
data["runs"].append({"arm": arm, "corpus": corpus, "report": report or None,
                     "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
path.write_text(json.dumps(data, indent=1))
EOF
}

# Release build of renai and renai-bench once, before the clock matters.
( cd "$RENAI" && nix develop -c cargo build -q --release -p renai-cli -p renai-bench-autonomous ) \
  > bench/logs/ladder-build.log 2>&1 || { echo "ladder: release build failed" >&2; exit 1; }

current_flags=""
for letter in $ARMS; do
  arm=$(arm_name "$letter")
  flags=""
  [ "$arm" = e-loop ] && flags="--reasoning-loop conclude"
  if [ -z "$SERVER_PID" ] || [ "$flags" != "$current_flags" ]; then
    stop_server
    STAGE="ladder-$arm" start_server $flags || exit 1
    current_flags="$flags"
  fi
  echo "== arm $arm on $CORPUS (x$REPS)"
  report=$(campaign "$arm" "$CORPUS" "")
  record "$arm" "$CORPUS" "$report"
  echo "   report: ${report:-none}"
done

if [ "$HELDOUT" = 1 ]; then
  # Held-out is a gate consulted once per candidate (renai AGENTS.md §27.2): record it in
  # renai's bench/autonomous/README.md after this run.
  flags=""
  [ "$HELDOUT_ARM" = e-loop ] && flags="--reasoning-loop conclude"
  if [ "$flags" != "$current_flags" ]; then stop_server; STAGE="ladder-heldout" start_server $flags || exit 1; fi
  echo "== held-out gate: $HELDOUT_ARM on held-v1"
  report=$(campaign "$HELDOUT_ARM" held-v1 heldout)
  record "$HELDOUT_ARM" held-v1 "$report"
  echo "   report: ${report:-none}  (count this consultation in renai's bench/autonomous/README.md)"
fi
stop_server
echo "ladder done: $RESULTS"
