# Sourced by the overnight runners: start and stop THE config's server under the VRAM
# watchdog, and wait until it answers. Not executable on its own.
#
#   start_server [extra ninfer-serve flags...]   # sets SERVER_PID, writes bench/logs/<stage>.server.log
#   stop_server                                  # SIGTERM (NInfer's single Ctrl+C only asks)

SERVER_URL="${SERVER_URL:-http://127.0.0.1:8080}"
SERVER_PID=""

start_server() {
  local log="bench/logs/${STAGE:-server}.server.log"
  mkdir -p bench/logs
  if curl -fs --max-time 2 "$SERVER_URL/v1/models" >/dev/null 2>&1; then
    echo "start_server: something already answers on $SERVER_URL; stop it first" >&2
    return 1
  fi
  scripts/serve.sh configs/bonsai2.5-agents.ini "$@" >"$log" 2>&1 &
  SERVER_PID=$!
  local waited=0
  until curl -fs --max-time 2 "$SERVER_URL/v1/models" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "start_server: the server exited during startup; see $log" >&2
      tail -5 "$log" >&2
      return 1
    fi
    sleep 2
    waited=$((waited + 2))
    if [ "$waited" -ge 600 ]; then
      echo "start_server: not ready after 600 s; see $log" >&2
      stop_server
      return 1
    fi
  done
  echo "server ready after ${waited}s (pid $SERVER_PID, flags: ${*:-none})"
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill -TERM "$SERVER_PID" 2>/dev/null || true
  local waited=0
  while kill -0 "$SERVER_PID" 2>/dev/null && [ "$waited" -lt 120 ]; do
    sleep 1
    waited=$((waited + 1))
  done
  kill -KILL "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
