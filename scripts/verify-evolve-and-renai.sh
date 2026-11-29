#!/usr/bin/env bash
set -euo pipefail
cd /home/desu/proj/the-bonsai-team
export NINFER_CUDA_SYNC=spin
PY=/nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3

/home/desu/proj/ninfer-all/build-sm89-gcc16-sfu/apps/ninfer-serve \
  --config configs/bonsai2.5-agents.ini \
  --max-context 262144 --host-cache-mib 2048 --port 8080 >/tmp/eval12-fix-serve.log 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT

for _ in $(seq 1 90); do
  if ! kill -0 "$SPID" 2>/dev/null; then cat /tmp/eval12-fix-serve.log; exit 1; fi
  if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then break; fi
  sleep 0.5
done

echo "=== 1. Re-verifying EVOLVE (12 tasks) with fixed thinking_budget + UNPARSED filter ==="
"$PY" - << 'PYEOF'
import json
from pathlib import Path
from rsi.evaluator import evaluate_harness

r = evaluate_harness(Path("/home/desu/proj/the-bonsai-team"), split="evolve", arm="team", base_url="http://127.0.0.1:8080")
fails = [f"{tid}(got={t.get('got')},exp={t.get('expected')})" for tid, t in r["tasks"].items() if not t.get("passed")]
print(f"evolve_team_fixed: {r['passed']}/{r['total']} ({r['score']:.1f}%) wall={r['wall_s']:.1f}s fails={fails}", flush=True)
Path("/home/desu/proj/the-bonsai-team/bench/results/eval12-evolve-team-fixed.json").write_text(json.dumps(r, indent=2))
PYEOF

echo "=== 2. Running live Renai audit parity benchmark (--allow all) ==="
"$PY" bench/audit/run_renai.py --rep 1
