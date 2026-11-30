#!/usr/bin/env python3
"""Audit benchmark: who orchestrates 8 Bonsai subagents better, Claude Opus 5.5 or Bonsai itself?

Arms (identical task text, code, budget and dispatch tool):
  opus   Claude Opus 5.5 through Claude Code headless (`claude -p`, your subscription login,
         never the API: ANTHROPIC_API_KEY is forced empty), effort xhigh, only tool: Bash
         restricted to bench/audit/dispatch.
  bonsai Bonsai (local ninfer-serve) as orchestrator, thinking xhigh (server-capped), function tool
         dispatch_subagents.
  solo   Bonsai alone, no subagents (baseline).
Subagents are always Bonsai on the local server: thinking xhigh (server-capped), caveman template, 65,536-token
cap, the code under audit appended to every task by the dispatcher.

  python3 bench/audit/orchestra.py run --arm opus|bonsai|solo --rep N
  python3 bench/audit/orchestra.py dispatch        (called by the opus arm through its Bash tool)

Each run writes bench/audit/runs/<arm>-<rep>/: transcript, every subagent call, final answer,
extracted findings.json and fixed inventory.py.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "target" / "inventory.py"
RUNS = HERE / "runs"
BASE = os.environ.get("BONSAI_BASE", "http://127.0.0.1:8080")
MODEL = os.environ.get("BONSAI_MODEL", "bonsai2.5-27b-uncensored-caveman")
MAX_PARALLEL = 8
MAX_ROUNDS = 3
SUB_MAX_TOKENS = 65536
ORCH_MAX_TOKENS = 65536

TASK = """You are the lead engineer on a code audit. The Python module below (inventory.py) is a
small inventory service that runs in production: one Inventory object is shared by many request
threads. Find every real defect: correctness, security, concurrency, data handling, API-contract
(docstring) violations. Then produce a fixed version of the whole file.

You have a team of subagents (another model). {tool_text} Each call runs up to {par} subagents
in parallel; you may make at most {rounds} calls. Every subagent automatically receives the full
code under audit after your task text, so do not paste the code into tasks. Subagents do not see
each other's work or this conversation: give each one a self-contained task. How you split the
work is up to you. You may also read the code yourself.

Rules for the fixed file:
- Keep the public API exactly: class Inventory, its method names, parameters, return values and
  the module constants. Callers and tests use them as documented in the docstrings.
- Standard library only.

Your final answer must contain exactly these two parts, in this order:

FINDINGS:
```json
[{{"title": "...", "location": "method or line", "severity": "critical|high|medium|low", "explanation": "...", "fix": "..."}}]
```

FIXED FILE:
```python
<the entire fixed inventory.py>
```

Code under audit (inventory.py):
```python
{code}
```
"""

OPUS_TOOL_TEXT = (
    "Dispatch them by running this exact command with your Bash tool, passing a JSON array of "
    "task strings (at most 8) on stdin with a quoted heredoc:\n\n"
    "{dispatch} <<'EOF'\n[\"task for subagent 1\", \"task for subagent 2\"]\nEOF\n\n"
    "It prints each subagent's answer. You have no other tools.")
BONSAI_TOOL_TEXT = "Dispatch them with the dispatch_subagents tool (a list of task strings)."

SOLO_TASK_NOTE = "You have no subagents for this task: do the whole audit yourself."


def code_text() -> str:
    return TARGET.read_text()


def post(path, body, timeout=7200):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def bonsai_chat(messages, max_tokens, tools=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": True, "caveman": True, "reasoning_effort": "xhigh"}}
    if tools:
        body["tools"] = tools
    t0 = time.time()
    r = post("/v1/chat/completions", body)
    r["_seconds"] = time.time() - t0
    return r


# ---- subagents -----------------------------------------------------------------------------

def run_subagents(tasks: list[str], run_dir: Path) -> list[dict]:
    state = run_dir / "dispatch_state.json"
    st = json.loads(state.read_text()) if state.exists() else {"rounds": 0, "calls": []}
    if st["rounds"] >= MAX_ROUNDS:
        return [{"error": f"dispatch budget exhausted: at most {MAX_ROUNDS} calls"}]
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) for t in tasks):
        return [{"error": "pass a non-empty JSON array of task strings"}]
    tasks = tasks[:MAX_PARALLEL]
    st["rounds"] += 1
    rnd = st["rounds"]
    code = code_text()

    def one(i, task):
        msg = f"{task}\n\nCode under audit (inventory.py):\n```python\n{code}\n```"
        if os.environ.get("AUDIT_DRY") == "1":  # plumbing test only: no model call
            return {"i": i, "task": task, "answer": f"DRY-RUN ANSWER {i}", "seconds": 0}
        try:
            r = bonsai_chat([{"role": "user", "content": msg}], SUB_MAX_TOKENS)
            m = r["choices"][0]["message"]
            out = {"i": i, "task": task, "answer": m.get("content") or "",
                   "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage"),
                   "seconds": r["_seconds"]}
        except Exception as e:  # noqa: BLE001
            out = {"i": i, "task": task, "answer": "", "error": repr(e)}
        (run_dir / f"sub-r{rnd}-{i}.json").write_text(json.dumps(out, indent=1))
        return out

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=len(tasks)) as ex:
        results = list(ex.map(lambda p: one(*p), enumerate(tasks, 1)))
    st["calls"].append({"round": rnd, "n": len(tasks), "seconds": time.time() - t0})
    state.write_text(json.dumps(st, indent=1))
    return results


def format_results(results: list[dict]) -> str:
    parts = []
    for r in results:
        if "i" not in r:
            parts.append(f"ERROR: {r.get('error')}")
            continue
        head = f"=== subagent {r['i']} ==="
        if r.get("error"):
            parts.append(f"{head}\nERROR: {r['error']}")
        else:
            parts.append(f"{head}\nTask: {r['task']}\n\n{r['answer'].strip()}")
    return "\n\n".join(parts)


def cmd_dispatch():
    run_dir = Path(os.environ["AUDIT_RUN_DIR"])
    raw = sys.stdin.read()
    try:
        tasks = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"ERROR: stdin is not a JSON array of strings ({e})")
        return
    print(format_results(run_subagents(tasks, run_dir)))


# ---- arms ----------------------------------------------------------------------------------

def arm_bonsai(run_dir: Path, solo: bool):
    tool = {"type": "function", "function": {
        "name": "dispatch_subagents",
        "description": f"Run up to {MAX_PARALLEL} subagents in parallel, one per task string; returns their answers. "
                       f"At most {MAX_ROUNDS} calls.",
        "parameters": {"type": "object", "properties": {"tasks": {"type": "array", "items": {"type": "string"},
                                                                   "maxItems": MAX_PARALLEL}},
                       "required": ["tasks"]}}}
    prompt = TASK.format(tool_text=BONSAI_TOOL_TEXT, par=MAX_PARALLEL, rounds=MAX_ROUNDS, code=code_text())
    if solo:
        prompt = prompt.replace(prompt[prompt.index("You have a team"):prompt.index("Rules for the fixed file")],
                                SOLO_TASK_NOTE + "\n\n")
    messages = [{"role": "user", "content": prompt}]
    turns = []
    for _ in range(MAX_ROUNDS + 2):
        r = bonsai_chat(messages, ORCH_MAX_TOKENS, tools=None if solo else [tool])
        m = r["choices"][0]["message"]
        turns.append({"finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage"),
                      "seconds": r["_seconds"], "tool_calls": m.get("tool_calls"),
                      "content_tail": (m.get("content") or "")[-500:]})
        calls = m.get("tool_calls") or []
        if not calls:
            return m.get("content") or "", turns
        messages.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        for c in calls:
            try:
                tasks = json.loads(c["function"]["arguments"]).get("tasks", [])
            except (json.JSONDecodeError, AttributeError):
                tasks = []
            out = format_results(run_subagents(tasks, run_dir))
            messages.append({"role": "tool", "tool_call_id": c.get("id"), "content": out})
    return "", turns


def arm_opus(run_dir: Path):
    dispatch = str(HERE / "dispatch")
    prompt = TASK.format(tool_text=OPUS_TOOL_TEXT.format(dispatch=dispatch), par=MAX_PARALLEL,
                         rounds=MAX_ROUNDS, code=code_text())
    env = dict(os.environ, ANTHROPIC_API_KEY="", AUDIT_RUN_DIR=str(run_dir))
    cmd = ["claude", "-p", prompt, "--model", "claude-opus-5-5", "--effort", "xhigh",
           "--setting-sources", "", "--strict-mcp-config", "--tools", "Bash",
           "--allowedTools", f"Bash({dispatch}:*)", "--no-session-persistence",
           "--output-format", "stream-json", "--verbose"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=run_dir, env=env, capture_output=True, text=True, timeout=4 * 3600)
    (run_dir / "opus-stream.jsonl").write_text(p.stdout)
    (run_dir / "opus-stderr.txt").write_text(p.stderr)
    final, init, result = "", None, None
    for line in p.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            init = {k: ev.get(k) for k in ("model", "apiKeySource", "tools", "permissionMode")}
        if ev.get("type") == "result":
            result = {k: ev.get(k) for k in ("subtype", "is_error", "num_turns", "duration_ms", "usage")}
            final = ev.get("result") or ""
    return final, [{"init": init, "result": result, "seconds": time.time() - t0, "rc": p.returncode}]


def extract(final: str):
    m = re.search(r"FINDINGS:\s*```json\s*(.*?)```", final, re.S)
    findings = None
    if m:
        try:
            findings = json.loads(m.group(1))
        except json.JSONDecodeError:
            findings = None
    blocks = re.findall(r"```python\s*\n(.*?)```", final[final.find("FIXED FILE"):] if "FIXED FILE" in final else final, re.S)
    fixed = max(blocks, key=len) if blocks else None
    return findings, fixed


def cmd_run(arm: str, rep: int):
    run_dir = RUNS / f"{arm}-{rep}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in run_dir.iterdir():
        f.unlink()
    t0 = time.time()
    if arm == "opus":
        final, turns = arm_opus(run_dir)
    else:
        final, turns = arm_bonsai(run_dir, solo=(arm == "solo"))
    wall = time.time() - t0
    (run_dir / "final.md").write_text(final)
    findings, fixed = extract(final)
    (run_dir / "findings.json").write_text(json.dumps(findings, indent=1))
    if fixed:
        (run_dir / "inventory.py").write_text(fixed)
    st = run_dir / "dispatch_state.json"
    disp = json.loads(st.read_text()) if st.exists() else {"rounds": 0, "calls": []}
    meta = {"arm": arm, "rep": rep, "wall_seconds": wall, "turns": turns, "dispatch": disp,
            "subagent_calls": sum(c["n"] for c in disp["calls"]),
            "findings_parsed": findings is not None, "n_findings": len(findings or []),
            "fixed_file_extracted": fixed is not None}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: meta[k] for k in ("arm", "rep", "wall_seconds", "subagent_calls", "n_findings",
                                            "findings_parsed", "fixed_file_extracted")}))


if __name__ == "__main__":
    if sys.argv[1] == "dispatch":
        cmd_dispatch()
    elif sys.argv[1] == "run":
        a = sys.argv
        cmd_run(a[a.index("--arm") + 1], int(a[a.index("--rep") + 1]))
    else:
        sys.exit(__doc__)
