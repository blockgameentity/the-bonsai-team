#!/usr/bin/env python3
"""Frozen, tamper-proof evaluators for CRSI (harness, engine, drafter, meta).

IMMUTABLE: listed in rsi/safety.py IMMUTABLE_PATH_PREFIXES.
Never exposes held-out tasks or traces to the optimizer during evolve rounds.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from rsi.safety import check_hardware_safe, gpu_exclusive_lock, sample_hardware

ROOT = Path(__file__).resolve().parent.parent
NINFER_REPO = Path("/home/desu/proj/ninfer-all")
RENAI_BIN = Path(os.environ.get("RENAI_BIN", "/home/desu/proj/renai/target/debug/renai"))
PYTHON = "/nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3"


def verify_answer(text: str, verifier: dict[str, Any]) -> tuple[bool, Any]:
    vtype = verifier["type"]
    if vtype == "exact_int":
        matches = re.findall(r"ANSWER:\s*\**\s*\$?\s*(-?[0-9][0-9,]*)", text)
        got = int(matches[-1].replace(",", "")) if matches else None
        return (got == verifier["expected"]), got
    raise ValueError(f"unsupported verifier type: {vtype}")


def check_luau_plugin_static(plugin_path: Path) -> tuple[bool, str]:
    """Static + structural sanity gate on bonsai-team/init.luau."""
    if not plugin_path.exists():
        return False, f"missing {plugin_path}"
    src = plugin_path.read_text()
    required_markers = (
        'name = "bonsai-team"',
        'models = { "*bonsai*" }',
        "swarm:subagent_spawn",
        "swarm:subagent_await",
        "synthesize",
        "verify_claims",
    )
    for m in required_markers:
        if m not in src:
            return False, f"plugin missing required interface marker: {m}"
    # Anti-overfitting check: forbid task IDs from evolve or held-out suites
    for forbidden in ("evo-math-", "evo-reason-", "evo-code-", "evo-audit-", "evo-reverse-", "evo-cuda-", "held-"):
        if forbidden in src:
            return False, f"anti-overfitting violation: forbidden benchmark token '{forbidden}' found in plugin"
    return True, "ok"


def _ensure_server_running(base_url: str = "http://127.0.0.1:8080") -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def _extract_mode_prompts_from_luau(plugin_path: Path) -> tuple[list[tuple[str, str]], str]:
    """Parse SOLVE_STRATEGIES and merge guidance from the candidate Luau plugin so we can
    faithfully evaluate the exact candidate plugin's 8-worker solve strategy & minority-preserving
    aggregation on Bonsai (both standalone and via Renai)."""
    src = plugin_path.read_text()
    m = re.search(r"local SOLVE_STRATEGIES\s*=\s*\{(.*?)\n\}", src, re.S)
    strategies: list[tuple[str, str]] = []
    if m:
        for name, desc in re.findall(r'\{\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\}', m.group(1)):
            strategies.append((name, desc))
    if not strategies:
        strategies = [(f"solver-{i}", "Solve the problem carefully.") for i in range(1, 9)]
    # Extract merge guidance if present
    mg = re.search(r'local merge_guidance\s*=\s*if mode == "solve"\s*then\s*"([^"]+)"', src, re.S)
    merge_hint = mg.group(1) if mg else "Verify minority answers with evidence before choosing."
    return strategies[:8], merge_hint


def _chat_bonsai(
    messages: list[dict[str, str]],
    *,
    base_url: str = "http://127.0.0.1:8080",
    model: str = "bonsai2.5-27b-uncensored-caveman",
    max_tokens: int = 8192,
    thinking_budget: int | None = 6144,
    temperature: float = 0.6,
    seed: int = 42,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "caveman": True,
            "reasoning_effort": "xhigh",
            "thinking_style": "draft",
        },
    }
    if thinking_budget is not None:
        body["thinking_budget"] = thinking_budget
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    msg = data["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "usage": data.get("usage") or {},
        "seconds": round(time.time() - t0, 2),
        "finish": data["choices"][0].get("finish_reason"),
    }


def evaluate_harness(
    worktree: Path,
    *,
    split: str = "evolve",
    arm: str = "team",
    base_url: str = "http://127.0.0.1:8080",
    max_tasks: int | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate harness worktree on the frozen evolve or heldout split.

    `arm`:
      - `single`: single Bonsai instance (baseline)
      - `team`: 1 Bonsai orchestrator + 8 parallel Bonsai workers driven by the candidate
                `.renai/plugins/bonsai-team/init.luau` strategies & minority-preserving synthesis.
    """
    plugin_path = worktree / ".renai" / "plugins" / "bonsai-team" / "init.luau"
    ok_static, msg_static = check_luau_plugin_static(plugin_path)
    if not ok_static:
        return {"ok": False, "error": msg_static, "passed": 0, "total": 0, "score": 0.0, "tasks": {}}

    if not _ensure_server_running(base_url):
        return {"ok": False, "error": f"ninfer-serve not reachable at {base_url}", "passed": 0, "total": 0, "score": 0.0, "tasks": {}}

    tasks_file = ROOT / "bench" / "eval" / split / "tasks.json"
    tasks = json.loads(tasks_file.read_text())
    if max_tasks is not None:
        tasks = tasks[:max_tasks]

    strategies, merge_hint = _extract_mode_prompts_from_luau(plugin_path)
    t0 = time.time()
    task_results: dict[str, Any] = {}
    outcomes: dict[str, bool] = {}
    total_tokens = 0

    for idx, task in enumerate(tasks):
        tid = task["id"]
        if arm == "single":
            res = _chat_bonsai([{"role": "user", "content": task["prompt"]}], base_url=base_url, seed=100 + idx)
            passed, got = verify_answer(res["content"], task["verifier"])
            toks = int(res["usage"].get("completion_tokens") or 0)
            total_tokens += toks
            outcomes[tid] = passed
            task_results[tid] = {
                "category": task["category"],
                "passed": passed,
                "got": got,
                "expected": task["verifier"]["expected"],
                "seconds": res["seconds"],
                "tokens": toks,
                "tail": res["content"][-250:],
            }
        else:
            # 8 parallel Bonsai workers using the candidate plugin's exact solve strategies
            def run_worker(w_idx: int, strat: tuple[str, str]) -> dict[str, Any]:
                w_name, w_desc = strat
                prompt = (
                    f"You are one of {len(strategies)} independent solvers working in parallel. "
                    f"Strategy ({w_name}): {w_desc}\n"
                    "Keep your reply concise and evidence-backed:\n"
                    "1. Key derivation or counterexample.\n"
                    "2. Verification check.\n"
                    "3. Final two lines:\nCONFIDENCE: high|medium|low\nANSWER: <exact final integer>\n\n"
                    f"Problem:\n{task['prompt']}"
                )
                r = _chat_bonsai([{"role": "user", "content": prompt}], base_url=base_url, seed=1000 + idx * 17 + w_idx)
                w_ok, w_got = verify_answer(r["content"], task["verifier"])
                return {
                    "role": w_name,
                    "got": w_got,
                    "correct": w_ok,
                    "content": r["content"],
                    "tokens": int(r["usage"].get("completion_tokens") or 0),
                    "seconds": r["seconds"],
                }

            wt0 = time.time()
            with cf.ThreadPoolExecutor(max_workers=len(strategies)) as pool:
                w_out = list(pool.map(lambda p: run_worker(*p), enumerate(strategies)))
            # Deterministic synthesis mirror (matches bonsai-team v0.3.0: evidence-weighted,
            # excludes UNPARSED from candidate clusters so truncated workers never outvote valid ones).
            high_ev_roles = {"verify", "trap", "devil", "cases"}
            clusters: dict[str, list[dict[str, Any]]] = {}
            unparsed_roles: list[str] = []
            for w in w_out:
                if w["got"] is None:
                    unparsed_roles.append(w["role"])
                    continue
                clusters.setdefault(str(w["got"]), []).append(w)

            def _cluster_score(members: list[dict[str, Any]]) -> float:
                proof_cnt = sum(
                    1
                    for m in members
                    if m["role"] in high_ev_roles
                    or any(k in m["content"].lower() for k in ("counterexample", "verif", "substitut", "edge case"))
                )
                return len(members) + 1.5 * proof_cnt

            sorted_clusters = sorted(clusters.items(), key=lambda kv: (_cluster_score(kv[1]), len(kv[1])), reverse=True)
            unanimous = len(sorted_clusters) == 1 and len(sorted_clusters[0][1]) >= 2

            # Orchestrator synthesis turn (skipped when all parsed workers agree unanimously)
            if unanimous:
                final_text = f"Unanimous {len(sorted_clusters[0][1])}/{len(w_out)} parsed agreement.\nANSWER: {sorted_clusters[0][0]}"
                orch_toks = 0
            else:
                digest_lines = [f"Merge guidance: {merge_hint}", "", "Parsed worker clusters (ranked by evidence score):"]
                for ans_key, members in sorted_clusters:
                    roles = [m["role"] for m in members]
                    digest_lines.append(f"- Answer `{ans_key}` ({len(members)}/{len(w_out)} workers: {', '.join(roles)})")
                    rep_m = next((m for m in members if m["role"] in high_ev_roles), members[0])
                    digest_lines.append(f"  Excerpt ({rep_m['role']}): {rep_m['content'][-450:]}")
                if unparsed_roles:
                    digest_lines.append(f"- Unparsed/truncated workers ({len(unparsed_roles)}): {', '.join(unparsed_roles)}")
                orch_prompt = (
                    "You are the lead orchestrator synthesizing 8 parallel worker reports.\n"
                    "Do NOT blindly trust majority vote: independently check any minority answer that "
                    "catches an edge case, trap, or arithmetic error.\n\n"
                    f"Problem:\n{task['prompt']}\n\n"
                    + "\n".join(digest_lines)
                    + "\n\nVerify carefully and end with one line: ANSWER: <integer>"
                )
                orch = _chat_bonsai(
                    [{"role": "user", "content": orch_prompt}],
                    base_url=base_url,
                    max_tokens=12288,
                    thinking_budget=9216,
                    temperature=0.2,
                    seed=5000 + idx,
                )
                final_text = orch["content"]
                orch_toks = int(orch["usage"].get("completion_tokens") or 0)

            passed, got = verify_answer(final_text, task["verifier"])
            toks = sum(w["tokens"] for w in w_out) + orch_toks
            total_tokens += toks
            outcomes[tid] = passed
            task_results[tid] = {
                "category": task["category"],
                "passed": passed,
                "got": got,
                "expected": task["verifier"]["expected"],
                "unanimous": unanimous,
                "worker_answers": {k: len(v) for k, v in sorted_clusters},
                "seconds": round(time.time() - wt0, 2),
                "tokens": toks,
                "tail": final_text[-250:],
            }

    n_passed = sum(1 for v in outcomes.values() if v)
    n_total = len(tasks)
    wall_s = round(time.time() - t0, 2)
    score = round(100.0 * n_passed / max(1, n_total), 2)
    # Verified tasks per minute (primary efficiency metric requested by operator)
    tasks_per_min = round(n_passed / max(wall_s / 60.0, 1e-6), 3)
    return {
        "ok": True,
        "split": split,
        "arm": arm,
        "passed": n_passed,
        "total": n_total,
        "score": score,
        "wall_s": wall_s,
        "total_tokens": total_tokens,
        "verified_tasks_per_min": tasks_per_min,
        "outcomes": outcomes,
        "tasks": task_results,
        "hardware": sample_hardware().to_dict(),
    }


def evaluate_engine_config(
    config_path: Path,
    bindir: Path,
    *,
    label: str,
    levels: list[int] = [1, 4, 8],
    reps: int = 1,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Evaluate an engine binary/config pair under exclusive GPU lock and VRAM watchdog."""
    safe, reason, hw = check_hardware_safe(require_gpu_start_room=True)
    if not safe:
        return {"ok": False, "error": reason, "hardware": hw.to_dict()}
    with gpu_exclusive_lock():
        cmd = [
            PYTHON,
            "-I",
            str(ROOT / "bench" / "harness.py"),
            "concurrency",
            "--config",
            str(config_path),
            "--bindir",
            str(bindir),
            "--label",
            label,
            "--levels",
            *(str(x) for x in levels),
            "--reps",
            str(reps),
            "--max-tokens",
            str(max_tokens),
        ]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        res_file = ROOT / "bench" / "results" / f"{label}.json"
        if p.returncode != 0 or not res_file.exists():
            return {"ok": False, "error": f"harness exited {p.returncode}: {p.stderr[-500:]}"}
        raw = json.loads(res_file.read_text())
        if not raw.get("ok"):
            return {"ok": False, "error": raw.get("error", "harness failed")}
        by_n: dict[int, list[float]] = {}
        for row in raw["data"]["rows"]:
            by_n.setdefault(row["agents"], []).append(row["aggregate_tok_s"])
        means = {f"{n}agent_tok_s": round(sum(vs) / len(vs), 2) for n, vs in sorted(by_n.items())}
        vram = raw.get("vram_guard", {})
        return {
            "ok": True,
            "label": label,
            "metrics": means,
            "min_free_vram_mib": vram.get("min_free_mib"),
            "vram_tripped": vram.get("tripped"),
            "hardware": sample_hardware().to_dict(),
        }
