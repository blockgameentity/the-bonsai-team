#!/usr/bin/env python3
"""Collect representative Ternary Bonsai 2.5 27B Uncensored trajectories for DSpine drafter adaptation.

Generates on-policy completions from the exact served checkpoint (xhigh chain-of-draft <think>,
caveman answers, coding, Luau tool calls, agent orchestration, debugging, math/reasoning) so a
custom DSpine drafter matches Bonsai's actual token distribution rather than base Qwen3.8-27B.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8080"
MODEL = "bonsai2.5-27b-uncensored-caveman"

SEED_PROMPTS = [
    ("coding", "Write a thread-safe bounded ring buffer in Rust with unit tests and zero unsafe code."),
    ("coding", "Implement an iterative topological sort with cycle reporting in Python using stdlib only."),
    ("luau_tool", "Write a Renai Luau plugin tool that inspects git diff hunks and flags functions exceeding 60 lines."),
    ("luau_tool", "Write a Luau helper that clusters 8 worker reports, detects high-evidence minority counterexamples, and returns a structured table."),
    ("debug", "A CUDA kernel on SM89 gives intermittently wrong sums across warps when blockDim.x=256. Diagnose the likely shared-memory / __syncthreads / warp-shuffle bug and give a minimal fix."),
    ("audit", "Audit a Python HTTP file-upload handler that joins `os.path.join(UPLOAD_DIR, filename)` and writes to disk without size limits or atomic rename."),
    ("reasoning", "Prove or disprove: for every prime p > 3, p^2 - 1 is divisible by 24. End with ANSWER: TRUE or FALSE."),
    ("orchestration", "You are orchestrating 8 parallel reviewers. 6 say a lock is safe, 1 says it deadlocks under lock-order inversion A->B vs B->A with concrete line numbers. How do you verify and resolve this?"),
]


def query_one(item: tuple[int, str, str], max_tokens: int) -> dict:
    idx, category, prompt = item
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": 4200 + idx,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "caveman": True,
            "reasoning_effort": "xhigh",
            "thinking_style": "draft",
        },
    }
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())
    msg = resp["choices"][0]["message"]
    return {
        "id": f"traj-{idx:03d}",
        "category": category,
        "prompt": prompt,
        "reasoning_content": msg.get("reasoning_content") or "",
        "content": msg.get("content") or "",
        "usage": resp.get("usage") or {},
        "seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("drafter/data/bonsai_trajectories.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(i, cat, p) for i, (cat, p) in enumerate(SEED_PROMPTS, 1)]
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda j: query_one(j, args.max_tokens), jobs))
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tot_tok = sum((r["usage"].get("completion_tokens") or 0) for r in rows)
    print(f"Collected {len(rows)} trajectories ({tot_tok} completion tokens) -> {args.out}")


if __name__ == "__main__":
    main()
