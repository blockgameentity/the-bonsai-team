#!/usr/bin/env python3
"""Collect a massive 360-trajectory (~500K tokens) on-policy Bonsai 2.5 27B corpus
for DSpine-15 LoRA v3 ("aim for the stars") training.

Combines:
  - 120 curated multi-domain prompts from collect_corpus_v2.py (104 train + 16 val)
  - 240 real-repo prompts mined from /home/desu/proj/{the-bonsai-team,renai,ninfer-all}
    (Rust, C++, CUDA, Luau, Python, Nix source excerpts with real coding/auditing/perf tasks)
  - 75% greedy (temp=0.0) + 25% low-temp (temp=0.35) for sharp target-mode supervision
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drafter"))
from collect_corpus_v2 import BASE_PROMPTS, get_model_id  # noqa: E402

REPO_TASKS = [
    ("repo_audit", "Audit this real code excerpt for subtle bugs, edge cases, race conditions, or security issues. List concrete file/line findings and exact fixes:\n\n"),
    ("repo_perf", "Analyze the performance bottlenecks in this real code excerpt (memory layout, allocations, cache behavior, GPU/CPU overhead) and write an optimized drop-in version:\n\n"),
    ("repo_refactor", "Refactor this code excerpt for clarity, error handling, and testability without changing external behavior. Show the complete improved code:\n\n"),
    ("repo_test", "Write comprehensive unit tests (including edge cases and failure paths) for this real code excerpt:\n\n"),
    ("repo_explain", "Trace the exact control flow, data invariants, and failure modes of this code excerpt step by step:\n\n"),
]


def mine_repo_prompts(target_count: int = 240, seed: int = 42) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    roots = [
        Path("/home/desu/proj/the-bonsai-team"),
        Path("/home/desu/proj/renai/crates"),
        Path("/home/desu/proj/ninfer-all/src"),
    ]
    exts = {".rs", ".cu", ".cuh", ".cpp", ".h", ".py", ".luau", ".nix"}
    candidates: list[Path] = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if p.suffix not in exts:
                continue
            s = str(p)
            if any(skip in s for skip in ("/target/", "/build-", "/.venv", "/third_party/", "/__pycache__/")):
                continue
            try:
                sz = p.stat().st_size
                if 800 <= sz <= 60000:
                    candidates.append(p)
            except OSError:
                pass
    rng.shuffle(candidates)

    mined: list[tuple[str, str]] = []
    for i, p in enumerate(candidates):
        if len(mined) >= target_count:
            break
        try:
            lines = p.read_text(errors="ignore").splitlines()
        except OSError:
            continue
        if len(lines) < 25:
            continue
        start = rng.randint(0, max(0, len(lines) - 55))
        snippet = "\n".join(lines[start : start + 55])
        if len(snippet) < 400:
            continue
        dom, prefix = REPO_TASKS[i % len(REPO_TASKS)]
        rel = p.name
        prompt = f"{prefix}File: `{rel}` (lines {start+1}-{start+55})\n```{p.suffix.lstrip('.')}\n{snippet}\n```"
        # Put 8 of the mined prompts into val_ so val covers real repo tasks too
        if len(mined) >= target_count - 8:
            dom = "val_" + dom
        mined.append((dom, prompt))
    return mined


def query_one(url: str, model_id: str, idx: int, domain: str, prompt: str, max_tokens: int) -> dict:
    # 75% greedy (temp=0.0) + 25% low-temp (0.35)
    temp = 0.0 if (idx % 4 != 3) else 0.35
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": 0.95,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = data.get("usage", {})
    assistant_text = f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content
    full_text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_text}<|im_end|>"
    )
    return {
        "id": idx,
        "domain": domain,
        "temp": temp,
        "prompt": prompt,
        "reasoning": reasoning,
        "content": content,
        "full_text": full_text,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(dt, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8088")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--repo-prompts", type=int, default=240)
    ap.add_argument("--out-dir", default=str(ROOT / "drafter" / "data"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reuse existing v2 trajectories (already collected!) and only query the new repo-mined ones!
    existing_train = out_dir / "train_v2_trajectories.jsonl"
    existing_val = out_dir / "val_v2_trajectories.jsonl"
    results: list[dict] = []
    if existing_train.exists() and existing_val.exists():
        for p in (existing_train, existing_val):
            for line in p.read_text().splitlines():
                if line.strip():
                    results.append(json.loads(line))
        print(f"Reusing {len(results)} existing v2 trajectories!", flush=True)
        mined = mine_repo_prompts(args.repo_prompts)
        todo = [(len(results) + i, dom, pr) for i, (dom, pr) in enumerate(mined)]
    else:
        all_p = list(BASE_PROMPTS) + mine_repo_prompts(args.repo_prompts)
        todo = [(i, dom, pr) for i, (dom, pr) in enumerate(all_p)]

    model_id = get_model_id(args.url)
    print(f"Collecting {len(todo)} new repo-mined trajectories from {model_id} (workers={args.workers})", flush=True)
    t0 = time.monotonic()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(query_one, args.url, model_id, idx, dom, pr, args.max_tokens): (idx, dom)
            for idx, dom, pr in todo
        }
        for fut in concurrent.futures.as_completed(futs):
            idx, dom = futs[fut]
            try:
                rec = fut.result()
                results.append(rec)
                done += 1
                if done % 20 == 0 or done == len(todo):
                    tot = sum(r["completion_tokens"] for r in results)
                    print(
                        f"  [{done:03d}/{len(todo)}] total_comp_tokens={tot:,} elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
            except Exception as e:
                print(f"[ERR] id={idx:03d} {dom}: {e}", file=sys.stderr, flush=True)

    results.sort(key=lambda r: r["id"])
    train = [r for r in results if not r["domain"].startswith("val_")]
    val = [r for r in results if r["domain"].startswith("val_")]

    train_path = out_dir / "train_v3_trajectories.jsonl"
    val_path = out_dir / "val_v3_trajectories.jsonl"
    with train_path.open("w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with val_path.open("w") as f:
        for r in val:
            f.write(json.dumps(r) + "\n")

    tot_tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in results)
    print(
        f"\nDone in {time.monotonic()-t0:.1f}s: train={len(train)}, val={len(val)}, "
        f"total_tokens={tot_tok:,} -> {train_path}, {val_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
