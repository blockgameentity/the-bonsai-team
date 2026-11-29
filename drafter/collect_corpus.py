#!/usr/bin/env python3
"""Collect a diverse on-policy Bonsai 2.5 27B trajectory corpus for DSpine LoRA training.

Runs 8 concurrent workers against the local ninfer-serve instance (with xhigh reasoning)
across coding, CUDA/systems, Luau plugin & tool-calling, auditing/debugging, reverse
engineering, math/algorithms, and Bonsai team orchestration workloads.

Writes:
  - drafter/data/train_trajectories.jsonl
  - drafter/data/val_trajectories.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROMPTS: list[tuple[str, str]] = [
    # --- Systems / Rust / C++ / CUDA ---
    ("cuda", "Write a CUDA kernel for fused RMSNorm + residual add on BF16 vectors (hidden_size=5120) targeting SM89 RTX 4090 with warp-shuffle reduction and vectorized 16-byte loads. Explain register pressure and occupancy."),
    ("cuda", "Analyze bank conflicts in a 32x32 shared-memory tile transpose on Ada Lovelace SM89 and write the padded conflict-free CUDA implementation."),
    ("cuda", "Implement a warp-level top-k (k=16) selection kernel in CUDA for FP32 logits of length 248320 using bitonic sort and shared memory."),
    ("cuda", "Explain why CUDA graph capture fails when host-to-device copies depend on dynamic CPU branches, and show how to refactor speculative decode step dispatch to stay graph-capturable."),
    ("rust", "Write a lock-free SPSC ring buffer in Rust with Acquire/Release memory ordering, cache-line padding to prevent false sharing, and unit tests."),
    ("rust", "Implement an async work-stealing scheduler in Rust using tokio channels with bounded backpressure, cancellation tokens, and graceful shutdown."),
    ("rust", "Debug a Rust borrow-checker lifetime error where a mutable reference to a HashMap entry is held across an await point. Show two clean idiomatic fixes."),
    ("cpp", "Write a C++20 Arena allocator with scoped RAII checkpoints (like WorkspaceArena::scope()) that guarantees 256-byte GPU-friendly alignment and zero heap allocations on reset."),
    ("cpp", "Explain how GCC 16.2 auto-vectorizes an AVX-VNNI int8 dot-product loop with -O3 -march=raptorlake and write the fallback intrinsic version."),
    ("systems", "Design a VRAM watchdog daemon in Python/Linux that reads nvidia-smi free MiB every 250ms, sends SIGTERM then SIGKILL to a target process group if free VRAM drops below 1024 MiB, and never touches the Wayfire compositor."),

    # --- Luau / Renai plugin & tool-calling ---
    ("luau", "Write a Renai Luau plugin function `synthesize_minority_alerts(results)` that takes 8 worker JSON findings, groups claims by normalized file+line+category, flags single-worker findings that include concrete code/reproducer evidence, and returns a structured Lua table."),
    ("luau", "Implement a deterministic JSON extractor in Luau that strips markdown code fences, balances nested curly braces while ignoring strings/escapes, and parses the outermost object safely."),
    ("luau", "Design a two-round adversarial verification protocol in Renai Luau where Round 1 fans out 8 specialized subagents and Round 2 assigns 2 skeptic workers to verify minority findings with concrete file-line checks."),
    ("luau", "Write a Luau helper that computes adaptive reasoning token budgets per worker based on prompt complexity and remaining wall-clock budget."),
    ("toolcall", "You have tools read_file(path, start, end), grep(pattern, path), and edit_file(path, old, new). Show the exact sequence of structured JSON tool calls to diagnose and fix an off-by-one bug in a ring buffer wrap-around."),
    ("toolcall", "Draft a structured orchestrator plan delegating a security audit of a 12-file Python web service across 8 specialized Bonsai workers (auth, SQLi, SSRF, race conditions, crypto, deserialization, config, skeptic)."),

    # --- Security auditing & debugging ---
    ("audit", "Audit this pattern: an HTTP endpoint validates a JWT signature with `jwt.decode(token, key, algorithms=['HS256', 'none'])` and caches user roles in a global dict keyed only by `sub`. Identify every vulnerability, severity, exploit path, and exact fix."),
    ("audit", "Find the subtle TOCTOU race condition in an inventory checkout service that checks `stock >= qty` in one SQL query and updates `stock = stock - qty` in a second query outside a serializable transaction, and write the atomic fix."),
    ("audit", "Audit a C parser that computes `size_t alloc = count * sizeof(Node) + header_len;` on 64-bit Linux where `count` is uint32_t and `header_len` is untrusted size_t. Show integer overflow trigger and safe checked arithmetic."),
    ("audit", "Explain why a Python subprocess call using `shell=True` with `shlex.quote` can still fail under certain Windows/POSIX edge cases, and show the safe argv list pattern with timeout and output caps."),
    ("debug", "A PyTorch BF16 LoRA training loop produces NaN loss on step 12 only when gradient checkpointing is enabled. List the top 4 root causes and a systematic minimal bisect script to isolate it."),
    ("debug", "A PipeWire/WirePlumber filter-chain sink loses audio whenever a USB DAC disconnects and reconnects as `.2`. Explain how `node.linger`, `node.dont-fallback`, and a dynamic WirePlumber linking hook solve this permanently."),
    ("debug", "Why does a multi-agent LLM server show 13% lower single-stream decode tok/s after an upstream merge even though perplexity is identical? Walk through profiling embedding residency, CUDA graph allowance, and MLP A8 decode."),
    ("debug", "Diagnose why a Git worktree-based self-improvement loop fails to apply unified diffs when the LLM outputs 4 spaces instead of tabs in a Luau file, and design a robust whitespace-tolerant unique-match patcher."),

    # --- Reverse engineering & binary analysis ---
    ("reverse", "Given an x86-64 disassembly snippet performing `imul eax, eax, 0x1000193; xor eax, edx; shr rcx, 8`, identify the hash algorithm (FNV-1a), explain the loop structure, and write the equivalent C function."),
    ("reverse", "Explain how to parse a GGUF v3 binary header in pure Python without external libraries, including string/array KV types and tensor alignment to `general.alignment`."),
    ("reverse", "Analyze a custom 2-bit ternary quantization block format (PQ2_0: 128 ternary values packed in 32 bytes + 1 FP16 scale) and write a fast vectorized NumPy/PyTorch dequantizer."),
    ("reverse", "Given an ELF binary with stripped symbols, explain how to locate the main dispatcher, reconstruct vtables in C++, and verify control-flow integrity using objdump/radare2."),

    # --- Algorithms, math & reasoning ---
    ("math", "Prove that for any prime p > 3, p^2 - 1 is divisible by 24. Then generalize to the highest power of 2 dividing p^2 - 1 for odd primes."),
    ("math", "Derive the exact acceptance probability in lossless speculative decoding (Leviathan et al. 2023) and prove that the resulting marginal distribution equals the target model distribution p(x) exactly."),
    ("math", "Solve the recurrence T(n) = 2*T(n/2) + n*log(n) using the recursion-tree method and verify with the extended Master Theorem."),
    ("math", "Compute the expected number of accepted tokens per speculative round when per-token acceptance probability is alpha in (0, 1) and draft length is K, including the bonus token."),
    ("algo", "Implement Dinic's maximum flow algorithm in Python with level graph BFS and current-arc optimization DFS. Analyze its time complexity on unit-capacity bipartite graphs."),
    ("algo", "Write a persistent segment tree in Python supporting point updates and range-kth-smallest queries in O(log N) per query."),
    ("algo", "Design an O(N log N) algorithm to find the length of the longest increasing subsequence AND reconstruct one optimal subsequence."),
    ("algo", "Implement Tarjan's strongly connected components algorithm iteratively (without recursion) to avoid Python's recursion limit on graphs with 100k nodes."),

    # --- Performance engineering & ML systems ---
    ("perf", "Calculate the arithmetic intensity (FLOPs/byte) of a batch-1 vs batch-8 BF16 GEMV on RTX 4090 (1008 GB/s HBM/GDDR6X, 330 TFLOPS BF16 tensor) for a 5120x17408 MLP layer, and determine the crossover batch size from memory-bound to compute-bound."),
    ("perf", "Explain why speculative decoding acceptance rate drops when a drafter trained on Qwen3.5 is paired with a ternary-quantized uncensored fine-tune, and how LoRA on context fusion (`fc`) + attention + code-bridge recovers acceptance."),
    ("perf", "Design a KV-cache memory budget calculator for hybrid GDN (linear attention) + full attention + sliding-window drafter across 1, 4, and 8 concurrent lanes on a 24 GB GPU with 2.5 GiB desktop headroom."),
    ("perf", "Compare MTP (multi-token prediction) vs DSpine block-causal drafting at concurrency 1, 4, and 8 in terms of verification batch overhead, VRAM footprint, and break-even accepted length."),

    # --- Validation set (8 diverse held-out prompts) ---
    ("val_cuda", "Write a CUDA kernel for RoPE (Rotary Position Embedding) in-place on BF16 Q/K tensors [head_dim=128, n_heads, seq_len] with theta=10000000 and explain half-rotation vs interleaved layout."),
    ("val_rust", "Write a Rust LRU cache with O(1) get/put using a Vec-backed arena (no raw pointers or unsafe) and a HashMap index."),
    ("val_luau", "Write a Luau function that merges candidate patches from 8 parallel coding agents, rejects any patch failing syntax/test checks, and ranks surviving patches by diff minimality and evidence score."),
    ("val_audit", "Audit an async Python FastAPI endpoint that streams files from `/var/data/{filename}` using `os.path.join` and caches responses in Redis without tenant scoping. Detail vulnerabilities and fixes."),
    ("val_reverse", "Write a Python parser for safetensors file headers that validates byte offsets, detects overlapping tensor spans, and streams BF16 tensors without loading the full file into RAM."),
    ("val_math", "Prove that the KL divergence D_KL(P || Q) >= 0 with equality iff P = Q almost everywhere using Jensen's inequality, and explain why forward KL vs reverse KL behaves differently in drafter distillation."),
    ("val_algo", "Implement A* search on a 2D weighted grid with diagonal movement, tie-breaking on g-score, and octile distance heuristic. Prove admissibility."),
    ("val_perf", "Explain how Self-Improvement Memory (SIM) prevents an autonomous coding optimizer from repeating failed hypotheses across rounds, and design a compact JSON schema for episodic + semantic memory."),
]


def get_model_id(url: str) -> str:
    with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["data"][0]["id"]


def query_one(url: str, model_id: str, idx: int, domain: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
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
    # Build exact Qwen3.5 chatML trajectory text for prefill tap extraction
    if reasoning:
        assistant_text = f"<think>\n{reasoning}\n</think>\n{content}"
    else:
        assistant_text = content
    full_text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_text}<|im_end|>"
    )
    return {
        "id": idx,
        "domain": domain,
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
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out-dir", default=str(ROOT / "drafter" / "data"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_id = get_model_id(args.url)
    print(f"Collecting {len(PROMPTS)} trajectories from {model_id} (workers={args.workers})", flush=True)
    t0 = time.monotonic()
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(query_one, args.url, model_id, i, dom, p, args.max_tokens): (i, dom)
            for i, (dom, p) in enumerate(PROMPTS)
        }
        for fut in concurrent.futures.as_completed(futs):
            i, dom = futs[fut]
            try:
                rec = fut.result()
                results.append(rec)
                print(
                    f"[{len(results):02d}/{len(PROMPTS)}] id={i:02d} {dom:10s} "
                    f"comp={rec['completion_tokens']:4d} tok ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )
            except Exception as e:
                print(f"[ERR] id={i:02d} {dom}: {e}", file=sys.stderr, flush=True)

    results.sort(key=lambda r: r["id"])
    train = [r for r in results if not r["domain"].startswith("val_")]
    val = [r for r in results if r["domain"].startswith("val_")]

    train_path = out_dir / "train_trajectories.jsonl"
    val_path = out_dir / "val_trajectories.jsonl"
    with train_path.open("w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with val_path.open("w") as f:
        for r in val:
            f.write(json.dumps(r) + "\n")

    tot_tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in results)
    print(
        f"\nDone in {time.monotonic()-t0:.1f}s: train={len(train)}, val={len(val)}, "
        f"total_tokens={tot_tok} -> {train_path}, {val_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
