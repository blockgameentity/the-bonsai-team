#!/usr/bin/env python3
"""Collect a 120-trajectory (~190K tokens) on-policy Bonsai 2.5 27B corpus
for DSpine-15 LoRA v2 training (104 train / 16 val).

Runs 8 concurrent workers against local ninfer-serve (SM89 SFU) at max_tokens=1024
to capture long coherent code, Luau tool-calls, auditing, CUDA, Rust, reverse
engineering, math, and chain-of-draft <think> continuations across all 15 draft positions.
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

BASE_PROMPTS: list[tuple[str, str]] = [
    # --- CUDA / GPU / Performance Engineering (18) ---
    ("cuda", "Write a CUDA kernel for fused RMSNorm + residual add on BF16 vectors (hidden_size=5120) targeting SM89 RTX 4090 with warp-shuffle reduction and vectorized 16-byte loads. Explain register pressure and occupancy."),
    ("cuda", "Analyze bank conflicts in a 32x32 shared-memory tile transpose on Ada Lovelace SM89 and write the padded conflict-free CUDA implementation."),
    ("cuda", "Implement a warp-level top-k (k=16) selection kernel in CUDA for FP32 logits of length 248320 using bitonic sort and shared memory."),
    ("cuda", "Explain why CUDA graph capture fails when host-to-device copies depend on dynamic CPU branches, and show how to refactor speculative decode step dispatch to stay graph-capturable."),
    ("cuda", "Write a CUDA kernel for 1024-element normalized Sylvester Walsh-Hadamard transform with explicit +-1 sign vector in one warp using __shfl_xor_sync."),
    ("cuda", "Write a CUDA kernel for SiLU(gate) * up using SM89 SFU fast reciprocals (__frcp_rn / ex2.approx.f32) on BF16x2 pairs and analyze ULP error vs expf."),
    ("cuda", "Implement a paged KV-cache append kernel in CUDA for GQA (8 KV heads, head_dim=128, page_size=64) with int8/rk4v4 per-group quantization."),
    ("cuda", "Write a CUDA warp-specialized GEMV kernel for 2-bit ternary weights (PQ2_0, 128-element groups with FP16 scale) and BF16 activations on SM89."),
    ("cuda", "Explain how L2 cache persistence (cudaAccessPolicyWindow) helps small-batch speculative verification on RTX 4090 (72 MB L2) and write the C++ setup code."),
    ("cuda", "Write a FlashAttention-2 style online softmax inner loop in CUDA C++ for head_dim=128 with causal sliding window=8192."),
    ("perf", "Calculate the arithmetic intensity (FLOPs/byte) of batch-1 vs batch-8 BF16 GEMV on RTX 4090 (1008 GB/s, 330 TFLOPS) for a 5120x17408 MLP layer and find the crossover batch size."),
    ("perf", "Explain why speculative decoding acceptance drops when a drafter trained on dense Qwen3.8 is paired with a ternary-quantized uncensored fine-tune, and how LoRA on fc + attention + code-bridge recovers it."),
    ("perf", "Design a KV-cache memory budget calculator for hybrid GDN + full attention + sliding-window drafter across 1, 4, and 8 concurrent lanes on a 24 GB GPU with 2.5 GiB desktop headroom."),
    ("perf", "Compare MTP-3 vs DSpine-15 block-causal drafting at concurrency 1, 4, and 8 in terms of verification batch overhead, VRAM footprint, and break-even accepted length."),
    ("perf", "Write a Python benchmark harness that runs paired A/B latency and throughput tests with warmup, repeated trials, bootstrap 95% CI, and VRAM watchdog."),
    ("perf", "Explain why __launch_bounds__(256, 2) and -maxrregcount affect SM89 register spilling and show how to read ptxas --verbose output to optimize occupancy."),
    ("perf", "Analyze the trade-off between cudaStreamSynchronize spin vs yield vs blocking sync on an Intel i7-14700K feeding 64-layer speculative decode rounds."),
    ("perf", "Explain how roofline modeling separates memory-bandwidth-bound decode from compute-bound verification as draft window K scales from 3 to 15."),

    # --- Rust / Systems / Renai (16) ---
    ("rust", "Write a lock-free SPSC ring buffer in Rust with Acquire/Release memory ordering, cache-line padding to prevent false sharing, and unit tests."),
    ("rust", "Implement an async work-stealing scheduler in Rust using tokio channels with bounded backpressure, cancellation tokens, and graceful shutdown."),
    ("rust", "Debug a Rust borrow-checker lifetime error where a mutable reference to a HashMap entry is held across an await point. Show two clean idiomatic fixes."),
    ("rust", "Write a Rust HTTP SSE streaming client using reqwest/hyper that parses OpenAI chat completion delta chunks, separates reasoning_content from content, and handles reconnects."),
    ("rust", "Implement a thread-safe arena-backed directed acyclic graph (DAG) in Rust with topological sort, cycle detection, and parallel stage execution."),
    ("rust", "Write a Rust mlua sandbox host that loads a Luau plugin, enforces instruction/memory limits, exposes read-only file search tools, and marshals structured tables safely."),
    ("rust", "Implement a zero-copy binary parser in Rust using nom or manual slice cursors for a custom framed protocol with CRC32 checksums and version negotiation."),
    ("rust", "Write a Rust CLI subcommand using clap that manages isolated git worktrees for parallel agent experiments, with atomic cleanup on SIGINT."),
    ("cpp", "Write a C++20 Arena allocator with scoped RAII checkpoints (like WorkspaceArena::scope()) that guarantees 256-byte GPU-friendly alignment and zero heap allocations on reset."),
    ("cpp", "Explain how GCC 16.2 auto-vectorizes an AVX-VNNI int8 dot-product loop with -O3 -march=raptorlake and write the fallback intrinsic version."),
    ("cpp", "Write a C++20 thread pool with work stealing, std::stop_token cancellation, and pinned P-core affinity for Intel Core i7-14700K."),
    ("cpp", "Implement a C++20 intrusive linked-list LRU cache for GPU KV-cache pages with O(1) touch, evict, and pin-count reference tracking."),
    ("systems", "Design a VRAM watchdog daemon in Python/Linux that reads nvidia-smi free MiB every 250ms, sends SIGTERM then SIGKILL to a target process group if free VRAM drops below 1024 MiB, and never touches Wayfire."),
    ("systems", "Write a NixOS flake module that builds a CUDA 13.5 + GCC 16.2 CMake/Ninja C++ package with -march=raptorlake, autoAddDriverRunpath, and a devShell."),
    ("systems", "Explain how Linux cgroups v2 memory.high and memory.max protect a 32 GB DDR5 desktop from OOM kills during parallel C++ compilation and ML training."),
    ("systems", "Write a WirePlumber 0.5 Lua linking hook that dynamically binds a PipeWire filter-chain sink to a USB DAC by hardware vendor/product ID across reconnects."),

    # --- Luau / Renai Plugins / Tool-Calling / Orchestration (16) ---
    ("luau", "Write a Renai Luau plugin function `synthesize_minority_alerts(results)` that takes 8 worker JSON findings, groups claims by normalized file+line+category, flags single-worker findings with concrete code evidence, and returns a structured table."),
    ("luau", "Implement a deterministic JSON extractor in Luau that strips markdown code fences, balances nested curly braces while ignoring strings/escapes, and parses the outermost object safely."),
    ("luau", "Design a two-round adversarial verification protocol in Renai Luau where Round 1 fans out 8 specialized subagents and Round 2 assigns 2 skeptic workers to verify minority findings with concrete file-line checks."),
    ("luau", "Write a Luau helper that computes adaptive reasoning token budgets per worker based on prompt complexity and remaining wall-clock budget."),
    ("luau", "Write a complete Renai Luau plugin `bonsai-team` mode dispatcher supporting `review`, `solve`, `implement`, `debug`, `reverse`, and `perf` modes with tailored system prompts per worker."),
    ("luau", "Implement a Luau diff-minimality and evidence scorer that ranks competing code patches from 8 agents after running automated test commands."),
    ("luau", "Write a Luau context-compaction helper that summarizes completed worker transcripts into compact structured findings while preserving file paths, line numbers, and exact error messages."),
    ("luau", "Implement a Luau retry/backoff wrapper for parallel subagent calls that detects empty/truncated outputs, adjusts max_tokens, and avoids cascading timeouts."),
    ("toolcall", "You have tools read_file(path, start, end), grep(pattern, path), and edit_file(path, old, new). Show the exact sequence of structured JSON tool calls to diagnose and fix an off-by-one bug in a ring buffer wrap-around."),
    ("toolcall", "Draft a structured orchestrator plan delegating a security audit of a 12-file Python web service across 8 specialized Bonsai workers (auth, SQLi, SSRF, race conditions, crypto, deserialization, config, skeptic)."),
    ("toolcall", "Produce a structured JSON verification report for 3 disputed audit findings where a single minority worker found a real SQL injection that 7 other workers missed."),
    ("toolcall", "Show a complete multi-step tool-calling trajectory diagnosing a failing pytest suite, isolating a fixture leak, applying a minimal edit_file patch, and verifying the fix."),
    ("toolcall", "Write a structured Self-Improvement Memory (SIM) episode JSON entry recording a failed optimization hypothesis, root cause, measured regression, and lesson learned."),
    ("toolcall", "Draft an autonomous RSI diagnosis prompt that inspects SIM history, identifies the highest-impact recurring failure mode, and proposes a single falsifiable patch."),
    ("toolcall", "Write a structured JSON tool call sequence to profile a slow Rust binary with perf/flamegraph, locate the hot allocation loop, and patch it."),
    ("toolcall", "Design a deterministic disagreement-resolution protocol when 5 workers propose patch A and 3 workers propose patch B, using targeted unit test generation as the arbiter."),

    # --- Security Auditing & Debugging (16) ---
    ("audit", "Audit this pattern: an HTTP endpoint validates a JWT signature with `jwt.decode(token, key, algorithms=['HS256', 'none'])` and caches user roles in a global dict keyed only by `sub`. Identify every vulnerability, severity, exploit path, and exact fix."),
    ("audit", "Find the subtle TOCTOU race condition in an inventory checkout service that checks `stock >= qty` in one SQL query and updates `stock = stock - qty` in a second query outside a serializable transaction, and write the atomic fix."),
    ("audit", "Audit a C parser that computes `size_t alloc = count * sizeof(Node) + header_len;` on 64-bit Linux where `count` is uint32_t and `header_len` is untrusted size_t. Show integer overflow trigger and safe checked arithmetic."),
    ("audit", "Explain why a Python subprocess call using `shell=True` with `shlex.quote` can still fail under edge cases, and show the safe argv list pattern with timeout and output caps."),
    ("audit", "Audit a webhook verifier that compares HMAC-SHA256 digests with `==`, accepts unsigned timestamps without replay window checks, and parses XML with `xml.etree.ElementTree`. Give complete fixes."),
    ("audit", "Identify SSRF bypasses against a naive URL blocklist checking `not url.startswith('http://127.0.0.1')` (IPv6, decimal IP, DNS rebinding, HTTP redirects) and write a hardened Python/Rust validator."),
    ("audit", "Audit a multi-tenant GraphQL API with cursor pagination where base64 cursors encode raw SQL `WHERE id > {cursor}` and batch loaders share a single cache key without tenant_id."),
    ("audit", "Explain a subtle timing side-channel in password reset token verification and write a constant-time implementation with rate limiting and token expiry."),
    ("debug", "A PyTorch BF16 LoRA training loop produces NaN loss on step 12 only when gradient checkpointing is enabled. List the top 4 root causes and a minimal bisect script."),
    ("debug", "A PipeWire/WirePlumber filter-chain sink loses audio whenever a USB DAC disconnects and reconnects as `.2`. Explain how `node.linger`, `node.dont-fallback`, and a dynamic linking hook solve this."),
    ("debug", "Why does a multi-agent LLM server show 13% lower single-stream decode tok/s after an upstream merge even though perplexity is identical? Walk through profiling embedding residency, CUDA graphs, and MLP A8 decode."),
    ("debug", "Diagnose why a Git worktree-based self-improvement loop fails to apply unified diffs when the LLM outputs 4 spaces instead of tabs in a Luau file, and design a whitespace-tolerant unique-match patcher."),
    ("debug", "A PyTorch DSpine drafter gets 0.0% accuracy at Epoch 0 even though live C++ inference gets 56% at pos 1. Walk through systematically verifying Hadamard rotation block size (1024 vs 128), codebook scaling (sqrt(C)), and context frontier mask."),
    ("debug", "Debug a deadlocked Rust async server where a `std::sync::Mutex` is locked inside a tokio worker task that then awaits a channel send on a bounded channel."),
    ("debug", "Diagnose a CMake/Ninja incremental rebuild that unexpectedly recompiles 1,344 CUDA files after toggling a single global `add_compile_definitions` flag, and show how to scope it per-target."),
    ("debug", "Explain how to debug a subtle CUDA illegal memory access in a paged attention kernel using compute-sanitizer, cuda-gdb, and bounds-checked debug builds."),

    # --- Reverse Engineering & Binary Formats (12) ---
    ("reverse", "Given an x86-64 disassembly snippet performing `imul eax, eax, 0x1000193; xor eax, edx; shr rcx, 8`, identify the hash algorithm (FNV-1a), explain the loop structure, and write the equivalent C function."),
    ("reverse", "Explain how to parse a GGUF v3 binary header in pure Python without external libraries, including string/array KV types and tensor alignment to `general.alignment`."),
    ("reverse", "Analyze a custom 2-bit ternary quantization block format (PQ2_0: 128 ternary values packed in 32 bytes + 1 FP16 scale) and write a fast vectorized NumPy/PyTorch dequantizer."),
    ("reverse", "Given an ELF binary with stripped symbols, explain how to locate the main dispatcher, reconstruct vtables in C++, and verify control-flow integrity using objdump/radare2."),
    ("reverse", "Reverse-engineer a compact binary file format starting with magic `0x44535054`, 4 little-endian int32 header fields, int32 arrays, and packed BF16 matrices; write a validated Python reader."),
    ("reverse", "Explain how x86-64 System V ABI passes structs in registers vs stack, and reconstruct a C function signature from disassembly using rdi, rsi, rdx, xmm0, and [rsp+8]."),
    ("reverse", "Analyze a packed protobuf wire stream `08 96 01 12 07 74 65 73 74 69 6e 67` byte by byte, decode varints and length-delimited fields, and write a minimal Python decoder."),
    ("reverse", "Explain how to inspect an ELF shared library's DT_RUNPATH, DT_NEEDED, and symbol versions on NixOS using readelf/patchelf to diagnose missing libcuda.so.1."),
    ("reverse", "Write a Python script to parse a `.safetensors` header, validate non-overlapping byte ranges, and inspect BF16/FP16/I64 tensor shapes without loading weights into RAM."),
    ("reverse", "Analyze a custom LZ77/varint decompression loop in x86-64 assembly, identify potential out-of-bounds write bugs on crafted back-references, and write a safe Rust decoder."),
    ("reverse", "Explain how DWARF `.eh_frame` unwind tables work on x86-64 Linux and how to recover function boundaries in a stripped C++ binary."),
    ("reverse", "Compare IEEE-754 FP16, BF16, and FP8 E4M3 bit layouts, write C++ bit-manipulation conversion helpers, and explain subnormal handling."),

    # --- Algorithms, Math & ML Theory (26) ---
    ("math", "Prove that for any prime p > 3, p^2 - 1 is divisible by 24. Then generalize to the highest power of 2 dividing p^2 - 1 for odd primes."),
    ("math", "Derive the exact acceptance probability in lossless speculative decoding (Leviathan et al. 2023) and prove that the resulting marginal distribution equals the target model distribution p(x) exactly."),
    ("math", "Solve the recurrence T(n) = 2*T(n/2) + n*log(n) using the recursion-tree method and verify with the extended Master Theorem."),
    ("math", "Compute the expected number of accepted tokens per speculative round when per-token acceptance probability is alpha in (0, 1) and draft length is K=15, including the bonus token."),
    ("math", "Prove that the normalized Sylvester Walsh-Hadamard matrix H_n is symmetric and orthogonal (H_n^T H_n = I), and show why blockwise WHT reduces activation outliers before ternary quantization."),
    ("math", "Derive the backpropagation gradients through LoRA `y = W x + (alpha/r) B A x` and RMSNorm `y = x / sqrt(mean(x^2) + eps) * w`."),
    ("math", "Prove that for a block-causal masked drafter with exponential position weights w_j = gamma^(j-1), choosing gamma=0.93 vs 0.85 shifts the effective gradient mass toward positions 8..15."),
    ("math", "Derive the exact KV-cache memory formula for hybrid GDN + full attention with rk4v4 quantization as a function of context length L, batch size B, and layer count."),
    ("algo", "Implement Dinic's maximum flow algorithm in Python with level graph BFS and current-arc optimization DFS. Analyze its time complexity on unit-capacity bipartite graphs."),
    ("algo", "Write a persistent segment tree in Python supporting point updates and range-kth-smallest queries in O(log N) per query."),
    ("algo", "Design an O(N log N) algorithm to find the length of the longest increasing subsequence AND reconstruct one optimal subsequence."),
    ("algo", "Implement Tarjan's strongly connected components algorithm iteratively (without recursion) to avoid Python's recursion limit on graphs with 100k nodes."),
    ("algo", "Implement a suffix automaton in Python that counts distinct substrings and finds the longest common substring of two strings in O(N) time."),
    ("algo", "Write a Heavy-Light Decomposition (HLD) in C++20 supporting path sum queries and subtree updates in O(log^2 N)."),
    ("algo", "Implement Aho-Corasick multi-pattern string matching in Rust with failure links and dictionary suffix links for linear-time scanning."),
    ("algo", "Write a minimum-cost maximum-flow algorithm in Python using SPFA/Dijkstra with Johnson potentials."),
    ("algo", "Implement a lock-free skip list or treap in C++20 supporting split, merge, and kth-element queries in O(log N) expected time."),
    ("algo", "Design a streaming reservoir sampling + Count-Min Sketch data structure in Python for tracking heavy-hitter tokens in a 10M-token corpus."),
    ("coding", "Write a complete Python asyncio job runner with bounded concurrency, per-task timeouts, structured JSONL logging, and checkpointed resumption after SIGINT."),
    ("coding", "Implement a minimal SQLite-backed experiment tracker in Python that stores runs, git commit hashes, hardware metrics, and computes paired Wilcoxon/bootstrap comparisons."),
    ("coding", "Write a Python AST transformer that detects mutable default arguments, bare except clauses, and unclosed file handles across a codebase."),
    ("coding", "Implement a clean Python tokenizer/BPE encoder from scratch given `vocab.json` and `merges.txt`, handling byte-level GPT-2/Qwen2 unicode mapping."),
    ("coding", "Write a Python PyTorch custom `torch.autograd.Function` for memory-efficient chunked cross-entropy loss over a 248,320-token vocabulary without materializing full FP32 logits."),
    ("coding", "Implement a deterministic git worktree patch evaluator in Python that applies a candidate edit, runs pytest, measures wall-clock time, and rolls back on failure."),
    ("coding", "Write a Python HTTP proxy that routes single-stream requests (`active == 1`) to a DSpine-15 server and concurrent bursts (`active >= 2`) to an MTP-3 server seamlessly."),
    ("coding", "Implement a Python script that converts merged BF16 LoRA adapters back into safetensors while verifying shape, dtype, NaN/Inf absence, and scalar version markers."),

    # --- Validation set (16 diverse held-out prompts) ---
    ("val_cuda", "Write a CUDA kernel for RoPE (Rotary Position Embedding) in-place on BF16 Q/K tensors [head_dim=128, n_heads, seq_len] with theta=10000000 and explain half-rotation vs interleaved layout."),
    ("val_cuda", "Write a CUDA kernel for parallel prefix-sum (Blelloch scan) over 1024 FP32 elements in shared memory without bank conflicts."),
    ("val_rust", "Write a Rust LRU cache with O(1) get/put using a Vec-backed arena (no raw pointers or unsafe) and a HashMap index."),
    ("val_rust", "Implement a Rust token-bucket rate limiter supporting per-key burst capacity and async wait without busy spinning."),
    ("val_luau", "Write a Luau function that merges candidate patches from 8 parallel coding agents, rejects any patch failing syntax/test checks, and ranks surviving patches by diff minimality and evidence score."),
    ("val_luau", "Implement a Luau JSON schema validator supporting required fields, type checks, enum values, and nested object arrays."),
    ("val_audit", "Audit an async Python FastAPI endpoint that streams files from `/var/data/{filename}` using `os.path.join` and caches responses in Redis without tenant scoping. Detail vulnerabilities and fixes."),
    ("val_audit", "Audit a C++ HTTP header parser that uses `atoi` for `Content-Length`, allocates `new char[len + 1]`, and copies body bytes with `memcpy`. Detail all bugs and fixes."),
    ("val_reverse", "Write a Python parser for safetensors file headers that validates byte offsets, detects overlapping tensor spans, and streams BF16 tensors without loading the full file into RAM."),
    ("val_reverse", "Explain how to reverse-engineer a custom CRC-32 polynomial and initial value from known (input, checksum) pairs."),
    ("val_math", "Prove that the KL divergence D_KL(P || Q) >= 0 with equality iff P = Q almost everywhere using Jensen's inequality, and explain why forward KL vs reverse KL behaves differently in drafter distillation."),
    ("val_math", "Derive the closed-form solution for the linear recurrence a_n = 5 a_{n-1} - 6 a_{n-2} + 2^n with a_0 = 1, a_1 = 4."),
    ("val_algo", "Implement A* search on a 2D weighted grid with diagonal movement, tie-breaking on g-score, and octile distance heuristic. Prove admissibility."),
    ("val_algo", "Implement Kruskal's minimum spanning tree with Disjoint Set Union (path compression + union by rank) in Python and prove O(E log E) complexity."),
    ("val_perf", "Explain how Self-Improvement Memory (SIM) prevents an autonomous coding optimizer from repeating failed hypotheses across rounds, and design a compact JSON schema for episodic + semantic memory."),
    ("val_perf", "Analyze why a 15-token speculative drafter needs higher per-token acceptance alpha to beat a 3-token MTP drafter at batch size 8 than at batch size 1."),
]


def get_model_id(url: str) -> str:
    with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["data"][0]["id"]


def query_one(url: str, model_id: str, idx: int, domain: str, prompt: str, max_tokens: int) -> dict:
    # Mix greedy (temp=0.0) on even prompts and low-temp on-policy (0.4) on odd prompts
    # so the drafter sees both exact greedy trajectories and natural sampling diversity.
    temp = 0.0 if (idx % 2 == 0) else 0.4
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
    ap.add_argument("--out-dir", default=str(ROOT / "drafter" / "data"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = get_model_id(args.url)
    print(f"Collecting {len(BASE_PROMPTS)} trajectories from {model_id} (workers={args.workers}, max_tokens={args.max_tokens})", flush=True)

    t0 = time.monotonic()
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(query_one, args.url, model_id, i, dom, p, args.max_tokens): (i, dom)
            for i, (dom, p) in enumerate(BASE_PROMPTS)
        }
        for fut in concurrent.futures.as_completed(futs):
            i, dom = futs[fut]
            try:
                rec = fut.result()
                results.append(rec)
                if len(results) % 12 == 0 or len(results) == len(BASE_PROMPTS):
                    tot = sum(r["completion_tokens"] for r in results)
                    print(
                        f"  [{len(results):03d}/{len(BASE_PROMPTS)}] "
                        f"comp_tokens={tot:,} elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
            except Exception as e:
                print(f"[ERR] id={i:03d} {dom}: {e}", file=sys.stderr, flush=True)

    results.sort(key=lambda r: r["id"])
    train = [r for r in results if not r["domain"].startswith("val_")]
    val = [r for r in results if r["domain"].startswith("val_")]

    train_path = out_dir / "train_v2_trajectories.jsonl"
    val_path = out_dir / "val_v2_trajectories.jsonl"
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
