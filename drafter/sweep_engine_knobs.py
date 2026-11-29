#!/usr/bin/env python3
"""Paired engine & speculative knob sweep on calibrated SM89 SFU build.

Tests:
  1. Perplexity & prefill score rate of --prefill-cublas vs default
  2. Paired decode throughput (c=1, 4, 8) for:
     - baseline (MTP 3 + calibrated SM89 SFU)
     - NINFER_CUDA_SYNC=spin
     - MTP draft-tokens = 2 and 4
     - --gumbel-sampling
     - --prefill-cublas --prefill-chunk 2048 (including 2K-token prompt prefill TTFT)
  3. Bonsai-LoRA v2 DSpine draft-tokens sweep (k=5, 6, 7, 8, 9, 10) at c=1 and c=8
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFU_DIR = Path("/home/desu/proj/ninfer-all/build-sm89-gcc16-sfu/apps")
NINFER_SERVE = SFU_DIR / "ninfer-serve"
NINFER_PPL = SFU_DIR / "ninfer-perplexity"
PROFILE = ROOT / "configs" / "rtx4090-sm89-sfu.profile"
MODEL = ROOT / "models" / "Ternary-Bonsai-2.5-27B-Uncensored-Caveman-Vision-PQ2_0-ninfer-v3.ninfer"
LORA_V2 = ROOT / "models" / "Bonsai2.5-27B-DSpine15-LoRA-b16-ninfer-v3.ninfer"
CONFIG = ROOT / "configs" / "bonsai2.5-agents.ini"

PROMPTS = [
    "Write a lock-free SPSC ring buffer in C++20 with acquire/release atomics and explain memory ordering.",
    "Audit an Express.js JWT middleware that accepts algorithm='none' and caches sessions by username. Give exact fixes.",
    "Implement Tarjan's strongly connected components algorithm iteratively in Rust without recursion.",
    "Write a Renai Luau plugin function that aggregates 8 worker audit JSON outputs and preserves minority findings with code evidence.",
    "Derive the expected accepted token length per speculative decoding round for acceptance rate alpha and draft window K.",
    "Write a CUDA kernel for fused BF16 RMSNorm + residual add targeting SM89 RTX 4090 with 16-byte vectorized loads.",
    "Explain how to parse a GGUF v3 header in Python and validate tensor alignment offsets.",
    "Design a VRAM watchdog in Python that monitors nvidia-smi free MiB and protects a Wayfire desktop compositor.",
]

LONG_PROMPT = (
    "Review the following C++20 / CUDA kernel module and list the top 3 performance bottlenecks:\n\n"
    + ("// Tile block schedule: 128 threads, 4 warps, 16-byte vectorized BF16 loads, shared memory stride 33.\n"
       "__device__ inline float warp_reduce(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }\n") * 35
)


def wait_health(port: int, proc: subprocess.Popen, log_path: Path, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ninfer-serve exited ({proc.returncode}):\n{log_path.read_text()[-600:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("health timeout")


def one_req(port: int, model_id: str, prompt: str, max_tokens: int) -> tuple[int, float]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.monotonic() - t0
    return data.get("usage", {}).get("completion_tokens", 0), dt


def bench_arm(
    name: str,
    extra_args: list[str],
    port: int,
    concs: tuple[int, ...] = (1, 4, 8),
    extra_env: dict[str, str] | None = None,
    max_tokens: int = 384,
    test_long_prefill: bool = False,
) -> dict:
    log_path = Path(f"/tmp/sweep-{name}.log")
    cmd = [
        str(NINFER_SERVE),
        "--config", str(CONFIG),
        "--max-context", "262144",
        "--host-cache-mib", "2048",
        "--port", str(port),
        *extra_args,
    ]
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        wait_health(port, proc, log_path)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
            model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
        one_req(port, model_id, "Hi.", 16)

        res: dict = {"concurrency": {}}
        if test_long_prefill:
            _, dt_pf = one_req(port, model_id, LONG_PROMPT, 1)
            res["long_prefill_s"] = round(dt_pf, 3)

        for conc in concs:
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [
                    ex.submit(one_req, port, model_id, PROMPTS[i % len(PROMPTS)], max_tokens)
                    for i in range(conc)
                ]
                outs = [f.result() for f in futs]
            wall = time.monotonic() - t0
            tot_tok = sum(o[0] for o in outs)
            tps = round(tot_tok / wall, 2)
            res["concurrency"][str(conc)] = {"tokens": tot_tok, "wall_s": round(wall, 2), "agg_tok_s": tps}
        summary = " ".join(f"c={c}:{res['concurrency'][str(c)]['agg_tok_s']:6.1f}" for c in concs)
        pf = f" pf={res['long_prefill_s']:.3f}s" if test_long_prefill else ""
        print(f"  [{name:24s}] {summary}{pf}", flush=True)
        return res
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main() -> int:
    report: dict = {"prefill_cublas_ppl": {}, "mtp_sweep": {}, "dspine_k_sweep": {}}

    print("=== 1. --prefill-cublas Perplexity & Prefill Score Rate Check ===", flush=True)
    ppl_cmd = [
        str(NINFER_PPL),
        str(MODEL),
        "--corpus", "/nix/store/913wk9bh350wh827z9fy8pjlmsl60ksd-source/eval/corpora/perplexity-1m/manifest.json",
        "--quick",
        "--kv-dtype", "rk4v4",
        "--rope-yarn", "--rope-yarn-factor", "2",
        "--prefill-cublas", "--prefill-chunk", "2048",
    ]
    p = subprocess.run(ppl_cmd, capture_output=True, text=True)
    txt = p.stdout + "\n" + p.stderr
    m_ppl = re.search(r"overall\s+\d+\s+[\d.]+\s+([\d.]+)", txt)
    m_rate = re.search(r"score rate:\s+([\d.]+)\s+tok/s", txt)
    report["prefill_cublas_ppl"] = {
        "rc": p.returncode,
        "overall_ppl": float(m_ppl.group(1)) if m_ppl else None,
        "score_rate_tok_s": float(m_rate.group(1)) if m_rate else None,
    }
    print(f"  --prefill-cublas: PPL={report['prefill_cublas_ppl']['overall_ppl']} (baseline 6.6190) | score_rate={report['prefill_cublas_ppl']['score_rate_tok_s']} tok/s (baseline 2985.4)", flush=True)

    print("\n=== 2. Paired Engine & MTP Knob Sweep (c=1, 4, 8; 384 tok) ===", flush=True)
    mtp_arms = [
        ("baseline_mtp3", [], None, True),
        ("cuda_sync_spin", [], {"NINFER_CUDA_SYNC": "spin"}, False),
        ("mtp_k2", ["--draft-tokens", "2"], None, False),
        ("mtp_k4", ["--draft-tokens", "4"], None, False),
        ("gumbel_mtp3", ["--gumbel-sampling"], None, False),
        ("prefill_cublas_2048", ["--prefill-cublas", "--prefill-chunk", "2048"], None, True),
    ]
    for i, (name, extra, env, do_pf) in enumerate(mtp_arms):
        report["mtp_sweep"][name] = bench_arm(name, extra, 8100 + i, (1, 4, 8), env, test_long_prefill=do_pf)

    print("\n=== 3. Bonsai-LoRA v2 DSpine Draft-Window Sweep (k=5,6,7,8,9,10; c=1,8) ===", flush=True)
    dspine_base = [
        "--spec", "dspine",
        "--draft-model", str(LORA_V2),
        "--mtp-attention-window", "0",
        "--ngram-archive-mib", "0",
        "--no-ngram-native-sessions",
    ]
    for i, k in enumerate((5, 6, 7, 8, 9, 10)):
        name = f"dspine_v2_k{k}"
        report["dspine_k_sweep"][name] = bench_arm(
            name, [*dspine_base, "--draft-tokens", str(k)], 8110 + i, (1, 8)
        )

    out_path = ROOT / "bench" / "results" / "engine_knobs_and_dspine_k_sweep.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full sweep to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
