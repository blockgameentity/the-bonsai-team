#!/usr/bin/env python3
"""Controlled paired benchmark: MTP 3 vs Upstream DSpine 7 vs Bonsai-LoRA DSpine 7
across 1, 4, and 8 concurrent agents on RTX 4090 (Wayfire-safe).

Measures:
  - End-to-end aggregate decode tok/s at concurrency 1, 4, 8
  - Per-arm acceptance rate & accepted tokens/round (via ninfer-serve /metrics or stderr)
  - VRAM free/used & KV capacity
  - Exact lossless distribution verification at temperature=0 across all 3 arms
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NINFER_SERVE = Path("/home/desu/proj/ninfer-all/build-sm89-gcc16/apps/ninfer-serve")
NINFER_CLI = Path("/home/desu/proj/ninfer-all/build-sm89-gcc16/apps/ninfer")
MODEL = ROOT / "models" / "Ternary-Bonsai-2.5-27B-Uncensored-Caveman-Vision-PQ2_0-ninfer-v3.ninfer"
UPSTREAM_DSPINE = ROOT / "models" / "Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer"
LORA_DSPINE = ROOT / "models" / "Bonsai2.5-27B-DSpine-LoRA-b16-ninfer-v3.ninfer"
CONFIG = ROOT / "configs" / "bonsai2.5-agents.ini"

BENCH_PROMPTS = [
    "Write a lock-free SPSC ring buffer in C++20 with acquire/release atomics and explain memory ordering.",
    "Audit an Express.js JWT middleware that accepts algorithm='none' and caches sessions by username. Give exact fixes.",
    "Implement Tarjan's strongly connected components algorithm iteratively in Rust without recursion.",
    "Write a Renai Luau plugin function that aggregates 8 worker audit JSON outputs and preserves minority findings with code evidence.",
    "Derive the expected accepted token length per speculative decoding round for acceptance rate alpha and draft window K.",
    "Write a CUDA kernel for fused BF16 RMSNorm + residual add targeting SM89 RTX 4090 with 16-byte vectorized loads.",
    "Explain how to parse a GGUF v3 header in Python and validate tensor alignment offsets.",
    "Design a VRAM watchdog in Python that monitors nvidia-smi free MiB and protects a Wayfire desktop compositor.",
]


def wait_health(port: int, proc: subprocess.Popen, log_path: Path, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ninfer-serve exited ({proc.returncode}):\n{log_path.read_text()[-800:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("ninfer-serve health timeout")


def one_request(port: int, model_id: str, prompt: str, max_tokens: int) -> tuple[int, float, str]:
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
    comp = data.get("usage", {}).get("completion_tokens", 0)
    msg = data["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
    return comp, dt, text


def run_cli_acceptance(draft_path: Path | None, spec: str, draft_tokens: int) -> dict:
    """Measure exact acceptance rate & length across 4 diverse prompts via ninfer CLI."""
    rounds_tot = 0
    drafted_tot = 0
    accepted_tot = 0
    pos_tot = [0] * draft_tokens
    sample_out = ""
    for i, prompt in enumerate(BENCH_PROMPTS[:4]):
        cmd = [
            str(NINFER_CLI),
            str(MODEL),
            "--spec", spec,
            "--draft-tokens", str(draft_tokens),
            "--max-context", "4096",
            "--max-new", "256",
            "--temperature", "0",
            "--prompt", prompt,
        ]
        if draft_path is not None:
            cmd.extend(["--draft-model", str(draft_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if i == 0:
            sample_out = proc.stdout.strip()
        stderr = proc.stderr
        m_r = re.search(r"(?:dspine|mtp)\s+rounds\s+(\d+)", stderr)
        m_d = re.search(r"(?:dspine|mtp)\s+drafted tokens\s+(\d+)", stderr)
        m_a = re.search(r"(?:dspine|mtp)\s+accepted tokens\s+(\d+)", stderr)
        m_p = re.search(r"(?:dspine|mtp)\s+accepted by pos\s+([\d,]+)", stderr)
        if m_r:
            rounds_tot += int(m_r.group(1))
        if m_d:
            drafted_tot += int(m_d.group(1))
        if m_a:
            accepted_tot += int(m_a.group(1))
        if m_p:
            vals = [int(x) for x in m_p.group(1).split(",")]
            for j, v in enumerate(vals[:draft_tokens]):
                pos_tot[j] += v
    acc_rate = round(100.0 * accepted_tot / max(1, drafted_tot), 2)
    acc_len = round((accepted_tot + rounds_tot) / max(1, rounds_tot), 3)
    return {
        "rounds": rounds_tot,
        "drafted": drafted_tot,
        "accepted": accepted_tot,
        "acceptance_rate_pct": acc_rate,
        "tokens_per_round": acc_len,
        "accepted_by_pos": pos_tot,
        "sample_out_prefix": sample_out[:200],
    }


def run_serve_arm(
    name: str, extra_args: list[str], port: int, max_tokens: int = 384
) -> dict:
    log_path = Path(f"/tmp/bench-drafter-{name}.log")
    cmd = [
        str(NINFER_SERVE),
        "--config", str(CONFIG),
        "--max-context", "262144",
        "--host-cache-mib", "2048",
        "--port", str(port),
        *extra_args,
    ]
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    try:
        wait_health(port, proc, log_path)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
            model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
        # Parse startup capacity/VRAM from log
        log_txt = log_path.read_text(errors="replace")
        cap_m = re.search(r"capacity \| ([^\n]+)", log_txt)
        cap_line = cap_m.group(1).strip() if cap_m else ""

        # Warmup 1 short request
        one_request(port, model_id, "Say hi.", 16)

        results = {"capacity": cap_line, "concurrency": {}}
        for conc in (1, 4, 8):
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [
                    ex.submit(one_request, port, model_id, BENCH_PROMPTS[i % len(BENCH_PROMPTS)], max_tokens)
                    for i in range(conc)
                ]
                outs = [f.result() for f in futs]
            wall = time.monotonic() - t0
            tot_tok = sum(o[0] for o in outs)
            agg_tps = round(tot_tok / wall, 2)
            results["concurrency"][str(conc)] = {
                "tokens": tot_tok,
                "wall_s": round(wall, 2),
                "agg_tok_s": agg_tps,
                "per_stream_tok_s": round(agg_tps / conc, 2),
            }
            if conc == 1:
                results["c1_output_hash"] = hash(outs[0][2])
                results["c1_output_preview"] = outs[0][2][:160]
            print(f"  [{name:18s}] c={conc}: {agg_tps:6.1f} tok/s ({tot_tok} tok / {wall:.2f}s)", flush=True)
        return results
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main() -> int:
    report = {"arms": {}}

    print("=== 1. CLI Acceptance & Lossless Verification (4 prompts x 256 tok, temp=0) ===", flush=True)
    for name, draft, spec, k in [
        ("mtp3", None, "mtp", 3),
        ("dspine7_upstream", UPSTREAM_DSPINE, "dspine", 7),
        ("dspine7_lora", LORA_DSPINE, "dspine", 7),
    ]:
        acc = run_cli_acceptance(draft, spec, k)
        report["arms"][name] = {"cli_acceptance": acc}
        print(
            f"  [{name:18s}] acc={acc['acceptance_rate_pct']:5.2f}% "
            f"len={acc['tokens_per_round']:.3f} tok/round "
            f"by_pos={acc['accepted_by_pos']}",
            flush=True,
        )

    # Verify exact greedy output match across all 3 arms!
    outs = [report["arms"][k]["cli_acceptance"]["sample_out_prefix"] for k in ("mtp3", "dspine7_upstream", "dspine7_lora")]
    report["exact_distribution_match_temp0"] = (outs[0] == outs[1] == outs[2])
    print(f"  Exact temp=0 output match across MTP3 / Upstream-DSpine / LoRA-DSpine: {report['exact_distribution_match_temp0']}", flush=True)

    print("\n=== 2. Multi-Agent End-to-End Throughput (c=1, 4, 8; max-context=262144; 384 tok) ===", flush=True)
    arms_serve = [
        ("mtp3", []),
        (
            "dspine7_upstream",
            [
                "--spec", "dspine",
                "--draft-model", str(UPSTREAM_DSPINE),
                "--draft-tokens", "7",
                "--mtp-attention-window", "0",
                "--ngram-archive-mib", "0",
                "--no-ngram-native-sessions",
            ],
        ),
        (
            "dspine7_lora",
            [
                "--spec", "dspine",
                "--draft-model", str(LORA_DSPINE),
                "--draft-tokens", "7",
                "--mtp-attention-window", "0",
                "--ngram-archive-mib", "0",
                "--no-ngram-native-sessions",
            ],
        ),
    ]
    for i, (name, extra) in enumerate(arms_serve):
        report["arms"][name]["serve"] = run_serve_arm(name, extra, 8091 + i)

    out_path = ROOT / "bench" / "results" / "dspine_lora_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full comparison report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
