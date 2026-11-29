#!/usr/bin/env python3
"""Controlled benchmark on calibrated SM89 SFU build:
  - CLI acceptance (k=15) & exact temp=0 lossless verification:
      MTP 3 vs Upstream DSpine 15 vs Bonsai-LoRA v1 (k=15) vs Bonsai-LoRA v2 DSpine 15 (k=15)
  - Multi-agent end-to-end throughput (c=1, 4, 8; 384 tok; calibrated SM89 SFU):
      MTP 3, Adaptive-MTP 5, Upstream DSpine 15, Bonsai-LoRA v2 DSpine 15, Bonsai-LoRA v2 DSpine 7
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFU_DIR = Path("/home/desu/proj/ninfer-all/build-sm89-gcc16-sfu/apps")
NINFER_SERVE = SFU_DIR / "ninfer-serve"
NINFER_CLI = SFU_DIR / "ninfer"
PROFILE = ROOT / "configs" / "rtx4090-sm89-sfu.profile"
MODEL = ROOT / "models" / "Ternary-Bonsai-2.5-27B-Uncensored-Caveman-Vision-PQ2_0-ninfer-v3.ninfer"
UPSTREAM_DSPINE = ROOT / "models" / "Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer"
LORA_V1 = ROOT / "models" / "Bonsai2.5-27B-DSpine-LoRA-b16-ninfer-v3.ninfer"
LORA_V2 = ROOT / "models" / "Bonsai2.5-27B-DSpine15-LoRA-b16-ninfer-v3.ninfer"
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
    name: str, extra_args: list[str], port: int, max_tokens: int = 384, concurrencies=(1, 4, 8)
) -> dict:
    log_path = Path(f"/tmp/bench-sfu-{name}.log")
    cmd = [
        str(NINFER_SERVE),
        "--config", str(CONFIG),
        "--device-profile-path", str(PROFILE),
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
        log_txt = log_path.read_text(errors="replace")
        cap_m = re.search(r"capacity \| ([^\n]+)", log_txt)
        cap_line = cap_m.group(1).strip() if cap_m else ""

        one_request(port, model_id, "Say hi.", 16)
        results = {"capacity": cap_line, "concurrency": {}}
        for conc in concurrencies:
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
            print(f"  [{name:24s}] c={conc}: {agg_tps:6.1f} tok/s ({tot_tok} tok / {wall:.2f}s)", flush=True)
        return results
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main() -> int:
    report = {"cli": {}, "serve": {}}

    print("=== 1. CLI Acceptance (k=15 for DSpine, k=3 for MTP; 4 prompts x 256 tok, temp=0) ===", flush=True)
    for name, draft, spec, k in [
        ("mtp3", None, "mtp", 3),
        ("dspine15_upstream", UPSTREAM_DSPINE, "dspine", 15),
        ("dspine15_lora_v1", LORA_V1, "dspine", 15),
        ("dspine15_lora_v2", LORA_V2, "dspine", 15),
    ]:
        acc = run_cli_acceptance(draft, spec, k)
        report["cli"][name] = acc
        print(
            f"  [{name:20s}] acc={acc['acceptance_rate_pct']:5.2f}% "
            f"len={acc['tokens_per_round']:.3f} tok/round "
            f"pos1..7={acc['accepted_by_pos'][:7]} pos8..15={acc['accepted_by_pos'][7:]}",
            flush=True,
        )

    outs = [report["cli"][k]["sample_out_prefix"] for k in ("mtp3", "dspine15_upstream", "dspine15_lora_v2")]
    report["exact_distribution_match_temp0"] = (outs[0] == outs[1] == outs[2])
    print(f"  Exact temp=0 output match across MTP3 / Upstream-DSpine15 / LoRA-v2-DSpine15: {report['exact_distribution_match_temp0']}", flush=True)

    print("\n=== 2. Calibrated SM89 SFU Multi-Agent Throughput (c=1, 4, 8; 384 tok) ===", flush=True)
    dspine_common = [
        "--spec", "dspine",
        "--mtp-attention-window", "0",
        "--ngram-archive-mib", "0",
        "--no-ngram-native-sessions",
    ]
    arms = [
        ("sfu_cal_mtp3", [], (1, 4, 8)),
        ("sfu_cal_adaptive_mtp5", ["--adaptive-mtp", "--draft-tokens", "5"], (1, 4, 8)),
        ("sfu_cal_dspine15_up", [*dspine_common, "--draft-model", str(UPSTREAM_DSPINE), "--draft-tokens", "15"], (1, 4, 8)),
        ("sfu_cal_dspine15_v2", [*dspine_common, "--draft-model", str(LORA_V2), "--draft-tokens", "15"], (1, 4, 8)),
        ("sfu_cal_dspine7_v2", [*dspine_common, "--draft-model", str(LORA_V2), "--draft-tokens", "7"], (1, 4, 8)),
    ]
    for i, (name, extra, concs) in enumerate(arms):
        try:
            report["serve"][name] = run_serve_arm(name, extra, 8091 + i, concurrencies=concs)
        except Exception as e:
            print(f"  [{name:24s}] FAILED: {e}", flush=True)
            report["serve"][name] = {"error": str(e)}

    out_path = ROOT / "bench" / "results" / "dspine15_lora_v2_sfu_calibrated.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
