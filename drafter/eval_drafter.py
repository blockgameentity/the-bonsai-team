#!/usr/bin/env python3
"""Controlled drafter benchmark: MTP 3 vs Upstream DSpine (7, 15) vs Custom DSpine across 1, 4, 8 agents.

Measures:
- Per-agent & aggregate tok/s across 1, 4, and 8 simultaneous agents
- Draft acceptance rate and mean accepted length (tokens_per_round)
- Shared KV pool capacity and VRAM headroom (Wayfire desktop safety)
- Adaptive drafter selection recommendation (concurrency threshold where MTP vs DSpine wins)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = "/nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3"
DSPINE_UPSTREAM = "models/Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer"


def summarize_concurrency_file(path: Path) -> dict:
    raw = json.loads(path.read_text())
    if not raw.get("ok"):
        return {"ok": False, "error": raw.get("error")}
    by_n: dict[int, dict] = {}
    for row in raw["data"]["rows"]:
        n = row["agents"]
        b = by_n.setdefault(n, {"agg": [], "acc": [], "per_req": []})
        b["agg"].append(row["aggregate_tok_s"])
        for a in row.get("acceptance") or []:
            if a is not None:
                b["acc"].append(a)
        for p in row.get("per_request_decode_tok_s") or []:
            if p is not None:
                b["per_req"].append(p)
    out = {}
    for n, b in sorted(by_n.items()):
        out[str(n)] = {
            "aggregate_tok_s": round(sum(b["agg"]) / len(b["agg"]), 1),
            "per_agent_tok_s": round(sum(b["per_req"]) / len(b["per_req"]), 1) if b["per_req"] else None,
            "acceptance_pct": round(100.0 * sum(b["acc"]) / len(b["acc"]), 1) if b["acc"] else None,
        }
    ss = raw.get("server_start") or {}
    mem = (ss.get("memory") or {}) if isinstance(ss, dict) else {}
    vram = raw.get("vram_guard") or {}
    return {
        "ok": True,
        "by_agents": out,
        "kv_capacity_tokens": ((ss.get("engine") or {}).get("kv_capacity_tokens")),
        "min_free_vram_mib": vram.get("min_free_mib"),
        "server_vram_max_mib": vram.get("server_vram_max_mib"),
        "kv_payload_mib": round((mem.get("kv_payload_bytes") or 0) / (1024 * 1024), 1),
    }


def run_arm(bindir: Path, label: str, extra_args: list[str], levels: list[int], reps: int, max_tokens: int) -> dict:
    cmd = [
        PYTHON, "-I", str(ROOT / "bench" / "harness.py"),
        "concurrency",
        "--config", "configs/bonsai2.5-agents.ini",
        "--bindir", str(bindir),
        "--label", label,
        "--levels", *(str(x) for x in levels),
        "--reps", str(reps),
        "--max-tokens", str(max_tokens),
        *(f"--server-arg={a}" for a in extra_args),
    ]
    print(f"[drafter-eval] running {label} ({' '.join(extra_args) or 'default'})...", flush=True)
    p = subprocess.run(cmd, cwd=ROOT, text=True)
    res_path = ROOT / "bench" / "results" / f"{label}.json"
    if p.returncode != 0 or not res_path.exists():
        return {"ok": False, "rc": p.returncode}
    return summarize_concurrency_file(res_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bindir", type=Path, required=True)
    ap.add_argument("--custom-dspine", type=Path, default=None)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", type=Path, default=ROOT / "bench" / "results" / "drafter-comparison.json")
    args = ap.parse_args()

    arms: list[tuple[str, list[str]]] = [
        ("drafter-mtp3", []),
        ("drafter-dspine7-upstream", [
            "--spec=dspine",
            f"--draft-model={DSPINE_UPSTREAM}",
            "--draft-tokens=7",
            "--cuda-graph-allowance-mib=640",
            "--mtp-attention-window=0",
            "--ngram-archive-mib=0",
            "--no-ngram-native-sessions",
        ]),
    ]
    if args.custom_dspine and args.custom_dspine.exists():
        arms.append((
            "drafter-dspine7-custom",
            [
                "--spec=dspine",
                f"--draft-model={args.custom_dspine}",
                "--draft-tokens=7",
                "--cuda-graph-allowance-mib=640",
            ],
        ))

    report = {"bindir": str(args.bindir), "levels": args.levels, "arms": {}}
    for label, extra in arms:
        report["arms"][label] = run_arm(args.bindir, label, extra, args.levels, args.reps, args.max_tokens)

    # Compute adaptive selection recommendation across concurrency levels
    rec = {}
    for n in args.levels:
        best_arm = None
        best_tps = -1.0
        for label, data in report["arms"].items():
            if data.get("ok"):
                tps = (data["by_agents"].get(str(n)) or {}).get("aggregate_tok_s") or 0.0
                if tps > best_tps:
                    best_tps = tps
                    best_arm = label
        rec[f"{n}_agents"] = {"winner": best_arm, "aggregate_tok_s": best_tps}
    report["adaptive_recommendation"] = rec
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
