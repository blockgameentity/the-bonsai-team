#!/usr/bin/env python3
"""Dump exact BF16 target hidden states at DSpine target_layer_ids=[1,16,31,46,61]
plus exact token IDs for every trajectory in train/val JSONL files.

Uses ninfer-serve built with NINFER_DUMP_DSPINE_TAPS support, running at
max-concurrency=1 with max_tokens=1 so every trajectory is prefilled cleanly
through Ternary-Bonsai-2.5-27B-Uncensored-Caveman-Vision-PQ2_0.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NINFER_SERVE = Path("/home/desu/proj/ninfer-all/build-sm89-gcc16-sfu/apps/ninfer-serve")
MODEL = ROOT / "models" / "Ternary-Bonsai-2.5-27B-Uncensored-Caveman-Vision-PQ2_0-ninfer-v3.ninfer"
DRAFT = ROOT / "models" / "Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer"


def wait_health(port: int, proc: subprocess.Popen, log_path: Path, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = log_path.read_text(errors="replace")[:500]
            raise RuntimeError(f"ninfer-serve exited early ({proc.returncode}):\n{err}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("ninfer-serve failed to become healthy")


def dump_split(jsonl_path: Path, out_dir: Path, port: int) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    env = os.environ.copy()
    env["NINFER_DUMP_DSPINE_TAPS"] = str(out_dir)

    cmd = [
        str(NINFER_SERVE),
        str(MODEL),
        "--draft-model", str(DRAFT),
        "--spec", "dspine",
        "--draft-tokens", "7",
        "--max-concurrency", "1",
        "--max-context", "4096",
        "--host-cache-mib", "2048",
        "--mtp-attention-window", "0",
        "--ngram-archive-mib", "0",
        "--no-ngram-native-sessions",
        "--embedding-residency", "device",
        "--port", str(port),
    ]
    log_path = out_dir / "server.log"
    with log_path.open("wb") as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    try:
        wait_health(port, proc, log_path)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
            model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
        t0 = time.monotonic()
        for idx, row in enumerate(rows):
            payload = {
                "model": model_id,
                "prompt": row["full_text"],
                "max_tokens": 1,
                "temperature": 0.0,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                _ = r.read()
            if (idx + 1) % 8 == 0 or idx + 1 == len(rows):
                print(
                    f"  [{jsonl_path.name}] prefilled {idx+1}/{len(rows)} "
                    f"({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    chunks = sorted(out_dir.glob("chunk_*.bin"))
    total_mb = sum(p.stat().st_size for p in chunks) / (1024 * 1024)
    print(f"Dumped {len(chunks)} chunks ({total_mb:.1f} MiB) into {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "drafter" / "data" / "train_trajectories.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "drafter" / "data" / "val_trajectories.jsonl"))
    ap.add_argument("--cache-dir", default=str(ROOT / "drafter" / "cache"))
    ap.add_argument("--port", type=int, default=8089)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    dump_split(Path(args.train), cache_dir / "taps_train", args.port)
    dump_split(Path(args.val), cache_dir / "taps_val", args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
