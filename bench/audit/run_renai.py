#!/usr/bin/env python3
"""Renai-native audit benchmark runner (replaces the superseded Python orchestra.py harness).

Runs the exact same inventory.py audit task through Renai (`renai run --json`) with the
`bonsai-team` Luau plugin (1 Bonsai orchestrator + 8 parallel Bonsai workers) in an isolated
workspace copy of `bench/audit/target/inventory.py`, then scores the edited file against the
frozen hidden test suite (`bench/audit/score.py`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
AUDIT = Path(__file__).resolve().parent
TARGET = AUDIT / "target" / "inventory.py"
RUNS = AUDIT / "runs"
MODEL_ID = os.environ.get("BONSAI_MODEL", "bonsai2.5-27b-uncensored-caveman")
RENAI_BIN = Path(os.environ.get("RENAI_BIN", "/home/desu/proj/renai/target/debug/renai"))
PYTHON = str(ROOT / ".venv-train" / "bin" / "python")

AUDIT_PROMPT = """\
You are the lead engineer on a code audit of `inventory.py` in this workspace.
One `Inventory` object is shared by many request threads in production.

1. Call `bonsai-team.team{task = ..., mode = "review"}` first to run 8 parallel specialist reviewers.
2. Wait and aggregate in ONE turn using `bonsai-team.await_and_synthesize{mode = "review"}`.
3. Inspect every corroborated finding AND every high-evidence minority finding directly in `inventory.py`.
4. Edit `inventory.py` in place to fix EVERY real defect (correctness, security, concurrency, data/I/O, numbers, API contract, resources) while preserving the exact public API (class Inventory, method names, parameters, return values, module constants, stdlib only).
5. Run `python3 -m py_compile inventory.py` and verify your changes before finishing.
"""


def prepare_renai_home(home: Path, settings_src: Path) -> None:
    (home / "plugins" / "bonsai-team").mkdir(parents=True, exist_ok=True)
    shutil.copy2(settings_src, home / "settings.toml")
    shutil.copy2(ROOT / ".renai" / "plugins" / "bonsai-team" / "init.luau", home / "plugins" / "bonsai-team" / "init.luau")


def run_renai_audit(rep: int, *, arm: str = "renai-team", settings_name: str = "configs/renai-audit-team.toml") -> dict:
    if not RENAI_BIN.exists():
        raise SystemExit(f"RENAI_BIN not found: {RENAI_BIN}")
    run_dir = RUNS / f"{arm}-{rep}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    work = run_dir / "workspace"
    work.mkdir()
    shutil.copy2(TARGET, work / "inventory.py")

    home = run_dir / "renai-home"
    settings_path = Path(settings_name)
    if not settings_path.is_absolute():
        settings_path = ROOT / settings_name if (ROOT / settings_name).exists() else (ROOT / "bench" / "renai" / settings_name)
    prepare_renai_home(home, settings_path)

    cmd = [
        str(RENAI_BIN),
        "--home", str(home),
        "run", "--json", "--allow", "all",
        "--model", f"local-ninfer-8080/{MODEL_ID}",
        AUDIT_PROMPT,
    ]
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=work,
        capture_output=True,
        text=True,
        timeout=3600,
        env={**os.environ, "LLAMA_API_KEY": "bonsai-bench-placeholder-7f3a9c"},
    )
    wall = time.time() - t0
    (run_dir / "renai.stdout.json").write_text(proc.stdout)
    (run_dir / "renai.stderr.txt").write_text(proc.stderr)
    shutil.copy2(work / "inventory.py", run_dir / "inventory.py")

    # Score against frozen hidden test suite (never visible to agent)
    score_proc = subprocess.run(
        [PYTHON, "-I", str(AUDIT / "score.py"), str(run_dir / "inventory.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    score_data = None
    try:
        score_data = json.loads(score_proc.stdout)
    except json.JSONDecodeError:
        score_data = {"raw": score_proc.stdout, "stderr": score_proc.stderr}

    meta = {
        "arm": arm,
        "rep": rep,
        "harness": "renai",
        "renai_bin": str(RENAI_BIN),
        "wall_seconds": round(wall, 2),
        "rc": proc.returncode,
        "score": score_data,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--arm", default="renai-team")
    ap.add_argument("--settings", default="configs/renai-audit-team.toml")
    args = ap.parse_args()
    meta = run_renai_audit(args.rep, arm=args.arm, settings_name=args.settings)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
