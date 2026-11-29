#!/usr/bin/env python3
"""Reproducible multi-domain capability evaluation: Single Bonsai vs 8-Worker Team (Evolve + Held-Out)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from rsi.evaluator import evaluate_harness  # noqa: E402


def main() -> None:
    out = {
        "evolve_single": evaluate_harness(ROOT, split="evolve", arm="single"),
        "evolve_team": evaluate_harness(ROOT, split="evolve", arm="team"),
        "heldout_single": evaluate_harness(ROOT, split="heldout", arm="single"),
        "heldout_team": evaluate_harness(ROOT, split="heldout", arm="team"),
    }
    dest = ROOT / "bench" / "results" / "eval-single-vs-team.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out.items():
        print(
            f"  {k:16s}: {v.get('passed')}/{v.get('total')} ({v.get('score')}%) "
            f"wall={v.get('wall_s')}s tokens={v.get('total_tokens')} "
            f"verified_tasks/min={v.get('verified_tasks_per_min')}",
            flush=True,
        )
    print(f"Saved: {dest}", flush=True)


if __name__ == "__main__":
    main()
