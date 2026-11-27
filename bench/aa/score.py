"""Score every judged file in bench/results/aa into summary.json, with 95% intervals.

  python3 -I bench/aa/score.py

AA-Omniscience: Accuracy, Hallucination Rate (incorrect / (incorrect + partial + not
attempted), per the AA-Omniscience paper; the dataset card does not define it) and the
AA-Omniscience Index, 100 * (correct - incorrect) / total, which the card defines.
HLE-Diamond: accuracy (pass@1), the share the judge marked correct. A response the judge
could not read counts as incorrect, never as missing.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, load_jsonl, wilson  # noqa: E402


def pct(x: float) -> float:
    return round(100 * x, 1)


def omniscience(rows: list[dict]) -> dict:
    grades = collections.Counter(row["grade"] for row in rows)
    n = len(rows)
    correct, incorrect = grades["CORRECT"], grades["INCORRECT"] + grades["UNPARSED"]
    others = n - correct
    low, high = wilson(correct, n)
    low = max(0.0, low)
    return {"n": n, "grades": dict(grades), "accuracy": pct(correct / n), "accuracy_ci95": [pct(low), pct(high)],
            "hallucination_rate": pct(incorrect / others) if others else 0.0,
            "omniscience_index": round(100 * (correct - incorrect) / n, 1)}


def hle(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(1 for row in rows if row.get("correct") == "yes")
    low, high = wilson(correct, n)
    low = max(0.0, low)
    by = collections.defaultdict(lambda: [0, 0])
    for row in rows:
        by[row["stratum"]][1] += 1
        by[row["stratum"]][0] += row.get("correct") == "yes"
    return {"n": n, "accuracy": pct(correct / n), "accuracy_ci95": [pct(low), pct(high)],
            "unparsed": sum(1 for row in rows if row.get("correct") == "unparsed"),
            "by_stratum": {k: f"{c}/{t}" for k, (c, t) in sorted(by.items())}}


def main() -> None:
    summary = {}
    for path in sorted(RESULTS.glob("*.judged.jsonl")):
        rows = load_jsonl(path)
        if not rows:
            continue
        stem = path.name.removesuffix(".judged.jsonl")
        summary[stem] = hle(rows) if stem.startswith("hle-") else omniscience(rows)
        summary[stem]["mean_seconds"] = round(sum(r.get("seconds") or 0 for r in rows) / len(rows), 1)
        print(stem, json.dumps({k: v for k, v in summary[stem].items() if k != "by_stratum"}))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
