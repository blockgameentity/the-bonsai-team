"""Grade answers with each evaluation's official grader prompt, run by the local Bonsai.

  python3 -I bench/aa/judge.py bench/results/aa/omniscience-single.answers.jsonl
  python3 -I bench/aa/judge.py <answers> --mock     # no model: substring match, for plumbing tests

AA grades with GPT-5.6 Luna (medium). No external model is used here (the operator's
choice), so Bonsai grades its own answers with the same prompts, thinking at `medium`.
That is a known bias toward lenient self-grading; HLE's judge is asked only whether two
answers match, and AA-Omniscience's grader only to classify against the gold target, which
limits it, and every verdict is kept with its reasoning for inspection.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import chat, content_of, load_jsonl, prompts  # noqa: E402

GRADES = {"A": "CORRECT", "B": "INCORRECT", "C": "PARTIAL_ANSWER", "D": "NOT_ATTEMPTED"}
HLE_SCHEMA = {"type": "json_schema", "json_schema": {"name": "ExtractedAnswer", "strict": True, "schema": {
    "type": "object", "additionalProperties": False,
    "required": ["extracted_final_answer", "reasoning", "correct", "confidence"],
    "properties": {
        "extracted_final_answer": {"type": "string"},
        "reasoning": {"type": "string"},
        "correct": {"type": "string", "enum": ["yes", "no"]},
        "confidence": {"type": "integer"},
    }}}}


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def judge_omniscience(row: dict, mock: bool) -> dict:
    if not row["response"].strip():
        return {"grade": "NOT_ATTEMPTED", "judge": "empty response"}
    if mock:
        response = normalise(row["response"])
        grade = ("CORRECT" if normalise(row["gold"]) in response
                 else "NOT_ATTEMPTED" if "don't know" in response else "INCORRECT")
        return {"grade": grade, "judge": "mock"}
    prompt = prompts()["omniscience_grader"].format(
        question=row["question"], target=row["gold"], predicted_answer=row["response"])
    text, _ = content_of(chat([{"role": "user", "content": prompt}], max_tokens=16384, effort="medium"))
    letter = re.search(r"\b([ABCD])\b", text.strip())
    return {"grade": GRADES.get(letter.group(1)) if letter else "UNPARSED", "judge": text[-300:]}


def judge_hle(row: dict, mock: bool) -> dict:
    if not row["response"].strip():
        return {"correct": "no", "judge": "empty response"}
    if mock:
        found = re.search(r"Answer:\s*(.+)", row["response"])
        extracted = found.group(1).strip() if found else "None"
        return {"correct": "yes" if normalise(extracted) == normalise(row["gold"]) else "no",
                "extracted": extracted, "judge": "mock"}
    prompt = prompts()["hle_judge"].format(
        question=row["question"], correct_answer=row["gold"], response=row["response"])
    text, _ = content_of(chat([{"role": "user", "content": prompt}], max_tokens=16384, effort="medium",
                              response_format=HLE_SCHEMA))
    try:
        parsed = json.loads(text)
        return {"correct": parsed["correct"], "extracted": parsed["extracted_final_answer"],
                "judge": parsed["reasoning"][-300:]}
    except (json.JSONDecodeError, KeyError):
        return {"correct": "unparsed", "judge": text[-300:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = load_jsonl(args.answers)
    hle = args.answers.name.startswith("hle-")
    out = args.answers.with_name(args.answers.name.replace(".answers.jsonl", ".judged.jsonl"))
    done = {row["id"]: row for row in load_jsonl(out)} if out.exists() else {}
    todo = [row for row in rows if row["id"] not in done]
    print(f"{out.name}: {len(rows)} answers, {len(done)} judged, {len(todo)} to go", flush=True)

    def one(row: dict) -> dict:
        verdict = judge_hle(row, args.mock) if hle else judge_omniscience(row, args.mock)
        return {**row, **verdict}

    with out.open("a") as sink, cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(one, todo):
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
    print(f"judged: {out}")


if __name__ == "__main__":
    main()
