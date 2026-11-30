"""Answer an evaluation with one Bonsai (arm `single`) or the Bonsai team in renai (`team`).

  python3 -I bench/aa/run.py --eval omniscience --arm single
  python3 -I bench/aa/run.py --eval hle --arm team --limit 40
  python3 -I bench/aa/run.py --eval omniscience --arm single --mock gold   # no model: plumbing test

single  One request per question to the local NInfer server: the eval's official prompt as
        the system message, xhigh thinking, the server's own sampling preset, 65,536 tokens.
team    `renai run --json` per question in an empty workspace, with bench/renai/arm-c-team.toml
        and the bonsai-team plugin (8 workers), the eval's prompt in the user turn. One
        question at a time: each one already fans out to every lane.

Answers go to bench/results/aa/<eval>-<arm>[-<limit>].answers.jsonl, one line per question;
a rerun skips questions that already have an answer, so an interrupted night resumes.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, MODEL_ID, RESULTS, ROOT, chat, content_of, load_jsonl, prompts, stratified  # noqa: E402

RENAI_BIN = Path(os.environ.get("RENAI_BIN", "/home/desu/proj/renai/target/release/renai"))
WORK = Path(os.environ.get("AA_WORK", "/var/tmp/bonsai-aa"))
PROVENANCE = "\n\n---\n\nEvidence:"


def items(eval_name: str) -> list[dict]:
    """The evaluation as uniform items: id, question, gold, stratum, system prompt, image."""
    p = prompts()
    if eval_name == "omniscience":
        return [{
            "id": row["question_id"], "question": row["question"], "gold": row["answer"],
            "stratum": row["domain"], "image": "",
            "system": p["omniscience_answer"].format(domain=row["domain"], subtopic=row["subtopic"]),
        } for row in load_jsonl(DATA / "omniscience.jsonl")]
    path = DATA / "hle-diamond.jsonl"
    if not path.exists():
        raise SystemExit("HLE-Diamond is not downloaded: HF_TOKEN=... python3 -I bench/aa/fetch.py --hle")
    return [{
        "id": row["id"], "question": row["question"], "gold": row["answer"],
        "answer_type": row.get("answer_type"), "stratum": row.get("category") or row.get("answer_type"),
        "image": row.get("image") or "", "system": p["hle_system"],
    } for row in load_jsonl(path)]


def mock_answer(item: dict, mode: str, eval_name: str) -> str:
    if mode == "abstain":
        return "I don't know."
    answer = item["gold"] if mode == "gold" else "zzz-not-the-answer"
    if eval_name == "hle":
        return f"Explanation: mock\nAnswer: {answer}\nConfidence: 100%"
    return answer


def answer_single(item: dict) -> dict:
    user = [{"type": "text", "text": item["question"]}]
    if item["image"]:
        user.append({"type": "image_url", "image_url": {"url": item["image"]}})
    started = time.time()
    body = chat([{"role": "system", "content": item["system"]},
                 {"role": "user", "content": user if item["image"] else item["question"]}])
    text, meta = content_of(body)
    return {"response": text, **meta, "seconds": time.time() - started}


def team_home() -> Path:
    """One renai home for the run: the team arm's settings and the plugin, nothing else."""
    home = WORK / "home"
    if not (home / "settings.toml").exists():
        (home / "plugins" / "bonsai-team").mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "bench" / "renai" / "arm-c-team.toml", home / "settings.toml")
        shutil.copy(ROOT / ".renai" / "plugins" / "bonsai-team" / "init.luau",
                    home / "plugins" / "bonsai-team" / "init.luau")
    return home


def answer_team(item: dict) -> dict:
    if not RENAI_BIN.exists():
        raise SystemExit(f"{RENAI_BIN} is missing: build renai (cargo build --release -p renai-cli)")
    workspace = WORK / "workspaces" / str(item["id"])
    shutil.rmtree(workspace, ignore_errors=True)
    workspace.mkdir(parents=True)
    command = [str(RENAI_BIN), "--home", str(team_home()), "run", "--json",
               "--model", f"local-ninfer-8080/{MODEL_ID}"]
    if item["image"]:
        header, data = item["image"].split(",", 1)
        image = workspace / ("question." + ("png" if "png" in header else "jpg"))
        image.write_bytes(base64.b64decode(data))
        command += ["--image", str(image)]
    command.append(f"{item['system']}\n\n{item['question']}")
    started = time.time()
    run = subprocess.run(command, cwd=workspace, capture_output=True, text=True, timeout=4 * 3600,
                         env={**os.environ, "LLAMA_API_KEY": "bonsai-bench-placeholder-7f3a9c"})
    try:
        doc = json.loads(run.stdout)
    except json.JSONDecodeError:
        return {"response": "", "finish": f"renai exited {run.returncode}", "stderr": run.stderr[-2000:],
                "seconds": time.time() - started}
    text = doc.get("assistant_text") or ""
    return {"response": text.split(PROVENANCE)[0], "finish": doc.get("stop"),
            "completed": doc.get("completed"), "turns": doc.get("turns"),
            "tool_calls": doc.get("tool_calls"), "usage": doc.get("usage"),
            "seconds": time.time() - started}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", choices=["omniscience", "hle"], required=True)
    ap.add_argument("--arm", choices=["single", "team"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="stratified subset size")
    ap.add_argument("--workers", type=int, default=None, help="single: 8, team: 1")
    ap.add_argument("--mock", choices=["gold", "wrong", "abstain"], default=None)
    args = ap.parse_args()
    chosen = stratified(items(args.eval), "stratum", args.limit)
    stem = f"{args.eval}-{args.arm}" + (f"-{args.limit}" if args.limit else "") + (f"-mock-{args.mock}" if args.mock else "")
    out = RESULTS / f"{stem}.answers.jsonl"
    done = {row["id"] for row in load_jsonl(out)} if out.exists() else set()
    todo = [item for item in chosen if item["id"] not in done]
    print(f"{stem}: {len(chosen)} questions, {len(done)} already answered, {len(todo)} to go", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    def one(item: dict) -> dict:
        if args.mock:
            result = {"response": mock_answer(item, args.mock, args.eval), "finish": "mock", "seconds": 0}
        else:
            try:
                result = answer_single(item) if args.arm == "single" else answer_team(item)
            except Exception as error:  # noqa: BLE001 - recorded, scored as a failure
                result = {"response": "", "finish": f"error: {error!r}"[:500], "seconds": 0}
        return {"id": item["id"], "stratum": item["stratum"], "question": item["question"],
                "gold": item["gold"], "answer_type": item.get("answer_type"), **result}

    workers = args.workers or (8 if args.arm == "single" else 1)
    with out.open("a") as sink, cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for index, row in enumerate(pool.map(one, todo), 1):
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            if index % 10 == 0 or index == len(todo):
                print(f"  {index}/{len(todo)}", flush=True)
    print(f"answers: {out}")


if __name__ == "__main__":
    main()
