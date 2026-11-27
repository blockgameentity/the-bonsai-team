"""Download the public evaluations and their official prompts into bench/aa/data/.

  python3 -I bench/aa/fetch.py            # AA-Omniscience-Public (open) + prompts
  HF_TOKEN=hf_... python3 -I bench/aa/fetch.py --hle   # also HLE-Diamond (gated)

HLE-Diamond is gated on Hugging Face: accept its terms at
https://huggingface.co/datasets/cais/hle-diamond with your account, then pass a read token
in HF_TOKEN. The token is sent only to huggingface.co and is never written anywhere.

Prompts are taken verbatim from their sources and recorded with the URL they came from:
the HLE system and judge prompts from the official repository, the AA-Omniscience answer
and grader prompts from the dataset card.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import DATA, write_jsonl  # noqa: E402

HLE_REPO = "https://raw.githubusercontent.com/centerforaisafety/hle/main/hle_eval/"
OMNI_CARD = "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/raw/main/README.md"
ROWS = "https://datasets-server.huggingface.co/rows"


def get(url: str, token: str | None = None) -> bytes:
    headers = {"User-Agent": "bench-aa/1"}
    if token and urllib.parse.urlparse(url).hostname.endswith("huggingface.co"):
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        return response.read()


def python_string(source: str, name: str) -> str:
    """The string constant `name` assigned at module level in Python `source`."""
    # The official source writes `0|\%|` in a plain string; Python keeps that sequence as
    # written, which is the text HLE's own runs send, so its SyntaxWarning is silenced.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return ast.literal_eval(node.value)
    raise SystemExit(f"{name} not found in the official source")


def card_block(card: str, name: str) -> str:
    """`NAME = \"\"\"...\"\"\"` from a fenced python block in the dataset card, with .strip()
    applied when the card applies it."""
    match = re.search(name + r' = """(.*?)"""(\.strip\(\))?', card, re.S)
    if not match:
        raise SystemExit(f"{name} not found in the AA-Omniscience card")
    return match.group(1).strip() if match.group(2) else match.group(1)


def rows(dataset: str, token: str | None) -> list[dict]:
    out, offset = [], 0
    while True:
        query = urllib.parse.urlencode({"dataset": dataset, "config": "default", "split": "test",
                                        "offset": offset, "length": 100})
        page = json.loads(get(f"{ROWS}?{query}", token))
        batch = [item["row"] for item in page.get("rows", [])]
        out += batch
        offset += len(batch)
        if not batch or offset >= page.get("num_rows_total", 0):
            return out
        time.sleep(0.5)


def inline_image(value, token: str | None) -> str:
    """HLE images as data URIs: the rows API may hand back a URL instead of the string."""
    if not value:
        return ""
    if isinstance(value, str):
        return value
    url = value.get("src") if isinstance(value, dict) else None
    if not url:
        return ""
    raw = get(url, token)
    kind = "png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(raw).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hle", action="store_true", help="also fetch the gated HLE-Diamond")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)

    model_predictions = get(HLE_REPO + "run_model_predictions.py").decode()
    judge_results = get(HLE_REPO + "run_judge_results.py").decode()
    card = get(OMNI_CARD).decode()
    prompts = {
        "fetched": time.strftime("%Y-%m-%d"),
        "hle_system": python_string(model_predictions, "SYSTEM_PROMPT"),
        "hle_judge": python_string(judge_results, "JUDGE_PROMPT"),
        "hle_source": HLE_REPO + "{run_model_predictions,run_judge_results}.py",
        "omniscience_answer": card_block(card, "OMNISCIENCE_ANSWER_PROMPT"),
        "omniscience_grader": card_block(card, "OMNISCIENCE_GRADER_TEMPLATE"),
        "omniscience_source": OMNI_CARD,
    }
    (DATA / "prompts.json").write_text(json.dumps(prompts, indent=1, ensure_ascii=False))
    print("prompts: HLE system/judge, AA-Omniscience answer/grader")

    omni = rows("ArtificialAnalysis/AA-Omniscience-Public-v1.1", None)
    write_jsonl(DATA / "omniscience.jsonl", omni)
    print(f"AA-Omniscience-Public v1.1: {len(omni)} questions")

    if args.hle:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("HLE-Diamond is gated: set HF_TOKEN after accepting its terms")
        hle = rows("cais/hle-diamond", token)
        for row in hle:
            row["image"] = inline_image(row.get("image"), token)
        write_jsonl(DATA / "hle-diamond.jsonl", hle)
        print(f"HLE-Diamond: {len(hle)} questions, {sum(1 for r in hle if r['image'])} with an image")


if __name__ == "__main__":
    main()
