"""Shared pieces of the Artificial Analysis-style runners (bench/aa). Standard library only.

The evaluations are public ones from the Artificial Analysis Intelligence Index v5.0.2
(https://artificialanalysis.ai/methodology/intelligence-benchmarking): HLE-Diamond and
AA-Omniscience-Public v1.1. Prompts are copied verbatim from their published sources by
fetch.py into data/prompts.json, never typed from memory.
"""
from __future__ import annotations

import json
import math
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = HERE / "data"
RESULTS = ROOT / "bench" / "results" / "aa"
SERVER = "http://127.0.0.1:8080"
MODEL_ID = "bonsai2.5-27b-uncensored-caveman"
# THE config's realistic cap; Qwen allows more, AA asks for the most the lab discloses.
ANSWER_TOKENS = 65536


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def prompts() -> dict:
    path = DATA / "prompts.json"
    if not path.exists():
        raise SystemExit("bench/aa/data/prompts.json is missing: run bench/aa/fetch.py first")
    return json.loads(path.read_text())


def stratified(rows: list[dict], key: str, limit: int | None, seed: int = 20261127) -> list[dict]:
    """A deterministic subset with the same mix of `key` as the whole set.

    Every stratum keeps round(share * limit) items (at least one), so a subset run is
    comparable to the full set's composition; the same seed always gives the same subset.
    """
    if not limit or limit >= len(rows):
        return list(rows)
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row.get(key)), []).append(row)
    rng = random.Random(seed)
    picked: list[dict] = []
    for name in sorted(groups):
        group = sorted(groups[name], key=lambda r: str(r.get("id") or r.get("question_id")))
        rng.shuffle(group)
        take = max(1, round(len(group) * limit / len(rows)))
        picked += group[:take]
    rng.shuffle(picked)
    return picked[:limit]


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion, as fractions."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    denominator = 1 + z * z / total
    return ((centre - margin) / denominator, (centre + margin) / denominator)


def chat(messages: list[dict], *, max_tokens: int = ANSWER_TOKENS, effort: str = "xhigh",
         thinking: bool = True, response_format: dict | None = None, timeout: int = 7200) -> dict:
    """One Chat Completions call to the local NInfer server; returns the parsed body.

    Sampling is the server's own preset for the model (Qwen's recommendation for thinking
    requests), which is what AA does when a lab recommends a temperature.
    """
    kwargs = {"enable_thinking": thinking}
    if thinking:
        kwargs["reasoning_effort"] = effort
    body = {"model": MODEL_ID, "messages": messages, "max_tokens": max_tokens,
            "chat_template_kwargs": kwargs}
    if response_format:
        body["response_format"] = response_format
    request = urllib.request.Request(SERVER + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code == 429 and attempt < 4:  # the queue is full: wait and retry
                time.sleep(5 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def content_of(body: dict) -> tuple[str, dict]:
    choice = body["choices"][0]
    return (choice["message"].get("content") or "", {
        "finish": choice.get("finish_reason"),
        "usage": body.get("usage", {}),
    })
