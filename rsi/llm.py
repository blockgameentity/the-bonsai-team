#!/usr/bin/env python3
"""Optimizer LLM client (local Bonsai 2.5 27B by default, configurable for optional frontier models).

Engineered specifically so a 27B local model can reliably drive the proposer and selector
roles without frontier assistance: strict JSON schemas, automatic fenced-JSON extraction,
balanced-brace recovery, and bounded repair retries.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_URL = os.environ.get("BONSAI_OPTIMIZER_URL", "http://127.0.0.1:8080/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("BONSAI_OPTIMIZER_MODEL", "bonsai2.5-27b-uncensored-caveman")
DEFAULT_API_KEY = os.environ.get("BONSAI_OPTIMIZER_API_KEY", "")


@dataclass
class OptimizerLLMConfig:
    url: str = DEFAULT_URL
    model: str = DEFAULT_MODEL
    api_key: str = DEFAULT_API_KEY
    max_tokens: int = 24576
    thinking_budget: int = 12288
    temperature: float = 0.4
    timeout_s: int = 900
    enable_thinking: bool = True
    reasoning_effort: str = "xhigh"


def extract_json(text: str) -> Any:
    """Robustly extract a JSON object or array from model output (tolerates prose/fences)."""
    text = text.strip()
    if not text:
        raise ValueError("empty response from optimizer model")
    # 1. Try fenced ```json ... ``` blocks (prefer the last one, where models put final output)
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    for block in reversed(fenced):
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue
    # 2. Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 3. Balanced outer { ... } or [ ... ] scan from the last closing brace
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        end = text.rfind(close_ch)
        while end != -1:
            depth = 0
            in_str = False
            esc = False
            start = -1
            for i in range(end, -1, -1):
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == close_ch:
                    depth += 1
                elif ch == open_ch:
                    depth -= 1
                    if depth == 0:
                        start = i
                        break
            if start != -1:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    pass
            end = text.rfind(close_ch, 0, end)
    raise ValueError(f"could not parse JSON from optimizer response (tail: {text[-300:]!r})")


class OptimizerLLM:
    def __init__(self, config: OptimizerLLMConfig | None = None):
        self.config = config or OptimizerLLMConfig()

    def chat_raw(self, system: str, user: str, *, temperature: float | None = None) -> tuple[str, dict[str, Any]]:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature if temperature is None else temperature,
        }
        if "127.0.0.1" in self.config.url or "localhost" in self.config.url:
            body["thinking_budget"] = self.config.thinking_budget
            body["chat_template_kwargs"] = {
                "enable_thinking": self.config.enable_thinking,
                "caveman": False,
                "reasoning_effort": self.config.reasoning_effort,
                "thinking_style": "draft",
            }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        req = urllib.request.Request(self.config.url, data=json.dumps(body).encode(), headers=headers)
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
            payload = json.loads(resp.read())
        elapsed = time.time() - t0
        msg = payload["choices"][0]["message"]
        content = msg.get("content") or ""
        meta = {
            "elapsed_s": round(elapsed, 2),
            "finish_reason": payload["choices"][0].get("finish_reason"),
            "usage": payload.get("usage", {}),
        }
        return content, meta

    def chat_json(self, system: str, user: str, *, retries: int = 2) -> tuple[Any, dict[str, Any]]:
        last_err: Exception | None = None
        cur_user = user
        for attempt in range(retries + 1):
            raw, meta = self.chat_raw(system, cur_user, temperature=max(0.1, self.config.temperature - 0.1 * attempt))
            try:
                parsed = extract_json(raw)
                meta["parse_attempts"] = attempt + 1
                return parsed, meta
            except ValueError as e:
                last_err = e
                cur_user = (
                    f"{user}\n\n"
                    f"IMPORTANT: Your previous reply could not be parsed as valid JSON ({e}). "
                    "Return ONLY one valid ```json ... ``` block matching the exact schema requested."
                )
        raise RuntimeError(f"OptimizerLLM failed to emit valid JSON after {retries + 1} attempts: {last_err}")
