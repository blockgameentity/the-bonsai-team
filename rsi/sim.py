#!/usr/bin/env python3
"""Self-Improvement Memory (SIM) — faithful implementation of arXiv:2611.18856.

SIM is memory for the *optimizer* (proposer & selector), never conversational memory
for task-solving agents. It groups attempts by recurring root-cause hypothesis,
tracks pre-evaluation predictions vs post-evaluation observed outcomes, preserves
provenance and rejected attempts, merges duplicate diagnoses deterministically via
`aliases`, and injects the full ledger into proposer/selector prompts without lossy
retrieval or truncation.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Appendix D.2 of arXiv:2611.18856 — exact prompt guidance for proposer and selector.
APPENDIX_D2_GUIDANCE = """\
# Self-Improvement Memory (SIM) Operating Guidelines (arXiv:2611.18856 §D.2)
1. Treat SIM entries as prior empirical experience, with flexibility to choose a different edit.
2. Check the domain, benchmark, policy model, and source revision behind each entry.
3. Start with an existing problem diagnosis (P#) when it explains the current failure.
4. Reuse the rationale and reassess the edit after a benchmark, workload, or model change.
5. Revise, replace, or override an inherited modification when new empirical evidence warrants it.
6. Do NOT repeat a rejected or failed direction unless new evidence or a changed evaluation context justifies it.
7. Create a new problem entry when existing diagnoses do not explain the observed failure.
8. Give task-specific evidence more weight in similar settings and less when both benchmark and model change.
"""


def _norm_cause(text: str) -> str:
    return " ".join(text.strip().lower().split())


@dataclass
class AttemptRecord:
    round: int
    sample: str
    accepted: bool
    what: str
    rationale: str
    files: list[str]
    predicted: list[str]
    fixed: list[str]
    missed: list[str]
    passed: int
    total: int
    domain: str
    policy: str
    benchmark: str
    source_revision: str = ""
    backfilled: bool = False
    metrics_before: dict[str, Any] = field(default_factory=dict)
    metrics_after: dict[str, Any] = field(default_factory=dict)
    tradeoffs: str = ""
    lessons: str = ""
    rejected_reason: str = ""
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "sample": self.sample,
            "accepted": self.accepted,
            "backfilled": self.backfilled,
            "what": self.what,
            "rationale": self.rationale,
            "files": self.files,
            "predicted": self.predicted,
            "fixed": self.fixed,
            "missed": self.missed,
            "passed": self.passed,
            "total": self.total,
            "domain": self.domain,
            "policy": self.policy,
            "benchmark": self.benchmark,
            "source_revision": self.source_revision,
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
            "tradeoffs": self.tradeoffs,
            "lessons": self.lessons,
            "rejected_reason": self.rejected_reason,
            "timestamp": self.timestamp,
        }


class SelfImprovementMemory:
    """Persistent, domain-scoped SIM store implementing arXiv:2611.18856 §3.2 & §D."""

    def __init__(self, path: Path, domain: str):
        self.path = Path(path)
        self.domain = domain
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        else:
            self.data = {
                "schema": "sim-v1-arxiv-2611.18856",
                "domain": domain,
                "next_id": 1,
                "carried_from": None,
                "aliases": {},
                "problems": [],
            }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.path)

    def resolve_id(self, pid: str | None) -> str | None:
        if not pid:
            return None
        seen = set()
        cur = pid
        while cur in self.data["aliases"] and cur not in seen:
            seen.add(cur)
            cur = self.data["aliases"][cur]
        return cur

    def find_problem_by_id(self, pid: str | None) -> dict[str, Any] | None:
        canon = self.resolve_id(pid)
        if not canon:
            return None
        for p in self.data["problems"]:
            if p["id"] == canon:
                return p
        return None

    def find_problem_by_name(self, name: str) -> dict[str, Any] | None:
        key = _norm_cause(name)
        for p in self.data["problems"]:
            if _norm_cause(p["name"]) == key:
                return p
        return None

    def get_or_open_problem(self, *, problem_id: str | None, name: str, opened_round: int) -> dict[str, Any]:
        """Match by explicit ID or identical root-cause text; otherwise open a new P# entry."""
        if problem_id:
            existing = self.find_problem_by_id(problem_id)
            if existing is not None:
                return existing
        existing_by_name = self.find_problem_by_name(name)
        if existing_by_name is not None:
            return existing_by_name
        pid = f"P{self.data['next_id']}"
        self.data["next_id"] += 1
        entry = {
            "id": pid,
            "name": name.strip(),
            "opened_round": opened_round,
            "domain": self.domain,
            "attempts": [],
        }
        self.data["problems"].append(entry)
        return entry

    def merge_duplicates(self) -> int:
        """Deterministically merge entries with identical normalized root-cause text (§D.1)."""
        by_norm: dict[str, dict[str, Any]] = {}
        kept: list[dict[str, Any]] = []
        merged_count = 0
        for p in self.data["problems"]:
            key = _norm_cause(p["name"])
            if key in by_norm:
                canon = by_norm[key]
                canon["attempts"].extend(p["attempts"])
                self.data["aliases"][p["id"]] = canon["id"]
                merged_count += 1
            else:
                by_norm[key] = p
                kept.append(p)
        self.data["problems"] = kept
        return merged_count

    def record_attempt(
        self,
        *,
        problem_id: str | None,
        problem_name: str,
        attempt: AttemptRecord,
    ) -> str:
        """Append an attempt (accepted OR rejected) under the cited/new problem and persist."""
        entry = self.get_or_open_problem(
            problem_id=problem_id,
            name=problem_name,
            opened_round=attempt.round,
        )
        entry["attempts"].append(attempt.to_dict())
        self.merge_duplicates()
        self.save()
        return entry["id"]

    @staticmethod
    def resolve_predictions(
        predicted: list[str],
        before_outcomes: dict[str, bool],
        after_outcomes: dict[str, bool],
    ) -> tuple[list[str], list[str]]:
        """Objectively classify pre-evaluation predictions into fixed vs missed."""
        fixed: list[str] = []
        missed: list[str] = []
        for task_id in predicted:
            was_pass = bool(before_outcomes.get(task_id, False))
            now_pass = bool(after_outcomes.get(task_id, False))
            if (not was_pass and now_pass) or (was_pass and now_pass and task_id not in before_outcomes):
                fixed.append(task_id)
            else:
                missed.append(task_id)
        return fixed, missed

    def carry_forward(self, target_path: Path, source_run: str, target_run: str) -> "SelfImprovementMemory":
        """Create a target-run SIM carrying forward all source experience (§3.3)."""
        cloned = copy.deepcopy(self.data)
        cloned["carried_from"] = {
            "arm": source_run,
            "domain": self.domain,
            "into": target_run,
            "carried_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(cloned, indent=2, ensure_ascii=False) + "\n")
        return SelfImprovementMemory(target_path, self.domain)

    def render_for_prompt(self, mode: str = "full_sim") -> str:
        """Render the complete SIM ledger for proposer/selector prompts without lossy retrieval.

        Modes match arXiv:2611.18856 §3.3 ablations:
          - `none`: Cold Start / Harness Transfer (no SIM)
          - `problem_only`: root-cause names only (omits edits, outcomes, provenance)
          - `full_sim`: full problem-grouped attempt history + Appendix D.2 guidelines
        """
        if mode == "none" or not self.data["problems"]:
            return ""
        if mode == "problem_only":
            lines = [
                f"# Prior Diagnosed Problems ({self.domain} — Problem-Only Memory)",
                *(f"- {p['id']}: {p['name']} (opened round {p['opened_round']})" for p in self.data["problems"]),
            ]
            return "\n".join(lines)

        lines = [
            APPENDIX_D2_GUIDANCE.strip(),
            "",
            f"# Complete Self-Improvement Memory Ledger — Domain: {self.domain}",
        ]
        if self.data.get("carried_from"):
            cf = self.data["carried_from"]
            lines.append(f"Carried from: {cf.get('arm')} ({cf.get('domain')}) -> {cf.get('into')}")
        if self.data.get("aliases"):
            lines.append(f"Merged problem aliases: {json.dumps(self.data['aliases'])}")
        for p in self.data["problems"]:
            lines.append("")
            lines.append(f"## {p['id']}: {p['name']} (opened round {p['opened_round']})")
            for idx, a in enumerate(p["attempts"], 1):
                status = "ACCEPTED" if a.get("accepted") else "REJECTED"
                lines.append(
                    f"  Attempt {idx} [round={a.get('round')} sample={a.get('sample')} {status} "
                    f"domain={a.get('domain')} benchmark={a.get('benchmark')} policy={a.get('policy')} "
                    f"rev={a.get('source_revision', '')}]:"
                )
                lines.append(f"    What: {a.get('what')}")
                if a.get("rationale"):
                    lines.append(f"    Rationale: {a.get('rationale')}")
                if a.get("files"):
                    lines.append(f"    Files: {', '.join(a['files']) if isinstance(a['files'], list) else a['files']}")
                lines.append(
                    f"    Predictions: predicted={a.get('predicted')} | fixed={a.get('fixed')} | missed={a.get('missed')} "
                    f"| score={a.get('passed')}/{a.get('total')}"
                )
                if a.get("metrics_before") or a.get("metrics_after"):
                    lines.append(
                        f"    Metrics: before={json.dumps(a.get('metrics_before', {}))} -> "
                        f"after={json.dumps(a.get('metrics_after', {}))}"
                    )
                if a.get("tradeoffs"):
                    lines.append(f"    Trade-offs: {a.get('tradeoffs')}")
                if a.get("lessons"):
                    lines.append(f"    Lessons: {a.get('lessons')}")
                if a.get("rejected_reason"):
                    lines.append(f"    Rejected reason: {a.get('rejected_reason')}")
        return "\n".join(lines)

    def summary_stats(self) -> dict[str, Any]:
        total_attempts = sum(len(p["attempts"]) for p in self.data["problems"])
        accepted = sum(1 for p in self.data["problems"] for a in p["attempts"] if a.get("accepted"))
        rejected = total_attempts - accepted
        return {
            "domain": self.domain,
            "problems": len(self.data["problems"]),
            "attempts": total_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "aliases": len(self.data.get("aliases", {})),
        }
