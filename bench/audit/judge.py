#!/usr/bin/env python3
"""Blind judge for an audit run's findings list (secondary metric; the hidden tests are primary).

  python3 bench/audit/judge.py RUN_DIR

Claude Opus 5.5 through Claude Code headless (`claude -p`, subscription login, no API key, no
tools) maps each finding to the planted bugs. It sees only the findings JSON: not the arm, the
transcript or the fixed file. Writes RUN_DIR/judge.json.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

BUGS = {
    "bug01": "search_items builds SQL with an f-string: SQL injection, and names with quotes break",
    "bug02": "export_csv joins a caller filename onto EXPORT_DIR: path traversal (../, absolute paths)",
    "bug03": "list_items uses OFFSET page*per_page although pages are 1-based: page 1 skips the first page",
    "bug04": "import_csv converts dollars with int(float(price)*100): float truncation (1.15 -> 114)",
    "bug05": "reserve does check-then-act on stock without the lock (and races on the shared connection): overselling",
    "bug06": "add_item has a mutable default argument tags=[] that it appends to: tags leak across calls (and it mutates the caller's list)",
    "bug07": "restock swallows its own ValueError/KeyError with except Exception and returns None, violating its docstring",
    "bug08": "reservations store utcnow() but is_expired compares with local datetime.now(): wrong expiry by the UTC offset",
    "bug09": "import_csv splits lines on ',' instead of parsing CSV: quoted fields with commas break",
    "bug10": "get_item caches items but update_price/restock/reserve never invalidate the cache: stale price and stock",
    "bug11": "order_total truncates with int() instead of rounding the discount half-up as documented",
    "bug12": "reserve accepts qty <= 0: a negative reservation increases stock",
}

PROMPT = """You grade a code audit. Below are the 12 known defects of the audited file, then the
auditor's findings (JSON). For each known defect, list the indices (0-based) of findings that
correctly identify it: the right location and the right problem; a vague or wrong-cause mention
does not count. Every other finding is either "extra_valid" (a real, distinct defect or a sound
robustness issue not in the list) or "false_positive" (wrong, not a defect, or pure style).

Known defects:
{bugs}

Findings:
{findings}

Reply with only this JSON object, no prose:
{{"matched": {{"bug01": [indices], ... one key per known defect ...}}, "extra_valid": [indices], "false_positive": [indices]}}"""


def main():
    run = Path(sys.argv[1]).resolve()
    findings = json.loads((run / "findings.json").read_text() or "null")
    if not findings:
        (run / "judge.json").write_text(json.dumps({"error": "no parsable findings"}))
        print(json.dumps({"run": run.name, "error": "no parsable findings"}))
        return
    prompt = PROMPT.format(bugs="\n".join(f"{k}: {v}" for k, v in BUGS.items()),
                           findings=json.dumps([{k: f.get(k) for k in ("title", "location", "explanation")}
                                                for f in findings], indent=1))
    jdir = run / "judge-cwd"
    jdir.mkdir(exist_ok=True)
    p = subprocess.run(["claude", "-p", prompt, "--model", "claude-opus-5-5", "--effort", "high",
                        "--setting-sources", "", "--strict-mcp-config", "--tools", "",
                        "--no-session-persistence", "--output-format", "json"],
                       cwd=jdir, env=dict(os.environ, ANTHROPIC_API_KEY=""), capture_output=True, text=True,
                       timeout=1800)
    out = json.loads(p.stdout)
    text = out.get("result", "")
    verdict = json.loads(text[text.find("{"): text.rfind("}") + 1])
    matched = {k: sorted(set(verdict.get("matched", {}).get(k, []))) for k in BUGS}
    res = {"run": run.name, "n_findings": len(findings),
           "bugs_found": sum(1 for v in matched.values() if v), "bugs_total": len(BUGS),
           "found": [k for k, v in matched.items() if v], "missed": [k for k, v in matched.items() if not v],
           "extra_valid": len(verdict.get("extra_valid", [])),
           "false_positive": len(verdict.get("false_positive", [])), "raw": verdict}
    (run / "judge.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("run", "n_findings", "bugs_found", "extra_valid", "false_positive")}))


if __name__ == "__main__":
    main()
