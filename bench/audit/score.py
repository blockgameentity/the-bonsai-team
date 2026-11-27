#!/usr/bin/env python3
"""Score a candidate inventory.py against the hidden tests.

  python3 bench/audit/score.py CANDIDATE.py [--repeat N]

Copies the candidate into a fresh temp dir as inventory.py next to the hidden tests and runs
pytest there (a hung candidate is killed after 180 s). A planted bug counts as fixed when every
test of that bug passes; regressions count passing test_reg_* tests. With --repeat N the suite
runs N times and a test passes only if it passed every time (catches flaky race fixes).
Prints one JSON object.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
HIDDEN = HERE / "hidden" / "test_inventory.py"


def run_once(candidate: Path) -> dict[str, bool]:
    with tempfile.TemporaryDirectory(prefix="audit-score-") as d:
        d = Path(d)
        shutil.copy(candidate, d / "inventory.py")
        shutil.copy(HIDDEN, d / "test_inventory.py")
        xml = d / "junit.xml"
        try:
            subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            f"--junitxml={xml}", "test_inventory.py"],
                           cwd=d, capture_output=True, text=True, timeout=180,
                           env={"PATH": "/run/current-system/sw/bin", "PYTHONPATH": str(d),
                                "HOME": str(d)})
        except subprocess.TimeoutExpired:
            return {}
        if not xml.exists():
            return {}
        out = {}
        for case in ET.parse(xml).getroot().iter("testcase"):
            failed = any(child.tag in ("failure", "error") for child in case)
            skipped = any(child.tag == "skipped" for child in case)
            out[case.get("name")] = not failed and not skipped
        return out


def main():
    candidate = Path(sys.argv[1]).resolve()
    repeat = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 1
    names = re.findall(r"^def (test_\w+)\(", HIDDEN.read_text(), re.M)
    passes = {n: True for n in names}
    collected = True
    for _ in range(repeat):
        res = run_once(candidate)
        if not res:
            collected = False
        for n in names:
            passes[n] = passes[n] and res.get(n, False)
    bugs = sorted({m.group(1) for n in names if (m := re.match(r"test_(bug\d\d)_", n))})
    fixed = [b for b in bugs if all(passes[n] for n in names if n.startswith(f"test_{b}_"))]
    regs = [n for n in names if n.startswith("test_reg_")]
    print(json.dumps({
        "candidate": str(candidate), "collected": collected, "repeat": repeat,
        "bugs_fixed": len(fixed), "bugs_total": len(bugs), "fixed": fixed,
        "not_fixed": [b for b in bugs if b not in fixed],
        "regressions_passed": sum(passes[n] for n in regs), "regressions_total": len(regs),
        "regressions_failed": [n for n in regs if not passes[n]],
        "tests": passes,
    }))


if __name__ == "__main__":
    main()
