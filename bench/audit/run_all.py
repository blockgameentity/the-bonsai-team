#!/usr/bin/env python3
"""Run the whole audit benchmark against one ninfer-serve started under the VRAM guard.

  python3 bench/audit/run_all.py --config CONFIG [--reps 2] [--arms opus,bonsai,solo]

Arms interleave per repetition (opus, bonsai, solo, opus, ...) so drift in the machine's state
hits all of them alike. Each run is scored by the hidden tests (5 repeats, so a flaky race fix
does not count) and by the blind judge. Summary: bench/results/audit.json.
"""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "bench" / "audit"
PY_TEST = "/nix/store/m28yivqm26pgl1mnlnc7cdyghysihvk8-python3-3.14.10-env/bin/python3"
PY = "/nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin/python3"


def load_harness():
    spec = importlib.util.spec_from_file_location("harness", ROOT / "bench" / "harness.py")
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    return h


def main():
    a = sys.argv
    config = a[a.index("--config") + 1]
    reps = int(a[a.index("--reps") + 1]) if "--reps" in a else 2
    arms = (a[a.index("--arms") + 1] if "--arms" in a else "opus,bonsai,solo").split(",")
    h = load_harness()
    binary = subprocess.run(["nix", "path-info", "./nix#default"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip() + "/bin/ninfer-serve"
    srv = h.Server(binary, config, "audit", [])
    summary = {"config": config, "reps": reps, "arms": arms, "runs": [], "started": time.strftime("%F %T")}
    try:
        srv.wait_ready()
        for rep in range(1, reps + 1):
            for arm in arms:
                print(f"== {arm} rep {rep}", flush=True)
                p = subprocess.run([PY, "-I", str(AUDIT / "orchestra.py"), "run", "--arm", arm, "--rep", str(rep)],
                                   cwd=ROOT, capture_output=True, text=True)
                run_dir = AUDIT / "runs" / f"{arm}-{rep}"
                entry = {"arm": arm, "rep": rep, "orchestra_rc": p.returncode,
                         "orchestra": p.stdout.strip().splitlines()[-1:] or [], "stderr": p.stderr[-2000:]}
                if (run_dir / "inventory.py").exists():
                    s = subprocess.run([PY_TEST, "-I", str(AUDIT / "score.py"), str(run_dir / "inventory.py"),
                                        "--repeat", "5"], capture_output=True, text=True)
                    entry["score"] = json.loads(s.stdout) if s.returncode == 0 and s.stdout else {"error": s.stderr[-1000:]}
                else:
                    entry["score"] = {"error": "no fixed file in the final answer"}
                j = subprocess.run([PY, "-I", str(AUDIT / "judge.py"), str(run_dir)], capture_output=True, text=True)
                entry["judge"] = json.loads((run_dir / "judge.json").read_text()) if (run_dir / "judge.json").exists() \
                    else {"error": j.stderr[-1000:]}
                entry["meta"] = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else None
                summary["runs"].append(entry)
                sc, jd = entry["score"], entry["judge"]
                print(f"   tests: {sc.get('bugs_fixed')}/{sc.get('bugs_total')} bugs fixed, "
                      f"{sc.get('regressions_passed')}/{sc.get('regressions_total')} regressions | "
                      f"judge: {jd.get('bugs_found')}/12 found, {jd.get('false_positive')} false positives", flush=True)
                (ROOT / "bench" / "results" / "audit.json").write_text(json.dumps(summary, indent=1, default=str))
    finally:
        srv.stop()
        summary["vram_guard"] = {"min_free_mib": srv.guard.min_seen, "tripped": srv.guard.tripped}
        (ROOT / "bench" / "results" / "audit.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
