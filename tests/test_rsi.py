#!/usr/bin/env python3
"""Unit tests for SIM (arXiv:2611.18856), integrity boundaries, JSON extraction, and Luau plugin."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.evaluator import check_luau_plugin_static, verify_answer  # noqa: E402
from rsi.llm import extract_json  # noqa: E402
from rsi.safety import validate_candidate_paths  # noqa: E402
from rsi.sim import AttemptRecord, SelfImprovementMemory  # noqa: E402
from rsi.worktree import apply_file_edits  # noqa: E402


class TestSIM(unittest.TestCase):
    def test_problem_grouping_aliases_and_carry_forward(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "harness.json"
            sim = SelfImprovementMemory(p, domain="harness")
            pid1 = sim.record_attempt(
                problem_id=None,
                problem_name="Premature completion without verification",
                attempt=AttemptRecord(
                    round=1, sample="s1", accepted=True,
                    what="Add verify gate", rationale="Prevent untested sign-off",
                    files=[".renai/plugins/bonsai-team/init.luau"],
                    predicted=["t1", "t2"], fixed=["t1"], missed=["t2"],
                    passed=4, total=6, domain="harness", policy="bonsai-27b", benchmark="evolve-v1",
                ),
            )
            self.assertEqual(pid1, "P1")
            # Duplicate root cause with different casing/spacing merges into P1
            pid2 = sim.record_attempt(
                problem_id=None,
                problem_name="  premature   completion without verification ",
                attempt=AttemptRecord(
                    round=2, sample="s2", accepted=False,
                    what="Tighter regex", rationale="Catch syntax errors",
                    files=[".renai/plugins/bonsai-team/init.luau"],
                    predicted=["t2"], fixed=[], missed=["t2"],
                    passed=4, total=6, domain="harness", policy="bonsai-27b", benchmark="evolve-v1",
                    rejected_reason="no net gain",
                ),
            )
            self.assertEqual(pid2, "P1")
            self.assertEqual(len(sim.data["problems"]), 1)
            self.assertEqual(len(sim.data["problems"][0]["attempts"]), 2)

            # Prompt rendering modes match arXiv:2611.18856 §3.3
            self.assertEqual(sim.render_for_prompt("none"), "")
            po = sim.render_for_prompt("problem_only")
            self.assertIn("P1", po)
            self.assertNotIn("Tighter regex", po)
            full = sim.render_for_prompt("full_sim")
            self.assertIn("Appendix D.2", full.replace("§D.2", "Appendix D.2"))
            self.assertIn("REJECTED", full)
            self.assertIn("ACCEPTED", full)

            # Carry forward preserves history and records provenance
            p2 = Path(td) / "target.json"
            sim2 = sim.carry_forward(p2, source_run="src-run", target_run="tgt-run")
            self.assertEqual(sim2.data["carried_from"]["arm"], "src-run")
            self.assertEqual(len(sim2.data["problems"][0]["attempts"]), 2)

    def test_prediction_resolution(self):
        fixed, missed = SelfImprovementMemory.resolve_predictions(
            ["a", "b", "c"],
            {"a": False, "b": False, "c": True},
            {"a": True, "b": False, "c": True},
        )
        self.assertEqual(fixed, ["a"])
        self.assertEqual(missed, ["b", "c"])


class TestSafetyAndIntegrity(unittest.TestCase):
    def test_immutable_paths_rejected(self):
        ok, msg = validate_candidate_paths("harness", ["rsi/evaluator.py"])
        self.assertFalse(ok)
        self.assertIn("immutable", msg)

        ok, msg = validate_candidate_paths("harness", ["bench/audit/hidden/test_inventory.py"])
        self.assertFalse(ok)

        ok, msg = validate_candidate_paths("harness", ["scripts/guarded-serve.py"])
        self.assertFalse(ok)

        ok, msg = validate_candidate_paths("harness", ["bench/eval/heldout/tasks.json"])
        self.assertFalse(ok)

    def test_domain_allowlist(self):
        ok, _ = validate_candidate_paths("harness", [".renai/plugins/bonsai-team/init.luau"])
        self.assertTrue(ok)
        ok, msg = validate_candidate_paths("harness", ["src/ops/linear/t2/t2_a8.cu"])
        self.assertFalse(ok)
        self.assertIn("domain boundary", msg)
        ok, _ = validate_candidate_paths("meta", ["rsi/prompts/proposer_harness.md"])
        self.assertTrue(ok)
        ok, _ = validate_candidate_paths("meta", ["rsi/safety.py"])
        self.assertFalse(ok)


class TestPluginAndUtils(unittest.TestCase):
    def test_luau_plugin_static(self):
        ok, msg = check_luau_plugin_static(ROOT / ".renai" / "plugins" / "bonsai-team" / "init.luau")
        self.assertTrue(ok, msg)

    def test_dot_directory_survives_an_allowlist_check(self):
        # The plugin lives in Renai's project plugin root, `.renai/plugins`. A path
        # normalizer that strips `.`/`/` characters (rather than one `./` prefix) turns
        # that into `renai/plugins/...`, which the harness allowlist does not name.
        for spelling in (
            ".renai/plugins/bonsai-team/init.luau",
            "./.renai/plugins/bonsai-team/init.luau",
        ):
            ok, msg = validate_candidate_paths("harness", [spelling])
            self.assertTrue(ok, f"{spelling}: {msg}")

    def test_an_edit_lands_in_the_dot_directory_it_names(self):
        # Same normalization on the write path: mis-stripping would create a stray
        # `renai/plugins/bonsai-team/` beside the real one and edit a file nobody loads.
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            target = wt / ".renai" / "plugins" / "bonsai-team" / "init.luau"
            target.parent.mkdir(parents=True)
            target.write_text("local DEFAULT_BEST_OF = 1\n")
            apply_file_edits(
                wt,
                [
                    {
                        "path": ".renai/plugins/bonsai-team/init.luau",
                        "old": "local DEFAULT_BEST_OF = 1",
                        "new": "local DEFAULT_BEST_OF = 2",
                    }
                ],
            )
            self.assertIn("DEFAULT_BEST_OF = 2", target.read_text())
            self.assertFalse((wt / "renai").exists(), "no stray non-dot twin")

    def test_extract_json(self):
        raw = 'Some reasoning\n```json\n{"a": 1, "b": [2, 3]}\n```\nDone.'
        self.assertEqual(extract_json(raw), {"a": 1, "b": [2, 3]})
        raw2 = 'Prefix {"selected_sample": "s1", "reason": "ok"} trailing'
        self.assertEqual(extract_json(raw2)["selected_sample"], "s1")

    def test_verify_answer(self):
        ok, got = verify_answer("Step 1...\nANSWER: 3,389\n", {"type": "exact_int", "expected": 3389})
        self.assertTrue(ok)
        self.assertEqual(got, 3389)


if __name__ == "__main__":
    unittest.main()
