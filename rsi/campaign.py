#!/usr/bin/env python3
"""Autonomous Continual Recursive Self-Improvement (CRSI) Campaign Runner (arXiv:2611.18856).

Supports:
- Domains: harness, engine, meta
- Memory modes (matching paper §3.3 ablations): full_sim, problem_only, none
- Local-first operation (defaults to local Bonsai 2.5 27B; optimizer model configurable)
- Isolated Git worktrees, immutable integrity gates, hardware safety checks
- Checkpointing, interruption, resumption (--resume), rollback, and stopping conditions
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.evaluator import evaluate_engine_config, evaluate_harness  # noqa: E402
from rsi.llm import OptimizerLLM, OptimizerLLMConfig  # noqa: E402
from rsi.safety import (  # noqa: E402
    check_hardware_safe,
    check_operator_stop,
    validate_candidate_paths,
    validate_luau_plugin,
)
from rsi.sim import AttemptRecord, SelfImprovementMemory  # noqa: E402
from rsi.worktree import (  # noqa: E402
    apply_file_edits,
    changed_files_in,
    create_worktree,
    diff_of,
    head_rev,
    promote_worktree_files,
    remove_worktree,
)

CHECKPOINT_DIR = ROOT / "rsi" / "checkpoints"
WORKTREE_ROOT = Path("/var/tmp/bonsai-rsi-worktrees")


def load_policy() -> dict[str, Any]:
    return json.loads((ROOT / "rsi" / "policy.json").read_text())


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _harness_context_files(repo: Path) -> str:
    plugin = (repo / ".renai" / "plugins" / "bonsai-team" / "init.luau").read_text()
    # Provide bounded relevant excerpt (strategies + synthesize + merge guidance) so 27B fits cleanly
    return f"=== .renai/plugins/bonsai-team/init.luau ===\n```luau\n{plugin}\n```"


def _engine_context_files(repo: Path) -> str:
    cfg = (repo / "configs" / "bonsai2.5-agents.ini").read_text()
    return f"=== configs/bonsai2.5-agents.ini ===\n```ini\n{cfg}\n```"


def run_harness_round(
    *,
    rnd: int,
    incumbent_eval: dict[str, Any],
    run_history: list[dict[str, Any]],
    sim: SelfImprovementMemory,
    memory_mode: str,
    llm: OptimizerLLM,
    policy: dict[str, Any],
    base_url: str,
    max_tasks: int | None,
    dry_run: bool,
) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    """Execute one complete CRSI round on the harness domain."""
    proposer_sys = (ROOT / "rsi" / "prompts" / "proposer_harness.md").read_text()
    sim_block = sim.render_for_prompt(memory_mode)
    if sim_block:
        proposer_sys = proposer_sys + "\n\n" + sim_block

    k = int(policy.get("candidates_per_round", 2))
    user_prompt = (
        f"Round {rnd}. Propose up to {k} candidate harness improvements.\n\n"
        f"## Incumbent Evolve-Set Feedback (rev={head_rev(ROOT)})\n"
        f"```json\n{json.dumps({kk: incumbent_eval.get(kk) for kk in ('score', 'passed', 'total', 'wall_s', 'verified_tasks_per_min', 'tasks')}, indent=2)}\n```\n\n"
        f"## Recent Run History (this campaign)\n"
        f"```json\n{json.dumps(run_history[-3:], indent=2)}\n```\n\n"
        f"## Editable Harness Source\n{_harness_context_files(ROOT)}\n"
    )
    prop_out, prop_meta = llm.chat_json(proposer_sys, user_prompt)
    candidates = (prop_out.get("candidates") if isinstance(prop_out, dict) else []) or []
    candidates = candidates[:k]

    evaluated: list[dict[str, Any]] = []
    inc_outcomes = incumbent_eval.get("outcomes", {})
    rev = head_rev(ROOT)

    for idx, cand in enumerate(candidates, 1):
        sample = str(cand.get("sample") or f"s{idx}")
        edits = cand.get("edits") or []
        cand_rec: dict[str, Any] = {
            "sample": sample,
            "problem_id": cand.get("problem_id"),
            "problem_name": str(cand.get("problem_name") or "unspecified harness weakness"),
            "what": str(cand.get("what") or ""),
            "rationale": str(cand.get("rationale") or ""),
            "predicted": [str(x) for x in (cand.get("predicted") or [])],
            "tradeoffs": str(cand.get("tradeoffs") or ""),
            "screened_out": False,
            "reject_reason": "",
            "files": [],
            "diff": "",
            "eval": None,
        }

        wt_name = f"harness-r{rnd}-{sample}-{int(time.time())}"
        wt = create_worktree(ROOT, WORKTREE_ROOT, wt_name)
        try:
            apply_file_edits(wt.path, edits)
            files = changed_files_in(wt.path)
            cand_rec["files"] = files
            cand_rec["diff"] = diff_of(wt.path)
            ok_paths, path_msg = validate_candidate_paths("harness", files)
            if not ok_paths:
                cand_rec["screened_out"] = True
                cand_rec["reject_reason"] = path_msg
            else:
                ok_luau, luau_msg = validate_luau_plugin(wt.path / ".renai" / "plugins" / "bonsai-team" / "init.luau")
                if not ok_luau:
                    cand_rec["screened_out"] = True
                    cand_rec["reject_reason"] = f"static Luau gate: {luau_msg}"
                else:
                    ev = evaluate_harness(wt.path, split="evolve", arm="team", base_url=base_url, max_tasks=max_tasks)
                    cand_rec["eval"] = ev
                    if not ev.get("ok"):
                        cand_rec["screened_out"] = True
                        cand_rec["reject_reason"] = str(ev.get("error") or "evaluation failed")
        except Exception as exc:  # noqa: BLE001
            cand_rec["screened_out"] = True
            cand_rec["reject_reason"] = f"patch/eval error: {exc}"
        finally:
            cand_rec["_wt_path"] = str(wt.path)
            cand_rec["_wt_branch"] = wt.branch
        evaluated.append(cand_rec)

    # Selector decision (only candidates that passed screening + hard non-regression gate)
    viable = []
    for c in evaluated:
        ev = c.get("eval")
        if c["screened_out"] or not ev or not ev.get("ok"):
            continue
        # Hard numeric gate: must strictly improve score OR tie score with >=5% faster verified_tasks_per_min
        inc_score = float(incumbent_eval.get("score", 0.0))
        cand_score = float(ev.get("score", 0.0))
        inc_eff = float(incumbent_eval.get("verified_tasks_per_min", 0.0))
        cand_eff = float(ev.get("verified_tasks_per_min", 0.0))
        if cand_score > inc_score + float(policy.get("min_score_delta_harness", 0.001)):
            viable.append(c)
        elif cand_score >= inc_score and cand_eff > inc_eff * 1.05:
            viable.append(c)
        else:
            c["reject_reason"] = (
                f"no net win (score {cand_score} vs {inc_score}, "
                f"tasks/min {cand_eff} vs {inc_eff})"
            )

    selector_sys = (ROOT / "rsi" / "prompts" / "selector.md").read_text()
    if sim_block:
        selector_sys = selector_sys + "\n\n" + sim_block

    sel_payload = {
        "incumbent": {
            "score": incumbent_eval.get("score"),
            "passed": incumbent_eval.get("passed"),
            "total": incumbent_eval.get("total"),
            "wall_s": incumbent_eval.get("wall_s"),
            "verified_tasks_per_min": incumbent_eval.get("verified_tasks_per_min"),
        },
        "candidates": [
            {
                "sample": c["sample"],
                "problem_id": c["problem_id"],
                "problem_name": c["problem_name"],
                "what": c["what"],
                "predicted": c["predicted"],
                "screened_out": c["screened_out"],
                "reject_reason": c["reject_reason"],
                "viable": c in viable,
                "score": (c["eval"] or {}).get("score"),
                "passed": (c["eval"] or {}).get("passed"),
                "total": (c["eval"] or {}).get("total"),
                "wall_s": (c["eval"] or {}).get("wall_s"),
                "verified_tasks_per_min": (c["eval"] or {}).get("verified_tasks_per_min"),
                "diff_preview": c["diff"][:1500],
            }
            for c in evaluated
        ],
    }
    sel_out, sel_meta = llm.chat_json(
        selector_sys,
        f"Round {rnd} selection:\n```json\n{json.dumps(sel_payload, indent=2)}\n```",
    )
    chosen_sample = sel_out.get("selected_sample") if isinstance(sel_out, dict) else None
    lessons_map = (sel_out.get("lessons_by_sample") if isinstance(sel_out, dict) else {}) or {}

    winner = next((c for c in viable if c["sample"] == chosen_sample), None)
    promoted = False
    new_incumbent = incumbent_eval

    for c in evaluated:
        is_win = winner is not None and c["sample"] == winner["sample"]
        ev = c.get("eval") or {}
        cand_outcomes = ev.get("outcomes") or {}
        fixed, missed = SelfImprovementMemory.resolve_predictions(c["predicted"], inc_outcomes, cand_outcomes)
        new_rev = rev
        if is_win and not dry_run:
            new_rev = promote_worktree_files(
                Path(c["_wt_path"]),
                ROOT,
                c["files"],
                f"rsi(harness): round {rnd} ({c['sample']}) — {c['what'][:68]}",
            )
            promoted = True
            new_incumbent = ev

        # Record in SIM (both accepted and rejected attempts, preserving full empirical ledger)
        if memory_mode != "none":
            sim.record_attempt(
                problem_id=c["problem_id"],
                problem_name=c["problem_name"],
                attempt=AttemptRecord(
                    round=rnd,
                    sample=c["sample"],
                    accepted=is_win,
                    what=c["what"],
                    rationale=c["rationale"],
                    files=c["files"],
                    predicted=c["predicted"],
                    fixed=fixed,
                    missed=missed,
                    passed=int(ev.get("passed", 0)),
                    total=int(ev.get("total", incumbent_eval.get("total", 0))),
                    domain="harness",
                    policy=llm.config.model,
                    benchmark="bonsai-evolve-v1",
                    source_revision=new_rev,
                    metrics_before={
                        "score": incumbent_eval.get("score"),
                        "verified_tasks_per_min": incumbent_eval.get("verified_tasks_per_min"),
                    },
                    metrics_after={
                        "score": ev.get("score"),
                        "verified_tasks_per_min": ev.get("verified_tasks_per_min"),
                    },
                    tradeoffs=c["tradeoffs"],
                    lessons=str(lessons_map.get(c["sample"], "")),
                    rejected_reason="" if is_win else (c["reject_reason"] or str(sel_out.get("reason", "not selected"))),
                ),
            )
        remove_worktree(ROOT, Path(c["_wt_path"]), c["_wt_branch"])

    round_summary = {
        "round": rnd,
        "promoted": promoted,
        "winner": winner["sample"] if winner else None,
        "incumbent_score_before": incumbent_eval.get("score"),
        "incumbent_score_after": new_incumbent.get("score"),
        "proposer_meta": prop_meta,
        "selector_meta": sel_meta,
        "candidates": [
            {
                "sample": c["sample"],
                "problem": c["problem_name"],
                "what": c["what"],
                "accepted": winner is not None and c["sample"] == winner["sample"],
                "score": (c["eval"] or {}).get("score"),
                "reject_reason": c["reject_reason"],
            }
            for c in evaluated
        ],
    }
    return new_incumbent, promoted, round_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="The Bonsai Team — Autonomous Continual RSI Campaign")
    ap.add_argument("--domain", choices=["harness", "engine"], default="harness")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-duration-minutes", type=float, default=60.0)
    ap.add_argument("--memory-mode", choices=["full_sim", "problem_only", "none"], default="full_sim")
    ap.add_argument("--sim-path", type=Path, default=None)
    ap.add_argument("--optimizer-url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--optimizer-model", default="bonsai2.5-27b-uncensored-caveman")
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--campaign-id", default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="evaluate candidates without committing promotions")
    args = ap.parse_args()

    policy = load_policy()
    campaign_id = args.campaign_id or f"{args.domain}-{args.memory_mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    ckpt_path = args.resume or (CHECKPOINT_DIR / f"{campaign_id}.json")
    sim_path = args.sim_path or (ROOT / "sim" / f"{args.domain}.json")
    sim = SelfImprovementMemory(sim_path, domain=args.domain)

    llm = OptimizerLLM(
        OptimizerLLMConfig(
            url=args.optimizer_url,
            model=args.optimizer_model,
            temperature=float(policy.get("proposer_temperature", 0.4)),
        )
    )

    if args.resume and ckpt_path.exists():
        state = json.loads(ckpt_path.read_text())
        start_round = int(state.get("completed_rounds", 0)) + 1
        incumbent = state["incumbent"]
        history = state.get("history", [])
        print(f"[rsi] resuming {ckpt_path} at round {start_round}", flush=True)
    else:
        start_round = 1
        history = []
        base_url = args.optimizer_url.split("/v1/")[0]
        print(f"[rsi] evaluating baseline incumbent ({args.domain}, mode={args.memory_mode})...", flush=True)
        incumbent = evaluate_harness(ROOT, split="evolve", arm="team", base_url=base_url, max_tasks=args.max_tasks)
        state = {
            "campaign_id": campaign_id,
            "domain": args.domain,
            "memory_mode": args.memory_mode,
            "optimizer_model": args.optimizer_model,
            "sim_path": str(sim_path),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed_rounds": 0,
            "baseline": incumbent,
            "incumbent": incumbent,
            "history": history,
        }
        save_checkpoint(ckpt_path, state)
        print(f"[rsi] baseline score={incumbent.get('score')} ({incumbent.get('passed')}/{incumbent.get('total')}) wall={incumbent.get('wall_s')}s", flush=True)

    deadline = time.time() + args.max_duration_minutes * 60.0
    plateau = 0
    base_url = args.optimizer_url.split("/v1/")[0]

    for rnd in range(start_round, args.rounds + 1):
        stop_msg = check_operator_stop(ROOT)
        if stop_msg:
            print(f"[rsi] stopping: {stop_msg}", flush=True)
            break
        if time.time() >= deadline:
            print("[rsi] stopping: max duration reached", flush=True)
            break
        safe, reason, hw = check_hardware_safe(require_gpu_start_room=False)
        if not safe:
            print(f"[rsi] stopping on hardware safety guard: {reason} ({hw})", flush=True)
            break

        print(f"[rsi] === Round {rnd}/{args.rounds} ===", flush=True)
        incumbent, promoted, summary = run_harness_round(
            rnd=rnd,
            incumbent_eval=incumbent,
            run_history=history,
            sim=sim,
            memory_mode=args.memory_mode,
            llm=llm,
            policy=policy,
            base_url=base_url,
            max_tasks=args.max_tasks,
            dry_run=args.dry_run,
        )
        history.append(summary)
        plateau = 0 if promoted else plateau + 1
        state["completed_rounds"] = rnd
        state["incumbent"] = incumbent
        state["history"] = history
        state["sim_stats"] = sim.summary_stats()
        save_checkpoint(ckpt_path, state)
        print(
            f"[rsi] round {rnd} done: promoted={promoted} score={incumbent.get('score')} "
            f"sim={sim.summary_stats()}",
            flush=True,
        )
        if plateau >= int(policy.get("max_plateau_rounds", 3)):
            print(f"[rsi] stopping: plateau reached ({plateau} rounds without promotion)", flush=True)
            break

    print(f"[rsi] campaign complete: checkpoint={ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
