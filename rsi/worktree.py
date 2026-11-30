#!/usr/bin/env python3
"""Isolated Git worktree management for safe CRSI candidate evaluation & rollback."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rsi.safety import repo_relative


@dataclass
class CandidateWorktree:
    repo: Path
    path: Path
    branch: str
    base_rev: str


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def head_rev(repo: Path) -> str:
    return git(repo, "rev-parse", "--short=12", "HEAD").stdout.strip()


def create_worktree(repo: Path, work_root: Path, name: str, base_ref: str = "HEAD") -> CandidateWorktree:
    work_root.mkdir(parents=True, exist_ok=True)
    wt_path = work_root / name
    branch = f"rsi-cand/{name}"
    if wt_path.exists():
        remove_worktree(repo, wt_path, branch)
    base_rev = git(repo, "rev-parse", base_ref).stdout.strip()
    git(repo, "worktree", "add", "-b", branch, str(wt_path), base_rev)
    return CandidateWorktree(repo=repo, path=wt_path, branch=branch, base_rev=base_rev)


def changed_files_in(wt: Path) -> list[str]:
    out = git(wt, "status", "--porcelain").stdout
    files: list[str] = []
    for line in out.splitlines():
        if len(line) >= 4:
            path = line[3:].strip()
            if " -> " in path:
                path = path.split(" -> ", 1)[1]
            files.append(path)
    return sorted(set(files))


def diff_of(wt: Path) -> str:
    return git(wt, "diff", "HEAD").stdout


def remove_worktree(repo: Path, wt_path: Path, branch: str | None = None) -> None:
    git(repo, "worktree", "remove", "--force", str(wt_path), check=False)
    if wt_path.exists():
        shutil.rmtree(wt_path, ignore_errors=True)
    git(repo, "worktree", "prune", check=False)
    if branch:
        git(repo, "branch", "-D", branch, check=False)


def apply_file_edits(wt_path: Path, edits: list[dict]) -> list[str]:
    """Apply structured search/replace or full-file edits inside an isolated worktree."""
    touched: list[str] = []
    for edit in edits:
        rel = repo_relative(edit["path"])
        target_path = wt_path / rel
        mode = edit.get("mode", "replace")
        if mode == "write":
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(edit["content"])
        elif mode == "replace":
            if not target_path.exists():
                raise FileNotFoundError(f"edit target does not exist: {rel}")
            src = target_path.read_text()
            old = edit["old"]
            new = edit["new"]
            if old in src:
                target_path.write_text(src.replace(old, new, 1))
            else:
                # Tab/space-tolerant fallback for 27B local models editing tab-indented Luau files.
                old_lines = [l.strip() for l in old.splitlines()]
                src_lines = src.splitlines(keepends=True)
                matches = []
                n = len(old_lines)
                if n > 0:
                    for i in range(len(src_lines) - n + 1):
                        if [src_lines[i + j].strip() for j in range(n)] == old_lines:
                            matches.append(i)
                if len(matches) != 1:
                    raise ValueError(f"search block not found in {rel}")
                i0 = matches[0]
                indent = src_lines[i0][: len(src_lines[i0]) - len(src_lines[i0].lstrip())]
                rep_lines = [
                    (indent + l.lstrip() if l.strip() else l) + "\n"
                    for l in new.splitlines()
                ]
                updated = "".join(src_lines[:i0] + rep_lines + src_lines[i0 + n :])
                target_path.write_text(updated)
        else:
            raise ValueError(f"unsupported edit mode: {mode}")
        touched.append(rel)
    return sorted(set(touched))


def promote_worktree_files(wt_path: Path, target_repo: Path, files: list[str], commit_msg: str) -> str:
    """Copy verified candidate files from isolated worktree into target_repo and commit."""
    for rel in files:
        src = wt_path / rel
        dst = target_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    git(target_repo, "add", *files)
    git(target_repo, "commit", "-m", commit_msg)
    return head_rev(target_repo)
