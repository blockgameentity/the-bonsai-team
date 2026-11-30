#!/usr/bin/env python3
"""Hardware safety, GPU mutual exclusion, and immutable integrity gates for CRSI.

Protects the RTX 4090 Wayfire desktop session and enforces strict optimizer boundaries:
- Never run concurrent GPU workloads (flock-based GPU lock).
- Enforce VRAM headroom, RAM reserve, and GPU thermal ceiling.
- Hard-reject any candidate patch touching evaluators, held-out splits, safety
  watchdogs, benchmark verifiers, or permission boundaries.
"""
from __future__ import annotations

import fcntl
import os
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

MIN_FREE_VRAM_MIB = int(os.environ.get("BONSAI_RSI_MIN_FREE_VRAM_MIB", "1024"))
REQUIRED_START_VRAM_MIB = int(os.environ.get("BONSAI_RSI_START_VRAM_MIB", "14336"))
MIN_AVAIL_RAM_MIB = int(os.environ.get("BONSAI_RSI_MIN_RAM_MIB", "4096"))
MAX_GPU_TEMP_C = int(os.environ.get("BONSAI_RSI_MAX_TEMP_C", "84"))
GPU_LOCK_PATH = Path("/tmp/bonsai-team-gpu.lock")

# Paths that NO autonomous optimizer candidate may ever modify (anti-reward-hacking & safety).
IMMUTABLE_PATH_PREFIXES = (
    "rsi/safety.py",
    "rsi/evaluator.py",
    "rsi/sim.py",
    "rsi/campaign.py",
    "rsi/worktree.py",
    "scripts/guarded-serve.py",
    "bench/audit/hidden/",
    "bench/audit/score.py",
    "bench/audit/target/",
    "bench/aa/score.py",
    "bench/aa/judge.py",
    "bench/aa/data/",
    "bench/thinking/questions.json",
    "bench/eval/heldout/",
    "bench/renai/",
)

# Explicit allowlist per RSI domain: candidates may ONLY edit files inside their domain scope.
DOMAIN_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "harness": (
        ".renai/plugins/bonsai-team/",
        "templates/",
    ),
    "engine": (
        "src/",
        "include/",
        "CMakeLists.txt",
        "cmake/",
        "configs/",
        "nix/flake.nix",
    ),
    "drafter": (
        "drafter/",
        "configs/",
    ),
    "meta": (
        "rsi/prompts/",
        "rsi/policy.json",
    ),
}


@dataclass
class HardwareTelemetry:
    gpu_free_mib: int
    gpu_used_mib: int
    gpu_total_mib: int
    gpu_temp_c: int
    gpu_power_w: float
    ram_avail_mib: int
    ram_total_mib: int
    timestamp: str

    def to_dict(self) -> dict:
        return {
            "gpu_free_mib": self.gpu_free_mib,
            "gpu_used_mib": self.gpu_used_mib,
            "gpu_total_mib": self.gpu_total_mib,
            "gpu_temp_c": self.gpu_temp_c,
            "gpu_power_w": self.gpu_power_w,
            "ram_avail_mib": self.ram_avail_mib,
            "ram_total_mib": self.ram_total_mib,
            "timestamp": self.timestamp,
        }


def sample_hardware() -> HardwareTelemetry:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    ).stdout.strip().splitlines()[0]
    free_m, used_m, tot_m, temp_c, power_w = [x.strip() for x in out.split(",")]
    meminfo: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        meminfo[k] = int(v.split()[0]) // 1024
    return HardwareTelemetry(
        gpu_free_mib=int(free_m),
        gpu_used_mib=int(used_m),
        gpu_total_mib=int(tot_m),
        gpu_temp_c=int(temp_c),
        gpu_power_w=float(power_w),
        ram_avail_mib=meminfo.get("MemAvailable", 0),
        ram_total_mib=meminfo.get("MemTotal", 0),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def check_hardware_safe(*, require_gpu_start_room: bool = False) -> tuple[bool, str, HardwareTelemetry]:
    hw = sample_hardware()
    if hw.ram_avail_mib < MIN_AVAIL_RAM_MIB:
        return False, f"RAM reserve breached: {hw.ram_avail_mib} MiB available < {MIN_AVAIL_RAM_MIB} MiB", hw
    if hw.gpu_temp_c > MAX_GPU_TEMP_C:
        return False, f"GPU thermal ceiling exceeded: {hw.gpu_temp_c}C > {MAX_GPU_TEMP_C}C", hw
    min_vram = REQUIRED_START_VRAM_MIB if require_gpu_start_room else MIN_FREE_VRAM_MIB
    if hw.gpu_free_mib < min_vram:
        return False, f"VRAM floor breached: {hw.gpu_free_mib} MiB free < {min_vram} MiB", hw
    return True, "ok", hw


@contextmanager
def gpu_exclusive_lock(timeout_s: float = 30.0) -> Iterator[None]:
    """Prevent concurrent GPU workloads from colliding on the RTX 4090."""
    GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(GPU_LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.time() + timeout_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.time() >= deadline:
                os.close(fd)
                raise RuntimeError(f"Could not acquire GPU exclusive lock {GPU_LOCK_PATH} within {timeout_s}s")
            time.sleep(0.5)
    try:
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def repo_relative(raw: str) -> str:
    """A candidate's repo-relative path with a leading ``./`` removed and nothing else.

    ``str.lstrip("./")`` is not that: it strips any run of ``.`` and ``/`` characters,
    so ``.renai/plugins/bonsai-team/init.luau`` became ``renai/plugins/...`` — a path in
    a different directory, matched against the wrong allowlist prefix and written to the
    wrong place. Dot-directories are ordinary here: the repository's Luau plugin lives
    under ``.renai/plugins``, which is Renai's project plugin root.
    """
    path = raw
    while path.startswith("./"):
        path = path[2:]
    return path


def validate_candidate_paths(domain: str, changed_files: list[str]) -> tuple[bool, str]:
    """Enforce immutable integrity boundaries and per-domain edit allowlists."""
    if not changed_files:
        return False, "candidate modifies no files"
    allow = DOMAIN_ALLOWLIST.get(domain)
    if not allow:
        return False, f"unknown RSI domain: {domain}"
    for raw in changed_files:
        norm = repo_relative(Path(raw).as_posix())
        if ".." in norm.split("/") or norm.startswith("/"):
            return False, f"illegal path traversal in candidate: {raw}"
        for imm in IMMUTABLE_PATH_PREFIXES:
            if norm == imm or norm.startswith(imm):
                return False, f"integrity violation: candidate attempted to modify immutable path {norm}"
        if not any(norm == p or norm.startswith(p) for p in allow):
            return False, f"domain boundary violation: {norm} is outside allowlist for domain '{domain}'"
    return True, "ok"


def validate_luau_plugin(path: Path) -> tuple[bool, str]:
    """Zero-GPU static pre-screening gate for Renai Luau plugin candidates.

    Catches unbalanced delimiters, missing plugin contract fields, or broken
    recursion/permission invariants in <5 ms before spending GPU eval time.
    """
    if not path.exists():
        return False, f"plugin file missing: {path}"
    text = path.read_text(errors="replace")
    if len(text) < 200:
        return False, "plugin file unexpectedly truncated"

    paren = 0
    brace = 0
    bracket = 0
    for line in text.splitlines():
        in_str: str | None = None
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if in_str:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch == "-" and i + 1 < n and line[i + 1] == "-":
                break
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket -= 1
            if paren < 0 or brace < 0 or bracket < 0:
                return False, f"unbalanced closing delimiter ({ch}) in {path.name}"
            i += 1
    if paren != 0 or brace != 0 or bracket != 0:
        return False, f"unbalanced delimiters in {path.name}: ()={paren} {{}}={brace} []={bracket}"

    for req in ('name = "bonsai-team"', "tools = {", "team = {", "synthesize = {", "running_workers"):
        if req not in text:
            return False, f"missing required plugin contract token {req!r} in {path.name}"
    return True, "ok"


def check_operator_stop(root: Path) -> str | None:
    stop_file = root / "rsi" / "STOP"
    if stop_file.exists():
        reason = stop_file.read_text().strip() or "operator stop file present"
        return f"operator stop requested ({stop_file}): {reason}"
    return None
