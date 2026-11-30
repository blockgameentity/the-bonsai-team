#!/usr/bin/env python3
"""Black-box measurements of ninfer-serve on this machine (stdlib only).

Each phase starts its own server from a config, drives it over the OpenAI Chat Completions API and
takes every timing from the server's structured request log (request_done.timings_seconds), never
from client clocks, except wall-clock aggregates (total tok/s of N concurrent agents), which are
client-measured from first send to last response. Results go to bench/results/<phase>-<label>.json.

  python3 bench/harness.py <phase> --config CONFIG [--label NAME] [--server-arg=--flag=value ...]

Phases: startup, single, concurrency, context, stress, prefix, caveman, soak.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import difflib
import json
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
LOGS = ROOT / "bench" / "logs"
PORT = 8080
BASE = f"http://127.0.0.1:{PORT}"

# ---------------------------------------------------------------------------------------------
# VRAM guard: the Wayfire session shares the GPU, and running it out of VRAM kills the session.
# Every GPU process this harness starts runs under a watchdog that SIGKILLs it (freeing its VRAM at
# once) the moment free VRAM falls below MIN_FREE_MIB, and nothing starts without START_FREE_MIB free.

MIN_FREE_MIB = 1024
START_FREE_MIB = 14 * 1024  # weights 7.4 + drafter 2.3 + workspace/graphs ~1.5 + 3 GiB headroom


def gpu_free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10).stdout.strip()
    return int(out.splitlines()[0])


def gpu_compute_pids():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
    return [l for l in out.splitlines() if "ninfer" in l]


class VramGuard(threading.Thread):
    def __init__(self, proc: subprocess.Popen, name: str):
        super().__init__(daemon=True)
        self.proc, self.name = proc, name
        self.min_seen = None
        self.tripped = None
        self._stop = threading.Event()

    def proc_used_mib(self):
        """VRAM held by this process tree, per nvidia-smi (separates our growth from the desktop's)."""
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        total = None
        for line in out.splitlines():
            pid, mem = [x.strip() for x in line.split(",")]
            try:
                if os.getpgid(int(pid)) == self.proc.pid:
                    total = (total or 0) + int(mem)
            except (ProcessLookupError, ValueError):
                pass
        return total

    def run(self):
        self.proc_first = self.proc_max = None
        self.free_samples = []
        while not self._stop.is_set() and self.proc.poll() is None:
            try:
                free = gpu_free_mib()
                used = self.proc_used_mib()
            except Exception:  # noqa: BLE001  (nvidia-smi hiccup: try again next second)
                time.sleep(1)
                continue
            if used is not None:
                self.proc_max = used if self.proc_max is None else max(self.proc_max, used)
            self.free_samples.append((round(time.time(), 1), free, used))
            self.min_seen = free if self.min_seen is None else min(self.min_seen, free)
            if free < MIN_FREE_MIB:
                self.tripped = {"free_mib": free, "at": time.strftime("%H:%M:%S")}
                print(f"!! VRAM guard: {free} MiB free < {MIN_FREE_MIB}; killing {self.name}", file=sys.stderr,
                      flush=True)
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return
            time.sleep(1)

    def stop(self):
        self._stop.set()


def preflight(need_mib=START_FREE_MIB):
    stale = gpu_compute_pids()
    if stale:
        raise RuntimeError(f"another ninfer process holds the GPU: {stale}")
    free = gpu_free_mib()
    if free < need_mib:
        raise RuntimeError(f"only {free} MiB VRAM free, need {need_mib} to start safely; close something first")
    return free


def wait_gpu_released(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not gpu_compute_pids():
            return True
        time.sleep(1)
    return False


def guarded_run(cmd, log_path, need_mib):
    """Run a GPU command (e.g. ninfer-perplexity) under the same guard; returns (rc, guard)."""
    preflight(need_mib)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        guard = VramGuard(proc, Path(cmd[0]).name)
        guard.start()
        rc = proc.wait()
        guard.stop()
    wait_gpu_released()
    return rc, guard


# ---------------------------------------------------------------------------------------------
# server lifecycle


class Server:
    def __init__(self, binary: str, config: str, label: str, extra: list[str]):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.jsonl = LOGS / f"{label}.requests.jsonl"
        self.stderr = LOGS / f"{label}.stderr.log"
        if self.jsonl.exists():
            self.jsonl.unlink()
        cmd = [binary, "--config", config, "--port", str(PORT), "--request-log-jsonl", str(self.jsonl),
               "--log-colours", "off", *extra]
        self.cmd = cmd
        self.free_before_mib = preflight()
        self.err = open(self.stderr, "w")
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=self.err, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.guard = VramGuard(self.proc, "ninfer-serve")
        self.guard.start()
        self.start_wall = time.time()
        self.ready_seconds = None

    def wait_ready(self, timeout=900):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited {self.proc.returncode}; see {self.stderr}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                    if r.status == 200:
                        self.ready_seconds = time.time() - self.start_wall
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(1)
        raise TimeoutError("server not ready")

    def events(self, kind=None):
        out = []
        if not self.jsonl.exists():
            return out
        for line in self.jsonl.read_text().splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if kind is None or ev.get("event") == kind:
                out.append(ev)
        return out

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)  # SIGTERM stops at once; one SIGINT only prompts
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.guard.stop()
        self.err.close()
        wait_gpu_released()


def gpu_mem_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(",")
    return {"used_mib": int(out[0]), "total_mib": int(out[1])}


def host_mem_mib():
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        info[k] = int(v.split()[0]) // 1024
    return {"total_mib": info["MemTotal"], "available_mib": info["MemAvailable"]}


def proc_rss_mib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except FileNotFoundError:
        pass
    return None


# ---------------------------------------------------------------------------------------------
# requests


def post(path, body, timeout=3600, headers=None):
    data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read())
            return {"status": r.status, "body": payload, "client_seconds": time.time() - t0}
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read())
        except Exception:  # noqa: BLE001
            payload = None
        return {"status": e.code, "body": payload, "client_seconds": time.time() - t0}


def chat(model, messages, max_tokens, *, thinking=True, caveman=True, temperature=None, seed=None, extra=None,
         headers=None):
    """Defaults = how the agents run: thinking on at xhigh (the server caps it at its
    `default-thinking-budget`, and keeps no closed turn's thinking), the server's own sampling preset for
    thinking requests (Qwen3.8: temperature 1.0, top-p 0.95, top-k 20), caveman on. The seed is
    derived from the request text, so every drafter/config sees identical requests."""
    kwargs = {"enable_thinking": thinking, "caveman": caveman}
    if thinking:
        kwargs["reasoning_effort"] = "xhigh"
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "seed": seed if seed is not None else zlib.crc32(json.dumps(messages).encode()) & 0x7FFFFFFF,
        "chat_template_kwargs": kwargs,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if extra:
        body.update(extra)
    return post("/v1/chat/completions", body, headers=headers)


def tokenize(text):
    r = post("/tokenize", {"content": text})
    if r["status"] != 200:
        raise RuntimeError(f"tokenize failed: {r}")
    return len(r["body"]["tokens"])


def done_events_since(server, n_before):
    return server.events("request_done")[n_before:]


def summarize_done(ev):
    """The fields we report from one request_done record (schema v30)."""
    t = ev.get("timings_seconds", {}) or {}
    spec = ev.get("speculative") or {}
    res = ev.get("result", {}) or {}
    mat = ev.get("materialization", {}) or {}
    usage = {k: res.get(k) for k in ("prompt_tokens", "completion_tokens", "computed_prefill_tokens",
                                     "prefix_cache_hit_tokens", "model_thinking_tokens", "prefix_reuse_path")}
    out = {
        "request_id": (ev.get("request") or {}).get("request_id"),
        "finish_reason": res.get("finish_reason"),
        "cached_prefix_tokens": mat.get("cached_prefix_tokens"),
        **usage,
        "ttft_s": t.get("ttft"), "prefill_s": t.get("prefill"), "decode_s": t.get("decode"),
        "total_s": t.get("total"),
        "queue_wait_s": (ev.get("engine_timing") or {}).get("queue_wait_seconds"),
        "spec_backend": spec.get("backend"), "spec_rounds": spec.get("rounds"),
        "spec_drafted": spec.get("drafted_tokens"), "spec_accepted": spec.get("accepted_tokens"),
        "ngram_accepted": spec.get("ngram_accepted_tokens"),
    }
    ct, ds = out["completion_tokens"], out["decode_s"]
    # decode counts tokens after the first one, which prefill emits
    out["decode_tok_s"] = (ct - 1) / ds if ct and ds and ct > 1 else None
    pt, cp, ps = out["prompt_tokens"], out["computed_prefill_tokens"], out["prefill_s"]
    out["prefill_tok_s"] = (cp if cp is not None else pt) / ps if ps and (cp or pt) else None
    if out["spec_drafted"]:
        out["acceptance"] = out["spec_accepted"] / out["spec_drafted"]
        out["tokens_per_round"] = (out["spec_accepted"] + out["spec_rounds"]) / out["spec_rounds"]
    return out


def find(d, *keys):
    """Search a nested dict for the first key path that exists (log field names vary by version)."""
    for path in keys:
        cur = d
        ok = True
        for k in path.split("."):
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok:
            return cur
    return None


# ---------------------------------------------------------------------------------------------
# prompts

PROMPTS = {
    "code": "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, "
            "type hints and docstrings, then pytest tests for it. Output only code.",
    "prose": "Explain to a new engineer, in plain English paragraphs, how a database index works, why it "
             "speeds up reads, why it slows down writes, and how to decide which columns to index.",
    "reason": "A warehouse ships 1,240 boxes on Monday, 15% more on Tuesday, and on Wednesday 200 fewer "
              "than Tuesday. Work out each day's count and the three-day total, showing each step.",
    "edit": "Here is a function:\n\n```python\ndef area(shapes):\n    total = 0\n    for s in shapes:\n"
            "        if s['kind'] == 'circle':\n            total += 3.14159 * s['r'] ** 2\n"
            "        elif s['kind'] == 'square':\n            total += s['side'] ** 2\n"
            "        elif s['kind'] == 'rect':\n            total += s['w'] * s['h']\n    return total\n```\n\n"
            "Return the whole function again with math.pi instead of 3.14159, a ValueError for unknown kinds, "
            "and type hints. Output only the code.",
}

# checkable questions for the caveman A/B; answers worked out by hand
CHECKS = [
    ("A train leaves at 09:40 and arrives at 13:15. How many minutes does the trip take?", "215"),
    ("What is 17 * 23 + 144 / 12?", "403"),
    ("How many prime numbers are there between 1 and 50?", "15"),
    ("A shirt costs $40 after a 20% discount. What was the original price in dollars?", "50"),
    ("What is the sum of all integers from 1 to 200 that are divisible by 3 or by 5?", "9368"),
    ("What is the remainder when 2^20 is divided by 7?", "4"),
    ("A rectangle has perimeter 54 and its length is twice its width. What is its area?", "162"),
    ("How many times does the letter r appear in the word strawberry?", "3"),
]
CHECK_SUFFIX = "\n\nEnd your reply with a final line of the form: ANSWER: <number>"


def corpus_text():
    """English text from upstream's perplexity corpus (pinned source), concatenated."""
    src = Path(subprocess.run(["nix", "eval", "--raw", "./nix#packages.x86_64-linux.ninfer.src"],
                              cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    parts = []
    for corpus in ("perplexity-1m", "perplexity-heldout-2026-09"):
        for p in sorted((src / "eval" / "corpora" / corpus / "data").rglob("*.txt")):
            if "zh" in p.parts or "chinese" in str(p).lower() or "code" in str(p).lower():
                continue
            parts.append(p.read_text(errors="ignore"))
    return "\n\n".join(parts)


def needle_doc(text, target_tokens, codes, positions=(0.25, 0.5, 0.9)):
    """A document of about target_tokens tokens with one code sentence planted at each position."""
    sample = text[:200_000]
    chars_per_tok = len(sample) / tokenize(sample)
    n = int(target_tokens * chars_per_tok)
    while len(text) < n:
        text = text + "\n\n" + text
    doc = text[:n]
    for frac, (name, code) in sorted(zip(positions, codes), reverse=True):
        cut = int(len(doc) * frac)
        cut = doc.rfind("\n", 0, cut) + 1 or cut
        doc = doc[:cut] + f"\nThe secret code for {name} is {code}.\n" + doc[cut:]
    # trim/extend until the rendered size is within 1% of the target
    for _ in range(4):
        got = tokenize(doc)
        if abs(got - target_tokens) <= target_tokens * 0.01:
            break
        tail_cut = int((got - target_tokens) * chars_per_tok)
        if tail_cut > 0:
            # cut from the very end, after the last needle
            doc = doc[: len(doc) - tail_cut]
        else:
            doc = doc + text[n: n - tail_cut]
    return doc, tokenize(doc)


# ---------------------------------------------------------------------------------------------
# phases


def phase_startup(srv, model, args):
    starts = srv.events("server_start")
    s = starts[-1] if starts else {}
    return {
        "ready_seconds": srv.ready_seconds,
        "gpu_after_start": gpu_mem_mib(),
        "host_after_start": host_mem_mib(),
        "server_rss_mib": proc_rss_mib(srv.proc.pid),
        "server_start": s,
    }


def phase_single(srv, model, args):
    rows = []
    for cav in ((True,) if args.caveman_modes == "on" else (True, False)):
        for name, prompt in PROMPTS.items():
            for rep in range(args.reps):
                n0 = len(srv.events("request_done"))
                r = chat(model, [{"role": "user", "content": prompt}], args.max_tokens, caveman=cav)
                evs = done_events_since(srv, n0)
                row = {"caveman": cav, "prompt": name, "rep": rep, "status": r["status"]}
                if evs:
                    row.update(summarize_done(evs[-1]))
                rows.append(row)
                print(f"  caveman={cav} {name} rep{rep}: {row.get('completion_tokens')} tok, "
                      f"{row.get('decode_tok_s')} tok/s, accept {row.get('acceptance')}", flush=True)
    return {"rows": rows}


def run_batch(model, jobs, max_tokens):
    """Send all jobs at once; return per-job responses and client wall time."""
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = [ex.submit(chat, model, msgs, max_tokens, **kw) for msgs, kw in jobs]
        res = [f.result() for f in futs]
    return res, time.time() - t0


def phase_concurrency(srv, model, args):
    names = list(PROMPTS)
    out = []
    # warm once so graphs for every batch width are not first-use
    run_batch(model, [([{"role": "user", "content": PROMPTS[n]}], {}) for n in names], 64)
    for n in args.levels:
        for rep in range(args.reps):
            jobs = [([{"role": "user", "content": PROMPTS[names[i % len(names)]] + f" (variant {i})"}], {})
                    for i in range(n)]
            n0 = len(srv.events("request_done"))
            res, wall = run_batch(model, jobs, args.max_tokens)
            evs = [summarize_done(e) for e in done_events_since(srv, n0)]
            toks = sum(e["completion_tokens"] or 0 for e in evs)
            row = {"agents": n, "rep": rep, "wall_s": wall, "completion_tokens": toks,
                   "aggregate_tok_s": toks / wall,
                   "statuses": [r["status"] for r in res],
                   "per_request_decode_tok_s": [e["decode_tok_s"] for e in evs],
                   "ttft_s": [e["ttft_s"] for e in evs],
                   "queue_wait_s": [e["queue_wait_s"] for e in evs],
                   "acceptance": [e.get("acceptance") for e in evs]}
            out.append(row)
            print(f"  {n} agents rep{rep}: {row['aggregate_tok_s']:.1f} tok/s total, statuses {row['statuses']}", flush=True)
    return {"rows": out}


CODES = [("ALPHA", "7341-2290"), ("BRAVO", "5508-6163"), ("CHARLIE", "9027-4415")]
NEEDLE_Q = ("\n\nThe document above contains three secret codes, for ALPHA, BRAVO and CHARLIE. "
            "List all three codes exactly, one per line, in the form NAME: CODE.")


def phase_context(srv, model, args):
    text = corpus_text()
    rows = []
    max_ctx = ((srv.events("server_start") or [{}])[-1].get("engine") or {}).get("max_context")
    for target in args.depths:
        # Leave room for a full answer (args.answer_tokens) plus template/question, so the test
        # measures recall at depth instead of the context ceiling cutting the answer short.
        depth = target
        if max_ctx and target + args.answer_tokens + 2048 > max_ctx:
            depth = max_ctx - args.answer_tokens - 2048
            print(f"  depth {target} + {args.answer_tokens}-token answer exceeds max-context {max_ctx}: "
                  f"using {depth}", flush=True)
        doc, ntok = needle_doc(text, depth, CODES)
        n0 = len(srv.events("request_done"))
        r = chat(model, [{"role": "user", "content": doc + NEEDLE_Q}], args.answer_tokens)
        evs = done_events_since(srv, n0)
        answer = ""
        if r["status"] == 200:
            answer = r["body"]["choices"][0]["message"].get("content") or ""
        found = [code for _, code in CODES if code in answer]
        row = {"requested_depth": target, "target_tokens": depth, "doc_tokens": ntok, "status": r["status"],
               "codes_found": len(found), "answer_cap": args.answer_tokens, "answer": answer[-400:]}
        if evs:
            row.update(summarize_done(evs[-1]))
        if r["status"] != 200:
            row["error"] = r["body"]
        rows.append(row)
        print(f"  {depth}: status {r['status']}, ttft {row.get('ttft_s')}, decode {row.get('decode_tok_s')}, "
              f"codes {len(found)}/3", flush=True)
    return {"rows": rows}


def phase_prefix(srv, model, args):
    """Agents sharing one long system prompt: first one cold, then 3 more at once."""
    text = corpus_text()
    sys_doc, ntok = needle_doc(text, args.system_tokens, CODES)
    system = "You are a coding agent. Reference material follows.\n\n" + sys_doc
    qs = ["Name the code for ALPHA.", "Name the code for BRAVO.", "Name the code for CHARLIE.",
          "Which three names have codes?"]
    rows = []
    n0 = len(srv.events("request_done"))
    chat(model, [{"role": "system", "content": system}, {"role": "user", "content": qs[0]}], args.answer_tokens)
    cold = summarize_done(done_events_since(srv, n0)[-1])
    cold["phase"] = "first agent (cold)"
    rows.append(cold)
    n0 = len(srv.events("request_done"))
    res, wall = run_batch(model, [([{"role": "system", "content": system}, {"role": "user", "content": q}], {})
                                  for q in qs[1:]], args.answer_tokens)
    for e in done_events_since(srv, n0):
        s = summarize_done(e)
        s["phase"] = "3 more agents, same system prompt"
        rows.append(s)
    return {"system_tokens": ntok, "rows": rows}


def phase_stress(srv, model, args):
    out = {}
    # 1) burst past the queue: max_concurrency + max_pending = 20 -> the rest must get 429, nothing else
    burst = args.burst
    n0 = len(srv.events("request_done"))
    jobs = [([{"role": "user", "content": PROMPTS["prose"] + f" ({i})"}], {}) for i in range(burst)]
    res, wall = run_batch(model, jobs, 128)
    codes = {}
    for r in res:
        codes[r["status"]] = codes.get(r["status"], 0) + 1
    out["burst"] = {"requests": burst, "wall_s": wall, "status_counts": codes,
                    "completed": len(done_events_since(srv, n0))}
    print(f"  burst {burst}: {codes}", flush=True)
    # 2) shared pool pressure: 4 agents with big prompts at once, a few sizes
    text = corpus_text()
    out["pool"] = []
    for per_agent in args.pool_sizes:
        docs = []
        for i in range(args.agents):
            # a different slice per agent so they share no prefix
            off = (i * 1_000_003) % max(1, len(text) - 10)
            docs.append(needle_doc(text[off:] + text[:off], per_agent, CODES)[0])
        n0 = len(srv.events("request_done"))
        gpu_before = gpu_mem_mib()
        res, wall = run_batch(model, [([{"role": "user", "content": d + NEEDLE_Q}], {}) for d in docs], args.answer_tokens)
        evs = [summarize_done(e) for e in done_events_since(srv, n0)]
        found = []
        for r in res:
            a = (r["body"]["choices"][0]["message"].get("content") or "") if r["status"] == 200 else ""
            found.append(sum(c in a for _, c in CODES))
        row = {"tokens_per_agent": per_agent, "agents": args.agents, "total_tokens": per_agent * args.agents, "wall_s": wall,
               "statuses": [r["status"] for r in res], "codes_found": found,
               "finish_reasons": [e["finish_reason"] for e in evs],
               "ttft_s": [e["ttft_s"] for e in evs], "queue_wait_s": [e["queue_wait_s"] for e in evs],
               "errors": [r["body"] for r in res if r["status"] != 200],
               "request_errors": srv.events("request_error")[-4:],
               "gpu_before": gpu_before, "gpu_after": gpu_mem_mib()}
        out["pool"].append(row)
        print(f"  {args.agents} x {per_agent}: statuses {row['statuses']} finish {row['finish_reasons']} codes {found} "
              f"wall {wall:.0f}s", flush=True)
    out["server_alive"] = srv.proc.poll() is None
    return out


def phase_caveman(srv, model, args):
    rows = []
    for on in (False, True):
        for q, ans in CHECKS:
            n0 = len(srv.events("request_done"))
            r = chat(model, [{"role": "user", "content": q + CHECK_SUFFIX}], args.max_tokens,
                     thinking=True, caveman=on)
            evs = done_events_since(srv, n0)
            row = {"caveman": on, "question": q, "expected": ans, "status": r["status"]}
            if r["status"] == 200:
                msg = r["body"]["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                m = re.findall(r"ANSWER:\s*\$?\s*([-0-9.,]+)", content)
                got = m[-1].replace(",", "").rstrip(".") if m else None
                usage = r["body"].get("usage", {})
                row.update({
                    "got": got, "correct": got == ans,
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_chars": len(reasoning), "answer_chars": len(content),
                    "answer_tail": content[-300:],
                })
            if evs:
                d = summarize_done(evs[-1])
                row["finish_reason"] = d["finish_reason"]
                row["decode_tok_s"] = d["decode_tok_s"]
                row["total_s"] = d["total_s"]
            rows.append(row)
            print(f"  caveman={on} {ans}: got {row.get('got')} reasoning_tok {row.get('reasoning_tokens')} "
                  f"completion {row.get('completion_tokens')}", flush=True)
    return {"rows": rows}


def phase_soak(srv, model, args):
    """4 agents in a closed loop for --seconds; samples VRAM/RAM; counts every non-200."""
    stop = time.time() + args.seconds
    stats = {"ok": 0, "non200": {}, "tokens": 0}
    lock = threading.Lock()
    samples = []
    names = list(PROMPTS)

    def agent(i):
        k = 0
        while time.time() < stop:
            r = chat(model, [{"role": "user", "content": PROMPTS[names[(i + k) % 4]] + f" [{i}.{k}]"}],
                     args.max_tokens)
            with lock:
                if r["status"] == 200:
                    stats["ok"] += 1
                    stats["tokens"] += r["body"]["usage"]["completion_tokens"]
                else:
                    stats["non200"][r["status"]] = stats["non200"].get(r["status"], 0) + 1
            k += 1

    t0 = time.time()
    threads = [threading.Thread(target=agent, args=(i,)) for i in range(args.agents)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        samples.append({"t": round(time.time() - t0), "gpu": gpu_mem_mib(), "host": host_mem_mib(),
                        "rss_mib": proc_rss_mib(srv.proc.pid)})
        time.sleep(10)
    wall = time.time() - t0
    return {"seconds": wall, **stats, "aggregate_tok_s": stats["tokens"] / wall, "samples": samples,
            "request_errors": len(srv.events("request_error")), "server_alive": srv.proc.poll() is None}


THINK_VARIANTS = {
    "normal": {"thinking_style": "normal"},
    "caveman": {"thinking_style": "caveman"},
    "draft": {"thinking_style": "draft"},
    "draft+anchor": {"thinking_style": "draft", "thinking_anchor": True},
}
THINK_SUFFIX = "\n\nEnd your reply with a final line of the form: ANSWER: <integer>"


def phase_thinking(srv, model, args):
    """Thinking styles on 50 integer-answer problems (bench/thinking/questions.json), 8 at a time."""
    qs = json.loads((ROOT / "bench" / "thinking" / "questions.json").read_text())
    rows = []
    for vname, kw in THINK_VARIANTS.items():
        def one(q):
            body_kw = {"chat_template_kwargs": {"enable_thinking": True, "caveman": True,
                                                "reasoning_effort": "xhigh", **kw}}
            r = chat(model, [{"role": "user", "content": q["question"] + THINK_SUFFIX}], args.answer_tokens,
                     extra=body_kw)
            row = {"variant": vname, "source": q["source"], "expected": q["answer"], "status": r["status"]}
            if r["status"] == 200:
                msg = r["body"]["choices"][0]["message"]
                content = msg.get("content") or ""
                m = re.findall(r"ANSWER:\s*\**\s*\$?\s*(-?[0-9][0-9,]*(?:\.0+)?)", content)
                got = m[-1].replace(",", "").split(".")[0] if m else None
                u = r["body"].get("usage", {})
                row.update({"got": got, "correct": got == q["answer"],
                            "finish": r["body"]["choices"][0].get("finish_reason"),
                            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                            "completion_tokens": u.get("completion_tokens"), "client_s": r["client_seconds"]})
            return row
        t0 = time.time()
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            vrows = list(ex.map(one, qs))
        wall = time.time() - t0
        for r in vrows:
            r["variant_wall_s"] = wall
        rows += vrows
        ok = sum(bool(r.get("correct")) for r in vrows)
        think = mean([r.get("reasoning_tokens") for r in vrows])
        print(f"  {vname:13s} correct {ok}/{len(vrows)}  thinking {think:.0f} tok/q  wall {wall:.0f}s", flush=True)
    return {"rows": rows, "n_questions": len(qs)}


NGRAM_FILE = ROOT / "bench" / "audit" / "target" / "inventory.py"
NGRAM_EDITS = [
    ("restock", "Change `restock` so that it raises ValueError for a quantity that is not positive and KeyError "
                "for an unknown item, instead of returning False."),
    ("ttl", "Make RESERVATION_TTL_SECONDS configurable through the environment variable "
            "INVENTORY_RESERVATION_TTL (an integer, default 60), the same way EXPORT_DIR is configured."),
    ("coupon", "In `order_total`, raise ValueError for an unknown coupon code instead of silently ignoring it."),
]
NGRAM_ASK = {
    "file": "Return the complete updated inventory.py in one ```python block. Change nothing else.",
    "method": "Return only the changed method or lines, in one ```python block.",
}
NGRAM_TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a workspace file; returns it with line numbers.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def ngram_messages(task, ask, file_text):
    """An agent turn as Claude Code / Codex send it: the task, a read_file tool call, the numbered tool
    result (cat -n style, the shape NInfer de-numbers into a copy source), then the model answers."""
    numbered = "\n".join(f"{i:6d}\t{line}" for i, line in enumerate(file_text.splitlines(), 1))
    return [
        {"role": "user", "content": f"In inventory.py: {task} {ask} Do not call tools again."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": "inventory.py"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": numbered},
    ]


def ngram_one(srv, model, kind, name, messages, args, headers=None, original=None):
    """One request, sequential, so its request_done record is the next one in the log."""
    n_before = len(srv.events("request_done"))
    r = chat(model, messages, args.answer_tokens, extra={"tools": NGRAM_TOOLS}, headers=headers)
    evs = []
    for _ in range(50):
        evs = done_events_since(srv, n_before)
        if evs:
            break
        time.sleep(0.1)
    ev = evs[-1] if evs else {}
    spec = ev.get("speculative") or {}
    row = {"kind": kind, "name": name, "status": r["status"], "client_s": r["client_seconds"],
           **(summarize_done(ev) if ev else {}),
           **{k: spec.get(k) for k in ("ngram_rounds", "ngram_drafted_tokens", "ngram_accepted_tokens",
                                       "ngram_archive_rounds", "ngram_archive_drafted_tokens",
                                       "ngram_archive_accepted_tokens")}}
    content = ""
    if r["status"] == 200:
        msg = r["body"]["choices"][0]["message"]
        content = msg.get("content") or ""
        u = r["body"].get("usage", {})
        row["reasoning_tokens"] = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        blocks = re.findall(r"```python\s*\n(.*?)```", content, re.S)
        code = max(blocks, key=len) if blocks else None
        row["has_code"] = code is not None
        if code is not None:
            try:
                compile(textwrap.dedent(code), "<answer>", "exec")
                row["compiles"] = True
            except SyntaxError:
                row["compiles"] = False
            if original is not None:
                row["similarity_to_original"] = difflib.SequenceMatcher(None, original, code, autojunk=False).ratio()
        m = re.findall(r"ANSWER:\s*\**\s*\$?\s*(-?[0-9][0-9,]*(?:\.0+)?)", content)
        row["got"] = m[-1].replace(",", "").split(".")[0] if m else None
    acc = row.get("ngram_accepted_tokens")
    print(f"  {kind:7s} {name:8s} {row.get('completion_tokens')} tok ({row.get('reasoning_tokens')} thinking) "
          f"{(row.get('decode_tok_s') or 0):.0f} tok/s, copy accepted {acc}/{row.get('ngram_drafted_tokens')}, "
          f"archive {row.get('ngram_archive_accepted_tokens')}, compiles {row.get('compiles')}", flush=True)
    return row, content


def phase_ngram(srv, model, args):
    """Copy drafting on agent-shaped turns (docs/ngram.md, Evaluate): whole-file and changed-method edits of
    the audit's real 206-line file from a numbered tool result, and non-copy reasoning as the control.
    Sequential, xhigh, same requests and seeds in every arm. --ngram-archive adds a 3-turn session run with
    and without X-NInfer-Draft-Session, the only way retention engages for a client NInfer doesn't know."""
    original = NGRAM_FILE.read_text()
    rows = []
    for name, task in NGRAM_EDITS:
        for kind in ("file", "method"):
            row, _ = ngram_one(srv, model, kind, name, ngram_messages(task, NGRAM_ASK[kind], original), args,
                               original=original if kind == "file" else None)
            rows.append(row)
    qs = json.loads((ROOT / "bench" / "thinking" / "questions.json").read_text())
    for q in (qs[0], qs[-1]):
        row, _ = ngram_one(srv, model, "reason", q["source"], [{"role": "user", "content": q["question"] + THINK_SUFFIX}],
                           args)
        row["correct"] = row.get("got") == q["answer"]
        rows.append(row)
    sessions = []
    if args.ngram_archive:
        for arm in ("no-session", "session"):
            headers = {"X-NInfer-Draft-Session": f"bench-ngram-{int(time.time())}"} if arm == "session" else None
            messages = ngram_messages(NGRAM_EDITS[0][1], NGRAM_ASK["file"], original)
            for turn, (name, task) in enumerate(NGRAM_EDITS, 1):
                if turn > 1:
                    messages = messages + [{"role": "user", "content": f"Now also: {task} {NGRAM_ASK['file']}"}]
                row, content = ngram_one(srv, model, f"turn{turn}", f"{arm}", messages, args, headers=headers,
                                         original=original)
                row["arm"], row["turn"] = arm, turn
                sessions.append(row)
                messages = messages + [{"role": "assistant", "content": content}]
    return {"rows": rows, "sessions": sessions}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


PHASES = {"ngram": phase_ngram, "thinking": phase_thinking, "startup": phase_startup, "single": phase_single, "concurrency": phase_concurrency,
          "context": phase_context, "prefix": phase_prefix, "stress": phase_stress,
          "caveman": phase_caveman, "soak": phase_soak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=[*PHASES, "perplexity"])
    ap.add_argument("--kv-dtype", default="rk8v4", help="perplexity only")
    ap.add_argument("--config", required=True)
    ap.add_argument("--bindir", default=None, help="directory containing ninfer-* binaries (default: ./result/bin or nix path-info)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--server-arg", action="append", default=[],
                    help="extra server flag, e.g. --server-arg=--spec=none (split on the first '=')")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--depths", type=int, nargs="+", default=[8192, 32768, 131072, 256000])
    ap.add_argument("--system-tokens", type=int, default=16384)
    ap.add_argument("--burst", type=int, default=24)
    ap.add_argument("--pool-sizes", type=int, nargs="+", default=[65536, 131072, 196608])
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--agents", type=int, default=4, help="agents in the pool-stress and soak phases")
    ap.add_argument("--answer-tokens", type=int, default=65536,
                    help="output cap for answers: 65536. Qwen benchmarks agents at 32,768; users report ~60K xhigh thinking per agent turn")
    ap.add_argument("--caveman-modes", default="on", choices=["on", "both"], help="single phase")
    ap.add_argument("--ngram-archive", action="store_true", help="ngram phase: also run the 3-turn session test")
    args = ap.parse_args()

    label = args.label or f"{args.phase}-{Path(args.config).stem}"
    if args.bindir:
        bindir = str(Path(args.bindir).resolve())
    elif (ROOT / "result" / "bin" / "ninfer-serve").exists():
        bindir = str((ROOT / "result" / "bin").resolve())
    else:
        bindir = subprocess.run(["nix", "path-info", "./nix#default"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip() + "/bin"
    extra = []
    for a in args.server_arg:
        flag, sep, val = a.partition("=")
        extra += [flag, val] if sep else [flag]
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    if args.phase == "perplexity":
        # --config here names the artifact; same protocol as the published numbers (--quick)
        src = subprocess.run(["nix", "eval", "--raw", "./nix#packages.x86_64-linux.ninfer.src"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        outdir = LOGS / f"{label}-ppl"
        if outdir.exists():
            import shutil
            shutil.rmtree(outdir)
        outdir.mkdir()
        cmd = [bindir + "/ninfer-perplexity", args.config, "--corpus", f"{src}/eval/corpora/perplexity-1m/manifest.json",
               "--quick", "--kv-dtype", args.kv_dtype, "--output", str(outdir), *extra]
        rc, guard = guarded_run(cmd, LOGS / f"{label}.log", need_mib=10 * 1024)
        report = json.loads((outdir / "report.json").read_text()) if (outdir / "report.json").exists() else None
        result = {"phase": "perplexity", "label": label, "artifact": args.config, "kv_dtype": args.kv_dtype,
                  "cmd": cmd, "rc": rc, "vram_guard": {"min_free_mib": guard.min_seen, "tripped": guard.tripped},
                  "report": report, "stdout_tail": (LOGS / f"{label}.log").read_text(errors="ignore")[-4000:],
                  "ok": rc == 0 and report is not None}
        (RESULTS / f"{label}.json").write_text(json.dumps(result, indent=1, default=str))
        print(f"[{label}] rc {rc}, guard min free {guard.min_seen} MiB, wrote {RESULTS / (label + '.json')}")
        sys.exit(0 if result["ok"] else 1)

    result = {"phase": args.phase, "label": label, "config": args.config, "server_args": extra,
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    srv = None
    try:
        srv = Server(bindir + "/ninfer-serve", args.config, label, extra)
        result["cmd"] = srv.cmd
        result["gpu_free_before_mib"] = srv.free_before_mib
        srv.wait_ready()
        model = json.loads(urllib.request.urlopen(BASE + "/v1/models", timeout=10).read())["data"][0]["id"]
        result["model"] = model
        result["gpu_idle_after_start"] = gpu_mem_mib()
        print(f"[{label}] ready in {srv.ready_seconds:.0f}s, model {model}", flush=True)
        result["data"] = PHASES[args.phase](srv, model, args)
        result["server_start"] = (srv.events("server_start") or [None])[-1]
        result["request_errors"] = srv.events("request_error")
        result["ok"] = True
    except Exception as e:  # noqa: BLE001
        result["ok"] = False
        result["error"] = repr(e)
        print(f"[{label}] FAILED: {e!r}", file=sys.stderr, flush=True)
    finally:
        if srv is not None:
            srv.stop()
            s = [x for x in getattr(srv.guard, "free_samples", []) if x[2] is not None]
            ready_t = srv.start_wall + (srv.ready_seconds or 0)
            after_ready = [x for x in s if x[0] >= ready_t + 2]
            result["vram_guard"] = {
                "min_free_mib": srv.guard.min_seen, "tripped": srv.guard.tripped, "limit_mib": MIN_FREE_MIB,
                "server_vram_at_ready_mib": after_ready[0][2] if after_ready else None,
                "server_vram_max_mib": max((x[2] for x in after_ready), default=None),
                "server_vram_growth_after_ready_mib": (max(x[2] for x in after_ready) - after_ready[0][2])
                if after_ready else None,
                "free_at_ready_mib": after_ready[0][1] if after_ready else None,
            }
            if srv.guard.tripped:
                result["ok"] = False
            result["stderr_tail"] = Path(srv.stderr).read_text(errors="ignore")[-6000:]
        (RESULTS / f"{label}.json").write_text(json.dumps(result, indent=1, default=str))
        print(f"[{label}] wrote {RESULTS / (label + '.json')}", flush=True)
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
