#!/usr/bin/env python3
"""Run ninfer-serve under a VRAM watchdog, so the GPU never runs out under the Wayfire session.

  guarded-serve.py NINFER_SERVE [ninfer-serve args...]

- Refuses to start next to another NInfer process on the GPU.
- Checks free VRAM every second (nvidia-smi). Below MIN_FREE_MIB it SIGKILLs the server's process
  group: the server's VRAM is released at once, and the desktop keeps running.
- Ctrl+C / SIGTERM are passed to the server for its graceful stop.
- Exits with the server's exit code; 75 when the watchdog killed it.
Standard library only.
"""
import os
import signal
import subprocess
import sys
import threading
import time

MIN_FREE_MIB = int(os.environ.get("NINFER_GUARD_MIN_FREE_MIB", "1024"))


def smi(query: str) -> str:
    return subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=10).stdout


def free_mib() -> int:
    return int(smi("gpu=memory.free").splitlines()[0])


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    others = [l for l in smi("compute-apps=pid,process_name").splitlines() if "ninfer" in l]
    if others:
        sys.exit(f"guarded-serve: another NInfer process holds the GPU: {others}")
    proc = subprocess.Popen(sys.argv[1:], start_new_session=True)
    tripped = threading.Event()

    def forward(sig, _frame):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGTERM, forward)

    def watch():
        while proc.poll() is None:
            try:
                free = free_mib()
            except Exception:  # noqa: BLE001  (an nvidia-smi hiccup: try again next second)
                time.sleep(1)
                continue
            if free < MIN_FREE_MIB:
                print(f"\nguarded-serve: only {free} MiB of VRAM free (< {MIN_FREE_MIB}); stopping ninfer-serve "
                      f"to protect the desktop session. Close a VRAM-heavy app and start it again.",
                      file=sys.stderr, flush=True)
                tripped.set()
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()
    rc = proc.wait()
    sys.exit(75 if tripped.is_set() else rc)


if __name__ == "__main__":
    main()
