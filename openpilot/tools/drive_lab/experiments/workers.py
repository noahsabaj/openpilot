"""Run one simulated world per process, forked from a parent that has already loaded everything shared.

MetaDrive keeps about 130 MB from every closed world, so long-lived workers grow.
Fresh processes do not, but each would load PyTorch, MetaDrive and the detector again.
Forking after those loads shares them between all workers. The parent never opens a
graphics context or starts a thread pool, because neither survives a fork.
"""

from __future__ import annotations

import gc
import os
import sys
import time
import traceback
from pathlib import Path


def memory_mb():
    """Memory only this process holds, and its own peak including shared pages."""
    import resource

    private = 0
    with open("/proc/self/smaps_rollup") as f:
        for line in f:
            if line.startswith(("Private_Clean:", "Private_Dirty:")):
                private += int(line.split()[1])
    return private // 1024, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def held_mb(pid):
    """Memory that would be freed if this process exited: its private pages."""
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            return sum(int(line.split()[1]) for line in f if line.startswith("Private_")) // 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return 0


def each(tasks, work, jobs, logs, *, limit_s=900, usage=None):
    """Call work(task) in a forked child per task, `jobs` at a time. Returns the names that failed."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("forked workers need Linux")
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    gc.collect()
    gc.freeze()
    waiting, running, failed, sampled = list(tasks), {}, [], 0.0
    while waiting or running:
        while waiting and len(running) < jobs:
            name, task = waiting.pop(0)
            sys.stdout.flush()
            sys.stderr.flush()
            pid = os.fork()
            if pid == 0:
                code = 1
                gc.disable()  # one world, then exit: nothing worth collecting
                try:
                    fd = os.open(logs / f"{name}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                    os.dup2(fd, 1)
                    os.dup2(fd, 2)
                    # If memory ever runs out, lose one simulation rather than something else on the machine.
                    with open("/proc/self/oom_score_adj", "w") as f:
                        f.write("900")
                    work(task)
                    code = 0
                except BaseException:
                    traceback.print_exc()
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(code)
            running[pid] = (name, time.monotonic())
        pid, status = os.waitpid(-1, os.WNOHANG)
        if pid in running:
            name, _ = running.pop(pid)
            if status:
                failed.append(name)
                print("FAILED", name, "status", status, flush=True)
            continue
        if usage is not None and time.monotonic() - sampled > 0.2:
            sampled = time.monotonic()
            held = {child: held_mb(child) for child in running}
            for child, (name, _) in running.items():
                usage.setdefault(name, []).append(held[child])
            usage.setdefault("all", []).append(sum(held.values()))
        for child, (name, start) in running.items():
            if time.monotonic() - start > limit_s:
                print("TIMEOUT", name, flush=True)
                os.kill(child, 9)
        time.sleep(0.05)
    return failed
