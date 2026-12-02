"""Deterministic parallel execution of independent experiment tasks.

`run_tasks(fn, tasks, workers)` evaluates fn(task) for every task in worker
processes and returns the results in task order; `iter_tasks` yields them as
they complete, for experiments that save each result. Every task carries its own
seed, so the results do not depend on the number of workers or on the order
in which tasks finish. Each worker runs single-threaded numerical libraries:
the exact solver is single-threaded and parallelism comes from tasks.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import concurrent.futures as cf  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402


def default_workers() -> int:
    """Workers from CERTGEN_WORKERS, else half the logical processors."""
    env = os.environ.get("CERTGEN_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, (os.cpu_count() or 2) // 2)


def _init(path):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    for p in path:
        if p not in sys.path:
            sys.path.insert(0, p)


def iter_tasks(fn, tasks, workers=None, label="", progress_every=0):
    """Yield (index, fn(task)) as tasks complete, in completion order.

    A task that raises is reported with its traceback and skipped; once every
    other task has completed, RuntimeError names the failed tasks. A caller
    that saves each result as it arrives therefore keeps every completed
    result when a task fails, and a resumable experiment repeats only the
    failed tasks.
    """
    tasks = list(tasks)
    workers = default_workers() if workers is None else int(workers)
    failed = []
    t0, done = time.time(), 0

    def report(i):
        print(f"  {label} task {tasks[i]!r} failed:", file=sys.stderr, flush=True)
        traceback.print_exc()
        failed.append(i)

    def progress():
        if progress_every and done % progress_every == 0:
            print(f"  {label} {done}/{len(tasks)} tasks, {time.time() - t0:.0f}s",
                  flush=True)

    if workers <= 1 or len(tasks) <= 1:
        for i, t in enumerate(tasks):
            try:
                r = fn(t)
            except Exception:
                report(i)
                continue
            done += 1
            progress()
            yield i, r
    else:
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                    initializer=_init, initargs=(list(sys.path),)) as ex:
            futs = {ex.submit(fn, t): i for i, t in enumerate(tasks)}
            for f in cf.as_completed(futs):
                i = futs[f]
                try:
                    r = f.result()
                except Exception:
                    report(i)
                    continue
                done += 1
                progress()
                yield i, r
    if failed:
        names = ", ".join(repr(tasks[i]) for i in failed[:10])
        raise RuntimeError(f"{len(failed)} of {len(tasks)} {label or 'tasks'} failed: "
                           f"{names}{' ...' if len(failed) > 10 else ''}")


def run_tasks(fn, tasks, workers=None, label="", progress_every=0):
    """[fn(t) for t in tasks], computed in `workers` processes (spawn).

    Results are returned only when every task has completed; long experiments
    that checkpoint use iter_tasks."""
    tasks = list(tasks)
    out = [None] * len(tasks)
    for i, r in iter_tasks(fn, tasks, workers, label, progress_every):
        out[i] = r
    return out
