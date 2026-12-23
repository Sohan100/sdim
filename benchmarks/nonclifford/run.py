"""
Times the tools on the circuits of `circuits.py` and `records.py`, one JSON line per cell.

    python run.py --tools tools.json --out results.jsonl --threads 1

`tools.json` maps a label to {"python": path, "adapter": name, "env": {...}}. Every measurement
is a fresh process of one tool, pinned to as many CPUs as `--threads`. Two kinds of process run,
each in both orders of the tools.

* "first": parse the text, compile it, draw one shot, then draw the large batch once. Gives the
  steps parse, compile, first_shot (compile and one shot) and, from the whole process, peak
  memory. Five processes per order.
* "warm": compile once and time the prepared sampler at 1, 1,000 and 1,000,000 shots, and with
  every detector post-selected. Five samples per order.

Before any of them, one process per tool and circuit fills the compile caches kept on disk.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "grid"))

LARGE = 1_000_000
# Large batches of records that would not fit in memory are smaller, for every tool alike.
RECORD_LARGE = {"surface_d11_q3": 100_000, "surface_d11_q65537": 100_000}
TIMEOUT = 900


def load(kind: str, adapter: str, circuit: str, file: str | None = None):
    """(adapter object, the input of its compile)"""
    if kind == "records":
        from records import RECORD_ADAPTERS, RECORD_CIRCUITS
        return RECORD_ADAPTERS[adapter](), RECORD_CIRCUITS[circuit]()
    from circuits import CIRCUITS
    from tools import ADAPTERS
    return ADAPTERS[adapter](), Path(file).read_text() if file else CIRCUITS[circuit][1]()


def error_of(e: Exception) -> dict:
    return {"status": "not supported", "reason": f"{type(e).__name__}: {e}"[:200]}


def worker(job: dict) -> None:
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cpus[-job["threads"]:])
    from worker import _status_mb, measure, measure_each, reset_peak
    from api import Case

    kind, mode, threads = job["kind"], job["mode"], job["threads"]
    large = RECORD_LARGE.get(job["circuit"], LARGE) if kind == "records" else LARGE
    adapter, source = load(kind, job["adapter"], job["circuit"], job.get("file"))
    out.write(json.dumps({"event": "hello", "versions": adapter.versions()}) + "\n")

    def emit(step, batch, **record):
        out.write(json.dumps({"event": "result", "step": step, "batch": batch, **record}) + "\n")

    def draw(sampler, shots, post=False):
        if kind == "records":
            return adapter.sample(sampler, shots)
        return (adapter.postsample if post else adapter.sample)(sampler, shots, threads)

    if mode in ("first", "cache"):
        clock = time.perf_counter
        try:
            if kind == "t":
                t = clock()
                adapter.parse(source)
                emit("parse", None, status="ok", values=[clock() - t])
            t = clock()
            sampler = adapter.compile(source)
            t_compile = clock() - t
            draw(sampler, 1)
            t_first = clock() - t
            emit("compile", None, status="ok", values=[t_compile])
            emit("first_shot", None, status="ok", values=[t_first])
            draw(sampler, large)
            if kind == "t":
                draw(adapter.compile(source, postselect=True), large, post=True)
            emit("memory", large, status="ok", peaks=[_status_mb("VmHWM")])
        except Exception as e:
            emit("first_shot", None, **error_of(e))
        return

    cells = [("sample", 1), ("sample", 1000), ("sample", large)]
    if kind == "t":
        cells.append(("postselect", large))
    samplers = {}
    for step, batch in cells:
        post = step == "postselect"
        try:
            if post not in samplers:
                samplers[post] = adapter.compile(source, postselect=True) if post else adapter.compile(source)
            sampler = samplers[post]
            case = Case(lambda: draw(sampler, batch, post))
            record = {}
            if batch == 1:
                # Some samplers draw shots ahead, so the mean over many calls is the cost.
                case.run()
                t = time.perf_counter()
                case.run()
                once = time.perf_counter() - t
                calls = max(256, min(8192, math.ceil(2.0 / max(once, 1e-7))))
                if once > 0.05:
                    calls = 40
                values, middle = measure_each(case, calls)
                record["call_median"] = middle
            else:
                reset_peak()
                values, calls = measure(case, 5, False)
            emit(step, batch, status="ok", values=[v / batch for v in values], calls=calls)
        except Exception as e:
            emit(step, batch, **error_of(e))


def run_process(tool: dict, job: dict):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        env[name] = str(job["threads"])
    env.update(tool.get("env", {}))
    try:
        proc = subprocess.run([tool["python"], "-P", str(HERE / "run.py"), "--worker"], input=json.dumps(job),
                              capture_output=True, text=True, env=env, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return [{"step": "all", "batch": None, "status": "timeout"}], {}
    records, versions = [], {}
    for line in proc.stdout.splitlines():
        event = json.loads(line)
        if event["event"] == "hello":
            versions = event["versions"]
        else:
            records.append(event)
    if proc.returncode:
        records.append({"step": "all", "batch": None, "status": "crashed", "reason": proc.stderr[-300:]})
    return records, versions


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--tools")
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--circuits")
    ap.add_argument("--stim", action="append", default=[], metavar="NAME=PATH",
                    help="time this Stim file under this name, instead of the circuits of circuits.py")
    ap.add_argument("--kind", choices=("t", "records"), default="t")
    ap.add_argument("--modes", default="first,warm")
    ap.add_argument("--repeats", type=int, default=5, help="first processes per order")
    args = ap.parse_args()
    if args.worker:
        worker(json.loads(sys.stdin.read()))
        return
    tools = json.loads(Path(args.tools).read_text())
    if args.kind == "records":
        from records import RECORD_CIRCUITS as known
    else:
        from circuits import CIRCUITS as known
    files = dict(item.split("=", 1) for item in args.stim)
    names = args.circuits.split(",") if args.circuits else list(files or known)
    seen = set()
    with open(args.out, "a") as out:
        def write(obj):
            out.write(json.dumps(obj) + "\n")
            out.flush()

        def run(label, circuit, mode, order, keep=True):
            job = {"kind": args.kind, "adapter": tools[label]["adapter"], "circuit": circuit, "mode": mode,
                   "threads": args.threads, "file": files.get(circuit)}
            records, versions = run_process(tools[label], job)
            if versions and label not in seen:
                seen.add(label)
                write({"event": "versions", "tool": label, "versions": versions})
            if keep:
                for r in records:
                    r.pop("event", None)
                    write({"event": "cell", "tool": label, "circuit": circuit, "order": order,
                           "threads": args.threads, "mode": mode, **r})

        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
        write({"event": "header", "cpu": cpu, "cores": os.cpu_count(), "platform": platform.platform(),
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "circuits": names})
        labels = list(tools)
        for circuit in names:
            print(circuit, time.strftime("%H:%M:%S", time.gmtime()), file=sys.stderr, flush=True)
            for label in labels:
                run(label, circuit, "cache", 0, keep=False)
            modes = args.modes.split(",")
            if "first" in modes:
                for order in (0, 1):
                    for _ in range(args.repeats):
                        for label in labels if order == 0 else labels[::-1]:
                            run(label, circuit, "first", order)
            if "warm" in modes:
                for order in (0, 1):
                    for label in labels if order == 0 else labels[::-1]:
                        run(label, circuit, "warm", order)


if __name__ == "__main__":
    main()
