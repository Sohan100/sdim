"""
Times the grid and appends one JSON line per cell to a results file.

    python benchmarks/grid/run.py --set quick --out quick.jsonl
    python benchmarks/grid/run.py --set section1 --out s1.jsonl
    python benchmarks/grid/run.py --set full --mode first --out first.jsonl

Each tool runs in its own Python, given by its environment variable or by --python TOOL=PATH; a
tool without one gets "unavailable" records. For every circuit and every run order one process
per tool runs that tool's cells (mode "warm"), in the order sdim first, then the others, and in
the second order the reverse. Mode "first" starts a new process for every call, so each time is
the first one of its process. A separate process reads the versions before timing each tool.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Python's safe-path mode omits the script directory, including our own grid modules.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "compare"))

from cells import CIRCUITS, GROWN, INT64, OUTPUTS, SETS, cells, circuits_of  # noqa: E402
from worker import load_tool  # noqa: E402

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")
PROTOCOL = 1


def tools() -> dict:
    """The tool modules in tools/, the reference one first, then by name."""
    found = [(path, load_tool(path)) for path in sorted((HERE / "tools").glob("*.py"))]
    found.sort(key=lambda item: (not item[1].REFERENCE, item[1].NAME))
    return {module.NAME: (path, module) for path, module in found}


def python_of(module, given: dict) -> str | None:
    if module.NAME in given:
        return given[module.NAME]
    for name in module.PYTHON_ENV:
        if os.environ.get(name):
            return os.environ[name]
    return sys.executable if module.REFERENCE else None


def run_order(names, order: int) -> list:
    """Order 0 is as given (the reference tool first), order 1 the reverse."""
    return list(names) if order % 2 == 0 else list(names)[::-1]


def _simd() -> str:
    """The vector instruction sets of this CPU that a tool might use, "" where unknown."""
    wanted = ("sse2", "sse4_2", "avx", "avx2", "bmi2", "avx512f", "avx512bw", "avx512vl", "neon", "asimd")
    try:
        with open("/proc/cpuinfo") as f:
            flags = next(line for line in f if line.startswith(("flags", "Features"))).split()
    except (OSError, StopIteration):
        return ""
    return " ".join(name for name in wanted if name in flags)


def machine() -> dict:
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    return {"simd": _simd(), "cpu": cpu, "cores": os.cpu_count(), "platform": platform.platform(), "load": load}


def drop_page_cache(control: str = "/proc/sys/vm/drop_caches") -> str:
    """
    Empties the page cache, and says whether it did. A first call's peak memory and time depend on
    how the cache holds the libraries it loads: two copies of the same numpy were 10 MiB apart
    until the cache was dropped. It needs root on Linux, and changes nothing on disk.
    """
    try:
        os.sync()
        with open(control, "w") as f:
            f.write("3\n")
    except (AttributeError, OSError) as e:
        return f"kept: {type(e).__name__}"
    return "dropped"


def version_probe(python: str, tool_path: Path, job: dict, timeout: float, env: dict) -> dict:
    """Get metadata in the tool environment before starting any timed workers."""
    request = {key: job[key] for key in ("repo", "threads", "seed")}
    try:
        probe = subprocess.run([python, str(HERE / "worker.py"), str(tool_path), "--versions"],
                               input=json.dumps(request), text=True, env=env, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"event": "hello", "versions": {}, "error": f"version query exceeded {timeout:g} s"}
    if probe.returncode:
        return {"event": "hello", "versions": {}, "error": f"version query exited {probe.returncode}"}
    result = json.loads(probe.stdout)
    if not isinstance(result, dict) or result.get("event") != "hello" or not isinstance(result.get("versions"), dict):
        raise ValueError("unexpected version response")
    detail = result.get("error") if "error" in result else result.get("python")
    if not isinstance(detail, str) or not detail.strip():
        raise ValueError("unexpected version response")
    return result


def run_worker(python: str, tool_path: Path, job: dict, timeout: float, *, metadata=None):
    """
    The records of one worker, one per cell of the job, and its hello. A cell that runs past
    `timeout` seconds gets "over the limit", with the last time it gave, a process that dies gets "crashed", and the cells after
    either one run in a new process.
    """
    env = dict(os.environ)
    for name in THREAD_ENV:
        env[name] = str(job["threads"])
    env.pop("PYTHONPATH", None)
    if metadata is None:
        metadata = {}
    key = python, tool_path, job["repo"], job["threads"], job["seed"]
    if key not in metadata:
        metadata[key] = version_probe(python, tool_path, job, timeout, env)
    job = {**job, "version_event": metadata[key]}
    todo = [tuple(c) for c in job["cells"]]
    hello, records = None, []
    while todo:
        proc = subprocess.Popen([python, str(HERE / "worker.py"), str(tool_path)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        lines, errors = queue.Queue(), []
        reader = threading.Thread(target=lambda: [lines.put(ln) for ln in proc.stdout] + [lines.put(None)],
                                  daemon=True)
        drain = threading.Thread(target=lambda: errors.extend(proc.stderr), daemon=True)
        reader.start()
        drain.start()
        proc.stdin.write(json.dumps({**job, "cells": todo}))
        proc.stdin.close()
        failed, last = None, None
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = lines.get(timeout=max(deadline - time.monotonic(), 0.001))
            except queue.Empty:
                proc.kill()
                failed = ("over the limit", f"over the limit: no result within {timeout:g} s")
                break
            if line is None:
                break
            event = json.loads(line)
            if event["event"] == "last":
                last = event["seconds"]
                continue
            if event["event"] == "start":
                last = None
            deadline = time.monotonic() + timeout
            if event["event"] == "hello":
                hello = hello or event
            elif event["event"] == "result":
                records.append(event)
                todo.pop(0)
            elif event["event"] == "done":
                break
        proc.wait()
        drain.join(timeout=5)
        if todo:
            status, reason = failed or ("crashed", f"exit {proc.returncode}: " + "".join(errors[-3:])[-400:])
            step, batch, output = todo.pop(0)
            records.append({"event": "result", "step": step, "batch": batch, "output": output,
                            "status": status, "reason": reason, **({} if last is None else {"last": last})})
    return records, hello


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", dest="set_name", choices=SETS, default="quick")
    ap.add_argument("--circuits", help="names from cells.py, comma separated, instead of --set")
    ap.add_argument("--steps", help="comma separated")
    ap.add_argument("--batches", help=f"comma separated shot counts, or '{GROWN}'")
    ap.add_argument("--outputs", default=",".join(OUTPUTS + (INT64,)))
    ap.add_argument("--tools", help="comma separated; the default is every file in tools/")
    ap.add_argument("--python", action="append", default=[], metavar="TOOL=PATH")
    ap.add_argument("--mode", choices=("warm", "first"), default="warm")
    ap.add_argument("--orders", type=int, default=2, choices=(1, 2))
    ap.add_argument("--repeats", type=int, default=5, help="timed samples, or processes in mode first")
    ap.add_argument("--threads", default="1", help="comma separated thread counts")
    ap.add_argument("--one-shot-calls", type=int, default=20000,
                    help="calls of a shot step at one shot, each timed by itself")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-gb", type=float, default=2.0, help="largest output of a call")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds for a cell, set-up included")
    ap.add_argument("--rep-limit", type=float, default=60.0, help="seconds for a repetition of a cell")
    ap.add_argument("--sdim-repo", default=str(HERE.parents[1]), help="the sdim checkout to time")
    ap.add_argument("--out", required=True, help="JSON lines file, appended to")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    names = args.circuits.split(",") if args.circuits else circuits_of(args.set_name)
    unknown = [n for n in names if n not in CIRCUITS]
    if unknown:
        raise SystemExit(f"unknown circuits {unknown}")
    batches = None
    if args.batches:
        batches = [b if b == GROWN else int(b) for b in args.batches.split(",")]
    found = tools()
    chosen = args.tools.split(",") if args.tools else list(found)
    chosen = [n for n in found if n in chosen]
    given = dict(item.split("=", 1) for item in args.python)
    repo = str(Path(args.sdim_repo).resolve())
    hellos: dict = {}
    metadata: dict = {}

    out = open(args.out, "a")

    def write(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    header = {"event": "header", "protocol": PROTOCOL, "machine": machine(), "mode": args.mode,
              "argv": sys.argv[1:], "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.mode == "first":
        header["page_cache"] = drop_page_cache()
        # Each tool's package is read back once, so that no timed process is the one that reads the disk.
        for name in chosen:
            path, module = found[name]
            if python_of(module, given):
                run_worker(python_of(module, given), path,
                           {"spec": CIRCUITS[names[0]]["spec"], "mode": "warm", "repeats": 1, "seed": args.seed,
                            "threads": 1, "max_gb": args.max_gb, "repo": repo, "cells": []}, args.timeout,
                           metadata=metadata)
    write(header)

    def store(tool, circuit, order, threads, records, hello):
        if hello and tool not in hellos:
            hellos[tool] = hello
            write({"event": "versions", "tool": tool, "python": hello.get("python"),
                   "versions": hello.get("versions")})
        for r in records:
            r.pop("event", None)
            write({"event": "cell", "tool": tool, "circuit": circuit, "order": order, "threads": threads,
                   "mode": args.mode, **r})

    for threads in (int(t) for t in args.threads.split(",")):
        for circuit in names:
            todo = cells([circuit], steps=args.steps.split(",") if args.steps else None, batches=batches,
                         outputs=args.outputs.split(","))
            todo = [(step, batch, output) for _, step, batch, output in todo]
            job = {"spec": CIRCUITS[circuit]["spec"], "mode": args.mode, "repeats": args.repeats,
                   "seed": args.seed, "threads": threads, "max_gb": args.max_gb, "repo": repo,
                   "one_shot_calls": args.one_shot_calls,
                   "rep_limit": args.rep_limit, "cell_limit": args.timeout}
            available = [n for n in chosen if python_of(found[n][1], given)]
            for name in chosen:
                if name not in available:
                    store(name, circuit, 0, threads, [
                        {"step": s, "batch": b, "output": o, "status": "unavailable",
                         "reason": f"set {found[name][1].PYTHON_ENV[0]} or --python {name}=PATH"}
                        for s, b, o in todo], None)
            # int64 is the reference's own default, so only it runs those cells.
            mine = {name: [c for c in todo if c[2] != INT64 or found[name][1].REFERENCE] for name in available}
            for order in range(args.orders):
                print(f"{circuit} threads={threads} order={order}", file=sys.stderr, flush=True)
                if args.mode == "warm":
                    for name in run_order(available, order):
                        path, module = found[name]
                        records, hello = run_worker(python_of(module, given), path, {**job, "cells": mine[name]},
                                                    args.timeout, metadata=metadata)
                        store(name, circuit, order, threads, records, hello)
                    continue
                for cell in todo:
                    values = {name: {"values": [], "peaks": [], "added": []} for name in available}
                    last = {}
                    for _ in range(args.repeats):
                        for name in run_order(available, order):
                            if cell not in mine[name] or (name in last and last[name]["status"] != "ok"):
                                continue
                            path, module = found[name]
                            records, hello = run_worker(python_of(module, given), path,
                                                        {**job, "cells": [cell]}, args.timeout,
                                                        metadata=metadata)
                            last[name] = records[0]
                            for field, found_so_far in values[name].items():
                                found_so_far += records[0].get(field, [])
                            if hello and name not in hellos:
                                store(name, circuit, order, threads, [], hello)
                    for name, record in last.items():
                        if record["status"] == "ok":
                            record.update({k: v for k, v in values[name].items() if v})
                        store(name, circuit, order, threads, [record], None)
    out.close()


if __name__ == "__main__":
    main()
