"""
Times whole calls from the circuit text and prepared samplers, one thread.

    python calls.py --tools tools.json --stim NAME=PATH ... --out calls.jsonl
    python calls.py --report calls.jsonl > calls.md

A whole call is compile and N shots from the text. A prepared call is N shots from a sampler compiled
before the clock starts. Each tool runs in a fresh process per circuit and order, after one untimed
whole call. Cells are emitted as they finish, so a timeout keeps the earlier ones. A call over 30 s is
timed once, one over 1 s three times. sdim wins a cell when the ratio of the medians is under 0.97 in
both orders, loses when it is over 1.03 in both, and ties otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "grid"))

CELLS = [("whole", 1), ("whole", 1000), ("prepared", 1024), ("whole", 20000), ("prepared", 65536)]
TIMEOUT = 420


def worker(job):
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-1:])
    from api import Case
    from worker import measure
    from tools import ADAPTERS

    adapter = ADAPTERS[job["adapter"]]()
    text = Path(job["file"]).read_text()
    out.write(json.dumps({"event": "hello", "versions": adapter.versions()}) + "\n")

    def emit(kind, shots, **record):
        out.write(json.dumps({"event": "result", "kind": kind, "shots": shots, **record}) + "\n")

    def whole(shots):
        adapter.sample(adapter.compile(text), shots, 1)

    try:
        whole(1)
    except Exception as e:
        emit("all", 0, status="not taken", reason=f"{type(e).__name__}: {e}"[:160])
        return
    sampler = None
    for kind, shots in CELLS:
        try:
            if kind == "prepared":
                if sampler is None:
                    sampler = adapter.compile(text)
                    adapter.sample(sampler, 1, 1)
                call = lambda: adapter.sample(sampler, shots, 1)  # noqa: E731
            else:
                call = lambda: whole(shots)  # noqa: E731
            t = time.perf_counter()
            call()
            once = time.perf_counter() - t
            if once > 30:
                values = [once]
            elif once > 1:
                values = []
                for _ in range(3):
                    t = time.perf_counter()
                    call()
                    values.append(time.perf_counter() - t)
            else:
                values, _ = measure(Case(call), 5, False)
            emit(kind, shots, status="ok", values=[float(f"{v:.5g}") for v in values])
        except Exception as e:
            emit(kind, shots, status="not taken", reason=f"{type(e).__name__}: {e}"[:160])


def process(tool, job):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        env[name] = "1"
    env.update(tool.get("env", {}))
    try:
        proc = subprocess.run([tool["python"], "-P", str(HERE / "calls.py"), "--worker"], input=json.dumps(job),
                              capture_output=True, text=True, env=env, timeout=TIMEOUT)
        stdout, end = proc.stdout, None if proc.returncode == 0 else f"crashed: {proc.stderr[-200:]}"
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        end = "timeout"
    events = [json.loads(line) for line in stdout.splitlines() if line.endswith("}")]
    return events, end


def run(args):
    tools = json.loads(Path(args.tools).read_text())
    files = dict(item.split("=", 1) for item in args.stim)
    seen = set()
    with open(args.out, "a") as out:
        for circuit, path in files.items():
            print(circuit, time.strftime("%H:%M:%S", time.gmtime()), file=sys.stderr, flush=True)
            for order in (0, 1):
                for label in list(tools) if order == 0 else list(tools)[::-1]:
                    events, end = process(tools[label], {"adapter": tools[label]["adapter"], "file": path})
                    for e in events:
                        if e.pop("event") == "hello":
                            if label not in seen:
                                seen.add(label)
                                out.write(json.dumps({"tool": label, "versions": e["versions"]}) + "\n")
                        else:
                            out.write(json.dumps({"tool": label, "circuit": circuit, "order": order, **e}) + "\n")
                    if end:
                        out.write(json.dumps({"tool": label, "circuit": circuit, "order": order, "kind": "all",
                                              "shots": 0, "status": end}) + "\n")
                    out.flush()


def show(seconds):
    for scale, unit in ((1, "s"), (1e-3, "ms"), (1e-6, "us")):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds / 1e-9:.3g} ns"


def report(path):
    versions, cells, notes = {}, defaultdict(lambda: defaultdict(list)), {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "versions" in r:
            versions[r["tool"]] = r["versions"]
        elif r["status"] == "ok":
            cells[r["circuit"], r["kind"], r["shots"], r["tool"]][r["order"]] += r["values"]
        else:
            notes.setdefault((r["circuit"], r["tool"]), r.get("reason") or r["status"])
    median = lambda c: statistics.median(v for values in c.values() for v in values)  # noqa: E731
    for key in list(cells):
        if key[3].startswith("clifft"):
            best = key[:3] + ("clifft_best",)
            if best not in cells or median(cells[key]) < median(cells[best]):
                cells[best] = cells[key]
    circuits = list(dict.fromkeys(k[0] for k in cells))
    print("# Whole calls and prepared samplers, one thread\n")
    print("sdim_state is `19c0a72f` with `_state=True`, which sends circuits whose T gates do not commute to the\n"
          "state engine. sdim_normal is `546ec4ee`. clifft_best is, for each cell, the fastest of the default,\n"
          "`sharing=True` and `reconstruction=True`. No sampler post-selects here. `OUTPUT_QUBITS` lines are\n"
          "removed from the files for every tool. The law of each sdim build was checked first (`law_calls.md`).\n"
          "Where detectors are random without noise, the state engine reports raw values for them.\n")
    print("| tool | versions and instruction set |\n|---|---|")
    for tool, v in versions.items():
        print(f"| {tool} | {', '.join(f'{k} {x}' for k, x in v.items())} |")
    print("\n## Won, tied and lost\n\n| sdim | against | call | won | tied | lost |\n|---|---|---|---:|---:|---:|")
    lost = []
    for ours in ("sdim_state", "sdim_normal"):
        for other in ("clifft_best", "tsim"):
            tally = defaultdict(lambda: defaultdict(int))
            for circuit in circuits:
                for kind, shots in CELLS:
                    a, b = cells.get((circuit, kind, shots, ours)), cells.get((circuit, kind, shots, other))
                    if not a or not b:
                        continue
                    ratios = [statistics.median(a[o]) / statistics.median(b[o]) for o in a if o in b]
                    verdict = ("one order" if len(ratios) < 2 else "won" if max(ratios) < 0.97
                               else "lost" if min(ratios) > 1.03 else "tied")
                    tally[kind][verdict] += 1
                    if verdict == "lost":
                        lost.append((median(a) / median(b), ours, other, circuit, kind, shots, median(a), median(b)))
            for kind, count in tally.items():
                print(f"| {ours} | {other} | {kind} | {count['won']} | {count['tied']} | {count['lost']} |")
    print("\n## Every lost cell, largest first\n")
    print("| times | sdim | against | circuit | call | shots | sdim | other |\n|---:|---|---|---|---|---:|---:|---:|")
    for ratio, ours, other, circuit, kind, shots, a, b in sorted(lost, reverse=True):
        print(f"| {ratio:.2f} | {ours} | {other} | {circuit} | {kind} | {shots} | {show(a)} | {show(b)} |")
    print("\n## Not taken or not finished\n\n| circuit | tool | reason |\n|---|---|---|")
    for (circuit, tool), reason in notes.items():
        print(f"| {circuit} | {tool} | {reason.replace('|', '/')[:120]} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--report")
    ap.add_argument("--tools")
    ap.add_argument("--out")
    ap.add_argument("--stim", action="append", default=[], metavar="NAME=PATH")
    args = ap.parse_args()
    if args.worker:
        worker(json.loads(sys.stdin.read()))
    elif args.report:
        report(args.report)
    else:
        run(args)


if __name__ == "__main__":
    main()
