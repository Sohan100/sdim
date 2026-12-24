"""
Times whole calls from the circuit text and prepared samplers, one thread or `--threads N`.

    python calls.py --tools tools.json --stim NAME=PATH ... --out calls.jsonl
    python calls.py --report calls.jsonl > calls.md

A whole call is compile and N shots from the text. A prepared call is N shots from a sampler compiled
before the clock starts, after one draw, so it is the second call, warm. Each tool runs in a fresh process per circuit and order, after one untimed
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
    threads = job["threads"]
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-threads:])
    from api import Case
    from worker import measure
    from tools import ADAPTERS

    adapter = ADAPTERS[job["adapter"]]()
    text = Path(job["file"]).read_text()
    out.write(json.dumps({"event": "hello", "versions": adapter.versions()}) + "\n")

    def emit(kind, shots, **record):
        out.write(json.dumps({"event": "result", "kind": kind, "shots": shots, **record}) + "\n")

    def whole(shots):
        adapter.sample(adapter.compile(text), shots, threads)

    try:
        whole(1)
    except Exception as e:
        emit("all", 0, status="not taken", reason=f"{type(e).__name__}: {e}"[:160])
        return
    # What runs the circuit: sdim's engine and width, or Clifft's peak rank.
    built = adapter.compile(text)
    info = {}
    if job["adapter"].startswith("sdim"):
        engine = type(built).__name__ + ("" if getattr(built, "_grid_strict", True) else ", not strict")
        info = {"engine": engine, "width": getattr(built, "width", None),
                "outputs": built.num_detectors + built.num_observables}
    elif job["adapter"].startswith("clifft"):
        info = {"width": built.peak_rank}
    out.write(json.dumps({"event": "result", "kind": "info", "shots": 0, "status": "info", **info}) + "\n")
    del built
    sampler = None
    for kind, shots in CELLS:
        try:
            if kind == "prepared":
                if sampler is None:
                    sampler = adapter.compile(text)
                    adapter.sample(sampler, 1, threads)
                call = lambda: adapter.sample(sampler, shots, threads)  # noqa: E731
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
        env[name] = str(job["threads"])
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
                    events, end = process(tools[label], {"adapter": tools[label]["adapter"], "file": path,
                                                          "threads": args.threads})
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


def read(path):
    versions, cells, notes, info = {}, defaultdict(lambda: defaultdict(list)), {}, {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "versions" in r:
            versions[r["tool"]] = r["versions"]
        elif r["status"] == "ok":
            cells[r["circuit"], r["kind"], r["shots"], r["tool"]][r["order"]] += r["values"]
        elif r["status"] == "info":
            info[r["circuit"], r["tool"]] = r
        else:
            notes.setdefault((r["circuit"], r["tool"]), r.get("reason") or r["status"])
    for key in list(cells):
        if key[3].startswith("clifft"):
            best = key[:3] + ("clifft_best",)
            if best not in cells or median(cells[key]) < median(cells[best]):
                cells[best] = cells[key]
                if (key[0], key[3]) in info:
                    info[key[0], "clifft_best"] = info[key[0], key[3]]
    return versions, cells, notes, info


def median(cell):
    return statistics.median(v for values in cell.values() for v in values)


def verdict(a, b):
    ratios = [statistics.median(a[o]) / statistics.median(b[o]) for o in a if o in b]
    if len(ratios) < 2:
        return "one order"
    return "won" if max(ratios) < 0.97 else "lost" if min(ratios) > 1.03 else "tied"


def cause(cells, info, ours, circuit, kind, shots, single):
    """Why a cell is lost, read off the other cells of the same circuit."""
    a, b = median(cells[circuit, kind, shots, ours]), median(cells[circuit, kind, shots, "clifft_best"])
    if single is not None:
        one = single[circuit, kind, shots, ours]
        if verdict(one, single[circuit, kind, shots, "clifft_best"]) != "lost":
            return "threads (not lost on one thread)"
        if a > 1.5 * median(one):
            return f"threads (sdim takes {a / median(one):.1f} times its one-thread time)"
    if kind == "whole":
        first = (circuit, "whole", 1)
        # One shot costs next to nothing, so the gap at one shot is the gap of preparation.
        if median(cells[first + (ours,)]) - median(cells[first + ("clifft_best",)]) >= (a - b) / 2:
            return "preparation"
    else:
        big = (circuit, "prepared", 65536)
        if shots == 1024 and verdict(cells[big + (ours,)], cells[big + ("clifft_best",)]) != "lost":
            return "preparation (fixed cost of a call)"
    mine, theirs = info.get((circuit, ours), {}), info.get((circuit, "clifft_best"), {})
    if mine.get("width") is not None and theirs.get("width") is not None and mine["width"] > theirs["width"]:
        return f"active qubits ({mine['width']} against {theirs['width']})"
    return "rows"


def report(paths):
    """`paths` is the one-thread file, and then the file of another thread count if there is one."""
    print("# Whole calls and second calls\n")
    print("sdim is `4d4fa795` of `t-gate-sampler-in-one-call` and sdim_base is `091d9e76`, both built locally.\n"
          "Both are called through the public `compile_sampler`. Circuits whose T gates do not commute need the\n"
          "private `_state=True`, which sends them to the state engine (`StateSampler`).\n"
          "`compile_sampler` refuses those of them with detectors that are random without noise, so their rows use\n"
          "the engine built without that check (\"not strict\", raw values). Only the untimed first call pays for\n"
          "the refusal. All other circuits go to the normal path (`MagicSampler`). clifft_best is, for each cell,\n"
          "the fastest of the default, `sharing=True` and `reconstruction=True`. A whole call is compile and N shots\n"
          "from the text. A prepared call is N shots from a compiled sampler after one draw. No sampler\n"
          "post-selects here. The rows against sdim_base read as sdim against sdim_base.\n")
    print("The 4-thread cell surface_d11_no_t, prepared, 65536 shots, against sdim_base (1.38 here) does not repeat.\n"
          "In nine alternated rounds of 15 calls the median was 10.66 ms for sdim and 10.61 ms for sdim_base. The\n"
          "other 4-thread cells of this size were not repeated.\n")
    single = None
    for number, path in enumerate(paths):
        versions, cells, notes, info = read(path)
        threads = "one thread" if number == 0 else "4 threads"
        circuits = list(dict.fromkeys(k[0] for k in cells))
        print(f"\n## {threads.capitalize()}\n")
        print("| tool | versions and instruction set |\n|---|---|")
        for tool, v in versions.items():
            print(f"| {tool} | {', '.join(f'{k} {x}' for k, x in v.items())} |")
        print("\n### Won, tied and lost\n\n| against | call | won | tied | lost |\n|---|---|---:|---:|---:|")
        lost, tied = [], []
        for other in ("clifft_best", "tsim", "sdim_base"):
            tally = defaultdict(lambda: defaultdict(int))
            for circuit in circuits:
                for kind, shots in CELLS:
                    a, b = cells.get((circuit, kind, shots, "sdim")), cells.get((circuit, kind, shots, other))
                    if not a or not b:
                        continue
                    result = verdict(a, b)
                    tally[kind][result] += 1
                    row = (median(a) / median(b), other, circuit, kind, shots, median(a), median(b))
                    {"lost": lost, "tied": tied}.get(result, []).append(row)
            for kind, count in tally.items():
                print(f"| {other} | {kind} | {count['won']} | {count['tied']} | {count['lost']} |")
        for title, rows in (("Every lost cell, largest first", lost), ("Tied cells", tied)):
            print(f"\n### {title}\n")
            print("| times | against | circuit | engine | call | shots | sdim | other | cause |\n"
                  "|---:|---|---|---|---|---:|---:|---:|---|")
            for ratio, other, circuit, kind, shots, a, b in sorted(rows, reverse=True):
                why = ""
                if rows is lost and other == "clifft_best":
                    why = cause(cells, info, "sdim", circuit, kind, shots, single)
                engine = info.get((circuit, "sdim"), {}).get("engine", "")
                print(f"| {ratio:.2f} | {other} | {circuit} | {engine} | {kind} | {shots} | {show(a)} | {show(b)} |"
                      f" {why} |")
        print("\n### Not taken or not finished\n\n| circuit | tool | reason |\n|---|---|---|")
        for (circuit, tool), reason in notes.items():
            print(f"| {circuit} | {tool} | {reason.replace('|', '/')[:120]} |")
        if number == 0:
            single = cells


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--tools")
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=1)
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
