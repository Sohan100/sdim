"""
Checks and times the cells of cells.py for sdim, Stim and ultsim.

    python run.py --python sdim=P --python stim=P --python ultsim=P --ultsim DIR --work DIR --check --out checks.jsonl
    python run.py ... --checks checks.jsonl --out times.jsonl [--threads 1,4]

`--python` names the interpreter of each tool's own environment, `--ultsim` the folder of its
source (built there by its first import) and `--work` a scratch folder for the circuit texts.
A tool without an interpreter is left out. `sdim-avx2` is sdim with its compiled kernels and numba held to AVX2. A check runs in the Python
that runs this file, which needs Stim. Timing takes only the cells whose check passed, and both
files are appended to, so a stopped run goes on where it was.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))

from cells import cells, circuit_text, pauli_string  # noqa: E402

# sdim-symbols and sdim-batched are later branches of sdim, run when their interpreter is named.
TOOLS = ("sdim", "sdim-avx2", "sdim-symbols", "sdim-batched", "sdim-direct", "sdim-direct-signs",
         "sdim-one-shot", "stim",
         "ultsim")
AVX2 = {"SDIM_NATIVE_ISA": "avx2", "NUMBA_CPU_NAME": "haswell"}
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "ULTSIM_THREADS")
SEED = 12345
REPEATS = 5


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--python", action="append", required=True, metavar="TOOL=PATH")
    ap.add_argument("--ultsim", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--checks", help="the file --check wrote")
    ap.add_argument("--threads", default="1")
    ap.add_argument("--cells", help="patterns of cell or cell:op, comma separated, as in generators-*,measure-3000:oneshot")
    ap.add_argument("--max-size", type=int, help="leave out larger cells")
    ap.add_argument("--slow", type=float, default=10.0, help="no prepared call after a new one this long")
    ap.add_argument("--timeout", type=float, default=1800.0)
    return ap.parse_args()


def circuit_file(work: Path, family: str, size: int) -> tuple[Path, int]:
    path, meta = work / f"{family}-{size}.stim", work / f"{family}-{size}.n"
    if not meta.exists():
        text, n = circuit_text(family, size)
        path.write_text(text)
        meta.write_text(str(n))
    return path, int(meta.read_text())


def spawn(args, pythons, tool: str, job: dict, threads: int) -> dict:
    env = dict(os.environ, PYTHONSAFEPATH="1", PYTHONHASHSEED="0")
    env.pop("PYTHONPATH", None)
    env.update({name: str(threads) for name in THREAD_ENV})
    base = tool
    if tool == "sdim-avx2":
        env.update(AVX2)
        base = "sdim"
    job_file = Path(args.work) / "job.json"
    job_file.write_text(json.dumps({**job, "tool": base, "threads": threads, "ultsim": args.ultsim,
                                    "slow": args.slow}))
    try:
        done = subprocess.run([pythons[base], str(HERE / "worker.py"), str(job_file)], env=env,
                              capture_output=True, text=True, timeout=args.timeout, cwd=args.work)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "reason": f"over {args.timeout:g} s"}
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"status": "crashed", "reason": f"exit {done.returncode}: {done.stderr[-300:]}"}


def present(pythons) -> list[str]:
    return [t for t in TOOLS if t.replace("-avx2", "") in pythons]


def read(path) -> list[dict]:
    if path and Path(path).exists():
        return [json.loads(line) for line in open(path)]
    return []


def main() -> None:
    args = parse()
    pythons = dict(item.split("=", 1) for item in args.python)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    patterns = args.cells.split(",") if args.cells else ["*"]
    chosen = [c for c in cells() if any(fnmatchcase(c[0], p) or fnmatchcase(f"{c[0]}:{c[3]}", p) for p in patterns)]
    chosen = [c for c in chosen if not args.max_size or c[2] <= args.max_size]
    out = open(args.out, "a")

    def write(record):
        out.write(json.dumps(record) + "\n")
        out.flush()

    if args.check:
        check(args, pythons, work, chosen, write)
    else:
        times(args, pythons, work, chosen, write)


def check(args, pythons, work, chosen, write) -> None:
    import check as judge

    done = {(r["cell"], r["op"], r["tool"]) for r in read(args.out)}
    laws: dict = {}
    for name, family, size, op in chosen:
        path, n = circuit_file(work, family, size)
        for tool in present(pythons):
            if (name, op, tool) in done:
                continue
            npz = work / "check.npz"
            npz.unlink(missing_ok=True)
            start = time.time()
            job = {"circuit": str(path), "n": n, "op": op, "seed": SEED, "check": str(npz), "draws": 8}
            record = spawn(args, pythons, tool, job, 1)
            if record["status"] == "ok":
                text = path.read_text()
                data = np.load(npz)
                if op == "pauli":
                    verdict = judge.check_pauli(text, data, pauli_string(n))
                elif op in ("gates", "generators"):
                    verdict = judge.check_generators(text, data, n)
                else:
                    law = laws.get(name)
                    verdict, laws[name] = judge.check_records(text, data, law, op != "oneshot")
                record = {"status": "ok" if verdict == "ok" else "disagrees", "reason": verdict}
            record.update(cell=name, op=op, tool=tool, seconds=round(time.time() - start, 1))
            write(record)
            print(name, op, tool, record["status"], record.get("reason", ""), record["seconds"],
                  file=sys.stderr, flush=True)


def times(args, pythons, work, chosen, write) -> None:
    verdicts = {(r["cell"], r["op"], r["tool"]): r["status"] for r in read(args.checks)}
    done = {(r["cell"], r["op"], r["tool"], r["threads"], r["order"], r["repeat"]) for r in read(args.out)}
    # A first call of each tool and op, so that numba's disk cache is filled before anything counts.
    for tool in present(pythons):
        for name, family, size, op in chosen:
            if verdicts.get((name, op, tool)) == "ok" and name == next(c[0] for c in chosen if c[3] == op):
                path, n = circuit_file(work, family, size)
                spawn(args, pythons, tool, {"circuit": str(path), "n": n, "op": op, "seed": SEED}, 1)
    for threads in (int(t) for t in args.threads.split(",")):
        for name, family, size, op in chosen:
            tools = [t for t in present(pythons) if verdicts.get((name, op, t)) == "ok"]
            if not tools:
                continue
            path, n = circuit_file(work, family, size)
            job = {"circuit": str(path), "n": n, "op": op, "seed": SEED}
            stop: set = set()
            slow: set = set()
            for order in (0, 1):
                for repeat in range(REPEATS):
                    for tool in (tools if order == 0 else tools[::-1]):
                        # A tool over 30 s a call is timed once in each order.
                        if (name, op, tool, threads, order, repeat) in done or tool in stop or (
                                tool in slow and repeat):
                            continue
                        record = spawn(args, pythons, tool, job, threads)
                        versions = record.pop("versions", None)
                        record.update(cell=name, op=op, tool=tool, threads=threads, order=order, repeat=repeat,
                                      versions=versions)
                        write(record)
                        if record["status"] != "ok":
                            stop.add(tool)
                        elif record["new"] > 30:
                            slow.add(tool)
            print(time.strftime("%H:%M:%S", time.gmtime()), name, op, threads, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
