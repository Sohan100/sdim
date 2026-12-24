"""
Times every step of sdim at large sizes, one cell in a process of its own, and appends one JSON line for each.

    python benchmarks/large/run.py --out large.jsonl --python sdim=PY --python stim=PY [--python core=PY]

See README.md for the cells and the columns.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIMES = (2, 3, 65537, 2147483629)
CIRCUIT = ("build", "read_stim", "write_stim", "read_chp", "write_chp", "copy", "join", "pickle")
SHOTS = ("shot_clean", "shot_noisy", "det_1", "det_1024", "det_100000", "rec_1", "rec_1024", "rec_100000")
MODEL = ("dem_build", "dem_folded", "dem_write", "dem_read", "dem_setup", "dem_sample_1", "dem_sample_1024",
         "dem_sample_100000")
DECODE = ("matching_setup", "matching_1", "matching_1000", "union_find_setup", "union_find_1", "union_find_1000")
STEPS = CIRCUIT + SHOTS + MODEL + DECODE
THREADED = {"det_1024", "det_100000", "rec_1024", "rec_100000", "dem_build", "dem_sample_1024", "dem_sample_100000",
            "matching_1000", "union_find_1000", "shot_clean"}
EVENTS = {"det_1", "det_1024", "det_100000", "rec_1", "rec_1024", "rec_100000", "dem_setup", "dem_sample_1",
          "dem_sample_1024", "dem_sample_100000"}
CORE = {"read_stim", "copy", "shot_clean", "shot_noisy", "det_1", "det_1024", "det_100000"}
NOT_STIM = {"read_chp", "write_chp", "union_find_setup", "union_find_1", "union_find_1000"}


def sizes(name: str, distances: list[int]) -> list[tuple]:
    if name == "surface":
        return [("rotated", d, d) for d in distances]
    if name == "rounds":
        return [("rotated", 11, r) for r in (100, 1_000, 10_000, 100_000)]
    if name == "repetition":
        return [("repetition", d, d) for d in (101, 301, 1001)]
    return [("clifford", n, 1) for n in (100, 300, 1_000, 3_000, 10_000)]


def takes(tool: str, family: str, q: int, step: str, threads: int) -> bool:
    if family == "clifford" and step not in ("shot_clean", "build"):
        return False
    if threads > 1 and (step not in THREADED or tool in ("stim", "core")):
        return False
    if q != 2 and (tool == "stim" or step in ("read_stim", "write_stim")):
        return False
    if step == "dem_folded" and tool != "stim":
        return False
    if tool == "events":
        return step in EVENTS
    if tool == "core":
        return step in CORE
    return tool != "stim" or step not in NOT_STIM


def rss(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (OSError, IndexError):
        return 0.0


def run(python: str, job: dict, limit: float, most_gb: float) -> dict:
    """One cell. The time limit is for the timed calls, and the inputs of the step get as long once more."""
    env = dict(os.environ, NUMBA_NUM_THREADS=str(job["threads"]), OMP_NUM_THREADS=str(job["threads"]),
               OPENBLAS_NUM_THREADS="1")
    if job["tool"] == "events":
        env.update(SDIM_DEM_EVENTS="1", SDIM_FRAME_EVENTS="1")
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        began = time.monotonic()
        cpus = sorted(os.sched_getaffinity(0))[:job["threads"]]
        process = subprocess.Popen([python, str(HERE / "worker.py"), json.dumps(job)], stdout=out, stderr=err, env=env,
                                   preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        why, ready = None, None
        while process.poll() is None:
            time.sleep(0.02)
            if ready is None and os.fstat(out.fileno()).st_size:
                ready = time.monotonic()
            now = time.monotonic()
            if rss(process.pid) > most_gb:
                why = "memory limit" if ready else "memory limit in the input"
            elif now - (ready or began) > limit:
                why = "time limit" if ready else "time limit in the input"
            if why:
                process.kill()
                process.wait()
                break
        if why:
            return {"stopped": why}
        out.seek(0)
        err.seek(0)
        lines = out.read().splitlines()
        if process.returncode or not lines or not lines[-1].startswith("{"):
            return {"failed": err.read().strip().splitlines()[-1:] or [f"exit code {process.returncode}"]}
        return json.loads(lines[-1])


def machine() -> dict:
    model = next((ln.split(":")[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "")
    return {"cpu": model, "cores": len(os.sched_getaffinity(0)), "python": platform.python_version()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", action="append", required=True, metavar="TOOL=PATH", help="sdim, stim or core")
    ap.add_argument("--shepherd", default=str(HERE.parents[1] / "shepherd" / "src"))
    ap.add_argument("--sets", default="surface,rounds,repetition,clifford")
    ap.add_argument("--distances", default="11,21,31,51,71,101")
    ap.add_argument("--q", default=",".join(map(str, PRIMES)))
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--threads", default="1")
    ap.add_argument("--limit", type=float, default=300, help="seconds for a cell")
    ap.add_argument("--budget", type=float, default=10, help="seconds after which a cell makes no further call")
    ap.add_argument("--most-gb", type=float, default=10)
    ap.add_argument("--commit", default="", help="written into every line")
    ap.add_argument("--stopped-in", metavar="FILE", help="only the cells that stopped or failed in this file")
    ap.add_argument("--skip", default="", metavar="TOOL:STEP,...", help="cells to leave out")
    args = ap.parse_args(argv)
    skip = {tuple(x.split(":", 1)) for x in args.skip.split(",") if x}
    pythons = dict(p.split("=", 1) for p in args.python)
    tools = [t for t in ("sdim", "events", "core", "stim") if (t if t != "events" else "sdim") in pythons]
    pythons["events"] = pythons.get("sdim")
    steps = args.steps.split(",")
    seen = {}
    if os.path.exists(args.out):        # a run that stopped goes on where it was
        for line in open(args.out):
            row = json.loads(line)
            if "step" in row:
                seen[tuple(row[k] for k in ("tool", "family", "d", "rounds", "q", "threads", "step"))] = row.get("stopped")
    only = None
    if args.stopped_in:
        only = {tuple(row[k] for k in ("tool", "family", "d", "rounds", "q", "threads", "step"))
                for row in map(json.loads, open(args.stopped_in)) if "stopped" in row or "failed" in row}
    given_up = {}
    with open(args.out, "a") as out, tempfile.TemporaryDirectory(dir=os.environ.get("LARGE_TMP")) as work:
        out.write(json.dumps({"machine": machine(), "commit": args.commit, "time": time.time()}) + "\n")
        for which in args.sets.split(","):
            for family, d, rounds in sizes(which, [int(x) for x in args.distances.split(",")]):
                for q in map(int, args.q.split(",")):
                    if q == 2 and family != "clifford" and "stim" in pythons and "read_stim" in steps:
                        job = {"tool": "stim", "family": family, "d": d, "rounds": rounds, "q": 2, "step": "text",
                               "threads": 1, "work": work, "once": True}
                        run(pythons["stim"], job, args.limit, args.most_gb)
                    for number, step in enumerate(steps):
                        for threads in map(int, args.threads.split(",")):
                            for tool in tools[::1 if number % 2 else -1]:
                                key = (tool, family, d, rounds, q, threads, step)
                                line = (tool, which, q, threads, step)
                                if seen.get(key):       # it hit a limit before the restart
                                    given_up.setdefault(line, seen[key].removeprefix("not run, ").removesuffix(" at a smaller size"))
                                if (key in seen or (tool, step) in skip or only is not None and key not in only
                                        or not takes(tool, family, q, step, threads)):
                                    continue
                                job = dict(zip(("tool", "family", "d", "rounds", "q", "threads", "step"), key))
                                if line in given_up:
                                    row = {"stopped": f"not run, {given_up[line]} at a smaller size"}
                                else:
                                    row = run(pythons[tool], {**job, "work": work, "budget": args.budget,
                                                              "shepherd": args.shepherd}, args.limit, args.most_gb)
                                    if "stopped" in row:
                                        given_up[line] = row["stopped"]
                                out.write(json.dumps({**job, **row}) + "\n")
                                out.flush()
                    for path in Path(work).glob(f"{family}-d{d}-r{rounds}-q{q}.*"):
                        path.unlink()


if __name__ == "__main__":
    sys.exit(main())
