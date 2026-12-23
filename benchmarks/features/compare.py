"""
Runs every probe and checks that the list has no gap.

    python compare.py --stim venv-stim/bin/python --xtim venv-xtim/bin/python --sdim venv-sdim/bin/python
    python compare.py ... --only stim.Tableau        # entries whose id starts so, without the gap check

It writes results.json, and exits 1 if a field is empty, an entry has no probe or two, a run that
should work fails, two values that should be equal differ, or a named test does not exist.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pkgutil
import re
import signal
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PRIMES = (3, 5, 7, 65537, 2147483629)
TIMEOUT = 60


def plain(value):
    """A JSON value: numpy arrays as lists, tuples as lists, keys as text."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, bytes):
        return list(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((plain(v) for v in value), key=repr)
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    raise TypeError(f"`out` holds a {type(value).__name__}; convert it to numbers, text or lists")


def equal(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(equal, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-9,
                                                                                          abs_tol=1e-12)
    return a == b


def resolve(name: str):
    parts = name.split(".")
    obj = importlib.import_module(parts[0])
    for i, part in enumerate(parts[1:], 1):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            obj = importlib.import_module(".".join(parts[:i + 1]))
    return obj


def execute() -> None:
    """Child process: runs the jobs on stdin and writes one result for each."""
    jobs = json.load(sys.stdin)
    real_out, sys.stdout = sys.stdout, sys.stderr

    def alarm(*_):
        raise TimeoutError(f"more than {TIMEOUT} s")

    signal.signal(signal.SIGALRM, alarm)
    results = {}
    for job in jobs:
        signal.alarm(TIMEOUT)
        try:
            if "absent" in job:
                for name in job["absent"]:
                    try:
                        resolve(name)
                    except (AttributeError, ImportError):
                        continue
                    raise AssertionError(f"sdim has {name}, so this is not missing")
                results[job["key"]] = {"ok": True, "out": None}
            else:
                scope = {"q": job["q"], "__name__": "probe"}
                exec(compile(job["code"], job["key"], "exec"), scope)
                results[job["key"]] = {"ok": True, "out": plain(scope.get("out"))}
        except BaseException as error:
            line = traceback.format_exception_only(type(error), error)[-1].strip()
            results[job["key"]] = {"ok": False, "error": line[:400]}
        finally:
            signal.alarm(0)
            # A snippet may block an import to show the error it gives. Undo that for the next one.
            for name in [n for n, module in sys.modules.items() if module is None]:
                del sys.modules[name]
    json.dump(results, real_out)


def run(python: str, jobs: list) -> dict:
    """The results of `jobs` in one process, run in an empty folder."""
    if not jobs:
        return {}
    env = dict(os.environ, PYTHONSAFEPATH="1")
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run([python, "-B", str(Path(__file__).resolve()), "--execute"], input=json.dumps(jobs),
                              capture_output=True, text=True, cwd=folder, env=env)
    if done.returncode != 0:
        if len(jobs) == 1:
            return {jobs[0]["key"]: {"ok": False, "error": f"process ended with {done.returncode}"}}
        half = len(jobs) // 2  # a crash takes the process down: find the job
        return {**run(python, jobs[:half]), **run(python, jobs[half:])}
    return json.loads(done.stdout)


def load_probes() -> list:
    sys.path.insert(0, str(HERE))
    import probes
    found = []
    for info in pkgutil.iter_modules(probes.__path__):
        found += importlib.import_module(f"probes.{info.name}").PROBES
    return found


def load_inventory() -> dict:
    items = {}
    for path in sorted((HERE / "inventory").glob("*.json")):
        for item in json.loads(path.read_text())["items"]:
            items[item["id"]] = item
    return items


def load_severity() -> tuple[dict, list]:
    """For the entries that differ: does a user of the other tool get a wrong result with no error?"""
    classes, silent = {}, []
    for path in sorted((HERE / "severity").glob("*.py")):
        scope: dict = {}
        exec(compile(path.read_text(), str(path), "exec"), scope)
        classes.update(scope["SEVERITY"])
        tool = "xtim" if path.stem.startswith("xtim") else "stim"
        silent += [dict(item, tool=tool, key=f"{path.stem}:{item['name']}") for item in scope["SILENT"]]
    return classes, silent


def test_exists(name: str) -> bool:
    path, _, function = name.partition("::")
    file = REPO / path
    if not file.is_file():
        return False
    function = function.split("[")[0].split("::")[-1]
    return not function or re.search(rf"def {re.escape(function)}\b", file.read_text()) is not None


def grid_steps() -> set:
    return {"none", "build", "read", "loop_dem", "dem", "frame_setup", "frame_sample", "measure_sample",
            "dem_setup", "dem_sample", "decoder_setup", "decode", "one_shot", "one_shot_again"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for tool in ("stim", "xtim", "sdim"):
        parser.add_argument(f"--{tool}", required=True, help=f"Python of the {tool} environment")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    items = load_inventory()
    probes = [p for p in load_probes() if p["id"].startswith(args.only)]
    problems = []
    by_id: dict = {}
    for p in probes:
        if p["id"] in by_id:
            problems.append(f"{p['id']}: two probes")
        if p["id"] not in items:
            problems.append(f"{p['id']}: not in the inventory")
        by_id[p["id"]] = p
    if not args.only:
        problems += [f"{ident}: no probe" for ident in items if ident not in by_id]

    ref_jobs = {"stim": [], "xtim": []}
    sdim_jobs = []
    for ident, p in by_id.items():
        tool = "xtim" if ident.startswith("xtim") else "stim"
        if p["ref"]:
            ref_jobs[tool].append({"key": ident, "code": p["ref"], "q": 2})
        if p["status"] == "missing" and p["absent"]:
            sdim_jobs.append({"key": f"{ident}|2", "absent": p["absent"]})
        elif p["code"]:
            for q in (2, *PRIMES) if uses_q(p["code"]) else (2,):
                sdim_jobs.append({"key": f"{ident}|{q}", "code": p["code"], "q": q})
    classes, silent = load_severity()
    if not args.only:
        diffs = {i for i, p in by_id.items() if p["status"] == "diff"}
        problems += [f"{i}: differs but has no severity" for i in sorted(diffs - set(classes))]
        problems += [f"{i}: has a severity but does not differ" for i in sorted(set(classes) - diffs)]
    shown = silent if not args.only else []
    pairs = {tool: run(getattr(args, tool), [{"key": s["key"], "code": s["ref"], "q": 2} for s in shown
                                              if s["tool"] == tool]) for tool in ("stim", "xtim")}
    ours_silent = run(args.sdim, [{"key": s["key"], "code": s["code"], "q": 2} for s in shown])
    for s in shown:
        ref, two = pairs[s["tool"]][s["key"]], ours_silent[s["key"]]
        if not ref["ok"] or not two["ok"]:
            problems.append(f"{s['key']}: a silent pair must run: {ref.get('error') or two.get('error')}")
        elif equal(ref["out"], two["out"]):
            problems.append(f"{s['key']}: the silent pair no longer differs")

    refs = {**run(args.stim, ref_jobs["stim"]), **run(args.xtim, ref_jobs["xtim"])}
    ours = run(args.sdim, sdim_jobs)

    results = []
    for ident in sorted(by_id):
        p = by_id[ident]
        ref, two = refs.get(ident), ours.get(f"{ident}|2")
        check(p, ref, two, problems)
        severity = classes.get(ident, ("", ""))
        row = dict(p, q=dimension_field(p, ours), ref_result=ref, sdim_result=two, severity=severity[0],
                   severity_note=severity[1],
                   kind=items.get(ident, {}).get("kind", "?"),
                   signature=items.get(ident, {}).get("signature", ""))
        results.append(row)
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    counts: dict = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(len(results), "entries", counts)
    for problem in problems:
        print(problem)
    print(len(problems), "problems")
    return 1 if problems else 0


def uses_q(code: str) -> bool:
    return re.search(r"(?<![\w.'\"])q(?![\w'\"=(])", code) is not None


def check(p: dict, ref, two, problems: list) -> None:
    def bad(text):
        problems.append(f"{p['id']}: {text}")

    status = p["status"]
    if status not in ("same", "diff", "missing", "unwanted"):
        return bad(f"unknown status {status!r}")
    if p["grid"] not in grid_steps():
        bad(f"unknown grid step {p['grid']!r}")
    if p["test"] != "none" and not test_exists(p["test"]):
        bad(f"no test {p['test']}")
    if status != "same" and not p["note"]:
        bad("no note")
    if status in ("same", "diff"):
        if p["sdim"] == "none":
            bad("no sdim name")
        if not p["ref"] or not p["code"]:
            return bad("needs a run of both")
        if not ref["ok"]:
            return bad(f"reference failed: {ref['error']}")
        if not two["ok"]:
            return bad(f"sdim failed: {two['error']}")
        if status == "same":
            if ref["out"] is None:
                bad("`out` is empty")
            elif not equal(ref["out"], two["out"]):
                bad(f"not equal: {str(ref['out'])[:150]} != {str(two['out'])[:150]}")
        if not uses_q(p["code"]) and not p["q"]:
            bad("the snippet does not use q: say why in `q`")
    if status == "missing":
        if p["use"] not in (1, 2, 3):
            bad("no use")
        if p["work"] not in ("S", "M", "L"):
            bad("no work")
        if not p["ref"]:
            bad("needs a reference run")
        elif not ref["ok"]:
            bad(f"reference failed: {ref['error']}")
        if p["absent"]:
            if not two or not two["ok"]:
                bad(two["error"] if two else "absence not run")
        elif not p["code"]:
            bad("needs `absent` names or a sdim snippet that fails")
        elif two["ok"]:
            bad("the sdim snippet works, so this is not missing")


def dimension_field(p: dict, ours: dict) -> str:
    if p["status"] in ("missing", "unwanted"):
        return "no sdim equal"
    if not uses_q(p["code"]):
        return p["q"]
    runs = {q: ours[f"{p['id']}|{q}"] for q in PRIMES}
    failed = [f"{q} ({run['error'][:120]})" for q, run in runs.items() if not run["ok"]]
    if not failed:
        return "every prime tried"
    if len(failed) == len(PRIMES):
        return "q=2 only: " + failed[0]
    return "not at " + "; ".join(failed)


if __name__ == "__main__":
    if sys.argv[1:] == ["--execute"]:
        execute()
    else:
        sys.exit(main())
