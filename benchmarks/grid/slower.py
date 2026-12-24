"""
The cells of one sdim that are slower than those of another.

    python benchmarks/grid/slower.py --base base.jsonl --new new.jsonl \\
        --base-repo ../base --new-repo . --base-python venv-base/bin/python

Two results files only pick the cells to look at: those whose new median is at least 3 percent
above the base's in both run orders. A grid run times one side after the other, so a machine that
drifts puts cells on that list which are not slower. A cell is called slower only after it is timed
again, base and new in turns (ABBA), a fresh process for each, six pairs, and only if the new side
is more than 3 percent above the base in both halves. Run nothing else on the machine meanwhile.
Without --base-repo and --new-repo the cells are listed as not yet judged.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from results import load
from wins import MARGIN, _by_row, _medians, _peaks, verdict

# Six pairs of base (A) and new (B). Each half holds three of each side.
TURNS = "ABBA" * 3
RUN = Path(__file__).with_name("run.py")


def candidates(base, new, tool: str = "sdim") -> tuple[list, int]:
    """
    (cells, compared): the cells to time again as (factor, key, what), worst first, and how many
    cells both files hold in both orders.
    """
    old = _by_row(base)
    cells, compared = [], 0
    for key, tools in _by_row(new).items():
        ours, theirs = tools.get(tool, {}), old.get(key, {}).get(tool, {})
        forms = [("time", _medians)] + ([("memory", _peaks)] if key[4] == "first" else [])
        for what, read in forms:
            a, b = read(ours), read(theirs)
            if any(v is None for v in b):
                continue
            result = verdict(a, b)
            if result == "one order":
                continue
            compared += 1
            if result in ("loss", "failed"):
                ratios = [x / y for x, y in zip(a, b) if x is not None]
                cells.append((min(ratios, default=float("inf")), key, what))
    cells.sort(key=lambda c: (-c[0], str(c[1])))
    return cells, compared


def judge(turns: str, values: list) -> dict:
    """
    The verdict of one cell from the values of its turns, "A" the base and "B" the new side. It is
    slower when the new median is more than 3 percent above the base's in both halves, or when
    the new side has no value in any turn where the base always has one.
    """
    half = len(turns) // 2
    sides = {s: [v for t, v in zip(turns, values) if t == s] for s in "AB"}
    if all(v is None for v in sides["B"]) and None not in sides["A"]:
        return {"slower": True, "failed": True}
    if None in values:
        return {"slower": False, "unjudged": True}
    halves = []
    for part in (slice(0, half), slice(half, None)):
        a, b = ([v for t, v in zip(turns[part], values[part]) if t == s] for s in "AB")
        halves.append(statistics.median(b) / statistics.median(a))
    a, b = statistics.median(sides["A"]), statistics.median(sides["B"])
    return {"slower": min(halves) > 1 + MARGIN, "halves": halves, "ratio": b / a, "base": a, "new": b}


def time_once(key, what: str, tool: str, repo: str, python: str, extra: dict | None = None) -> float | None:
    """One process of one side: the median of the cell's samples, or of its peaks."""
    circuit, step, batch, output, mode, threads = key
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "cell.jsonl")
        args = [python, str(RUN), "--circuits", circuit, "--steps", step, "--sdim-repo", repo, "--tools", tool,
                "--orders", "1", "--mode", mode, "--threads", str(threads), "--timeout", "3600", "--out", out]
        if batch is not None:
            args += ["--batches", str(batch)]
        if output is not None:
            args += ["--outputs", output]
        env = dict(os.environ, **{f"GRID_PYTHON_{tool.split('_')[0].upper()}": python}, **(extra or {}))
        subprocess.run(args, env=env, cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not os.path.exists(out):
            return None
        rows = [r for r in load(out)["cells"].values() if r.get("status") == "ok"]
    if len(rows) != 1:
        return None
    return statistics.median(rows[0]["peaks" if what == "memory" else "values"])


def repeat(cells: list, sides: dict, tool: str = "sdim", run=time_once) -> list:
    """
    (key, what, judgement) for every cell, timed in turns. `sides` is {"A"|"B": (repo, python)},
    with a third entry for variables that only that side runs with.
    """
    return [(key, what, judge(TURNS, [run(key, what, tool, *sides[t]) for t in TURNS])) for _, key, what in cells]


def _name(key, what) -> list[str]:
    circuit, step, batch, output, mode, threads = key
    return [circuit, step, str(batch or ""), output or "", mode, str(threads), what]


def _show(v, what, batch) -> str:
    if what == "memory":
        return f"{v:,.0f} MiB"
    # A shot step's value is seconds per shot, every other step's seconds per call.
    return f"{v * 1e6:,.3f} us" if batch is not None else f"{v * 1e3:,.3g} ms"


_COLUMNS = "| circuit | step | batch | output | mode | threads | measure |"
_RULE = "|---|---|---:|---|---|---:|---|"


def report(cells: list, compared: int, judged: list | None = None, tool: str = "sdim") -> str:
    if judged is None:
        lines = [f"# Cells of {tool} to time again ({len(cells)} of {compared}), not yet judged", ""]
        if not cells:
            return "\n".join(lines + ["None."]) + "\n"
        lines += [_COLUMNS, _RULE] + ["| " + " | ".join(_name(k, w)) + " |" for _, k, w in cells]
        return "\n".join(lines) + "\n"
    slower = sorted((j for j in judged if j[2]["slower"]), key=lambda j: -j[2].get("ratio", float("inf")))
    lines = [f"# Cells of {tool} slower than the base ({len(slower)} of {compared}; "
             f"{len(judged)} timed again in turns)", ""]
    if slower:
        lines += [_COLUMNS + " base | new | new - base | new / base | halves |", _RULE + "---:|---:|---:|---:|---|"]
        for key, what, j in slower:
            if j.get("failed"):
                lines.append("| " + " | ".join(_name(key, what) + ["ok", "no value", "-", "-", "-"]) + " |")
                continue
            batch = key[2]
            lines.append("| " + " | ".join(_name(key, what) + [
                _show(j["base"], what, batch), _show(j["new"], what, batch),
                _show(j["new"] - j["base"], what, batch), f"{j['ratio']:.3f}",
                ", ".join(f"{h:.3f}" for h in j["halves"])]) + " |")
    else:
        lines.append("None.")
    unjudged = [(k, w) for k, w, j in judged if j.get("unjudged")]
    if unjudged:
        lines += ["", "## Not judged, a turn gave no value", ""] + [f"- {' '.join(_name(k, w))}" for k, w in unjudged]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cells of one sdim that are slower than another's.")
    ap.add_argument("--base", nargs="+", required=True, help="results files of the base")
    ap.add_argument("--new", nargs="+", required=True, help="results files of the new side")
    ap.add_argument("--tool", default="sdim")
    ap.add_argument("--base-repo")
    ap.add_argument("--new-repo")
    ap.add_argument("--base-python", default=sys.executable)
    ap.add_argument("--new-python", default=sys.executable)
    ap.add_argument("--new-env", action="append", default=[], metavar="NAME=VALUE",
                    help="a variable that only the new side runs with, such as a sampler switch")
    args = ap.parse_args(argv)
    cells, compared = candidates(load(args.base), load(args.new), args.tool)
    judged = None
    if args.base_repo and args.new_repo:
        sides = {"A": (str(Path(args.base_repo).resolve()), args.base_python),
                 "B": (str(Path(args.new_repo).resolve()), args.new_python,
                       dict(item.split("=", 1) for item in args.new_env))}
        judged = repeat(cells, sides, args.tool)
    sys.stdout.write(report(cells, compared, judged, args.tool))
    return 0


if __name__ == "__main__":
    sys.exit(main())
