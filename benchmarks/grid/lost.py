"""
Every test sdim does not win, from the newest rows, each with the group of work that has to win it.

    python benchmarks/grid/lost.py > lost.md
    python benchmarks/grid/lost.py a.jsonl b.jsonl --stages stages.jsonl

Without arguments it reads every results file in runs/, and the stages of runs/memory-*.jsonl and then runs/stages-*.jsonl. A row is one
cell of sdim against one rival, for one mode, and the newest file that holds both sides gives it.
Files of runs with SDIM_ switches are left out, since the rows are about the defaults. A tie counts
as not won. It ends with status 1 when a lost row belongs to no group.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))

from results import load  # noqa: E402
from wins import MARGIN, table  # noqa: E402

RIVALS = ("stim", "xtim", "pymatching", "quickqudits")

GROUPS = {
    "W1": "first detector samples of a new circuit",
    "W2": "measurement samples",
    "W3": "DEM sampler set-up and first shot",
    "W4": "building a circuit",
    "W5": "detector samples from a DEM sampler, and from a frame sampler that exists",
    "W6": "decoder set-up, decoding, and the small decoding script",
    "W7": "reading text with REPEAT, and the error model from it",
    "W8": "one noiseless shot on the tableau",
    "W12": "peak memory that the call adds",
    "W13": "peak memory that is only loaded",
    "W15": "rows without a time for one tool",
}
BY_STEP = {"frame_setup": "W1", "measure_first": "W2", "measure_sample": "W2", "dem_setup": "W3", "build": "W4", "dem_sample": "W5",
           "decode": "W6", "decoder_setup": "W6", "script": "W6", "loop_dem": "W7", "read": "W7",
           "one_shot": "W8", "one_shot_again": "W8"}


def without_time(row) -> bool:
    return row["verdict"] in ("failed", "one order") or any(v is None for v in row["ours"])


def group_of(row, stages: dict) -> str | None:
    """The group of work a lost row belongs to, None where the map has none."""
    if without_time(row):
        return "W15"
    if row["mode"] == "memory":
        cell = (row["circuit"], row["step"], row["batch"], row["output"] or None)
        ours, theirs = stages.get(cell + ("sdim",)), stages.get(cell + (row["tool"],))
        if not ours or not theirs or "d" not in ours or "d" not in theirs:
            return None
        # As stages.py judges it: what the call adds is not above the other's.
        return "W13" if ours["d"] - theirs["d"] <= MARGIN * theirs["total"] else "W12"
    if row["step"] == "frame_sample":
        return "W1" if row["mode"] == "first" else "W5"
    return BY_STEP.get(row["step"])


def _default_settings(data) -> bool:
    return data["versions"].get("sdim", {}).get("switches", "none") == "none"


def newest_rows(paths) -> dict:
    """{row key: (row, time, sdim commit, file)}, the newest of each."""
    out: dict = {}
    for path in paths:
        try:
            data = load([str(path)])
        except (KeyError, ValueError):
            continue  # not a results file of run.py
        if not _default_settings(data):
            continue
        when = max((h["time"] for h in data["header"]), default="")
        commit = str(data["versions"].get("sdim", {}).get("commit", "?"))[:8]
        for row in table(data):
            if row["tool"] not in RIVALS:
                continue
            key = tuple(row[k] for k in ("mode", "circuit", "step", "batch", "output", "threads", "tool"))
            if key not in out or when >= out[key][1]:
                out[key] = (row, when, commit, Path(path).name)
    return out


def read_stages(paths) -> dict:
    """{(circuit, step, batch, output, tool): stages} of files that stages.py wrote."""
    out = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                circuit, step, batch, output = r["key"]
                out[circuit, step, batch, output or None, r["tool"]] = r
    return out


def _value(v, row) -> str:
    if v is None:
        return "-"
    if row["mode"] == "memory":
        return f"{v:,.0f} MiB"
    if row["batch"] is not None:
        return f"{v * 1e9:,.1f} ns"
    return f"{v * 1e3:,.3g} ms"


def factor(row) -> float | None:
    """sdim over the other, the mean of both run orders."""
    pairs = [a / b for a, b in zip(row["ours"], row["theirs"]) if a is not None and b is not None]
    return sum(pairs) / len(pairs) if pairs else None


def report(rows: dict, stages: dict) -> tuple[str, list]:
    """(the list as markdown, the lost rows without a group)."""
    lost = [(group_of(row, stages), row, commit) for row, _, commit, _ in rows.values() if row["verdict"] != "win"]
    orphans = [row for group, row, _ in lost if group is None]
    count = Counter((group or "none", row["verdict"]) for group, row, _ in lost)
    lines = ["# Every test sdim does not win", "",
             f"{len(lost)} of {len(rows)} rows are not won. Factors are sdim over the other, so above 1 sdim is "
             "slower or larger.", "", "| group | what it is | loss | tie | no time |", "|---|---|---:|---:|---:|"]
    for group in sorted({g for g, _ in count}, key=lambda g: (g == "none", int(g[1:]) if g != "none" else 0)):
        none = count[group, "failed"] + count[group, "one order"]
        lines.append(f"| {group} | {GROUPS.get(group, 'no group')} | {count[group, 'loss']} | {count[group, 'tie']} "
                     f"| {none} |")
    for group in list(GROUPS) + [None]:
        mine = sorted((x for x in lost if x[0] == group), key=lambda x: -(factor(x[1]) or 0))
        if not mine:
            continue
        lines += ["", f"## {group or 'No group'}: {GROUPS.get(group, 'no group')} ({len(mine)})", "",
                  "| circuit | step | batch | output | mode | against | sdim | other | factor | verdict | sdim commit |",
                  "|---|---|---:|---|---|---|---:|---:|---:|---|---|"]
        for _, row, commit in mine:
            ours, theirs = (" / ".join(_value(v, row) for v in row[side]) for side in ("ours", "theirs"))
            f = factor(row)
            note = f" ({row['reason'][:90]})" if row["reason"] else ""
            lines.append("| " + " | ".join([row["circuit"], row["step"], str(row["batch"] or ""), row["output"] or "",
                                            row["mode"], row["tool"], ours, theirs,
                                            "-" if f is None else f"{f:.2f}", row["verdict"] + note, commit]) + " |")
    return "\n".join(lines) + "\n", orphans


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Every test sdim does not win, with the group that has to win it.")
    ap.add_argument("results", nargs="*")
    ap.add_argument("--stages", nargs="*")
    args = ap.parse_args(argv)
    runs = HERE / "runs"
    paths = args.results or sorted(p for p in runs.glob("*.jsonl") if not p.name.startswith("stages-"))
    found = sorted(runs.glob("memory-*.jsonl")) + sorted(runs.glob("stages-*.jsonl"))
    stages = read_stages(args.stages if args.stages is not None else found)
    text, orphans = report(newest_rows(paths), stages)
    sys.stdout.write(text)
    for row in orphans:
        print("no group:", row["mode"], row["circuit"], row["step"], row["batch"], row["output"], row["tool"],
              file=sys.stderr)
    return 1 if orphans else 0


if __name__ == "__main__":
    sys.exit(main())
