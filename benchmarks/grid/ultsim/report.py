"""
The tables of a times file of run.py: medians, spread, and sdim's losses by size of the gap.

    python report.py times.jsonl > tables.md

A time is the median of the processes of both orders, with the fastest and slowest beside it.
sdim is held against another tool in each order by itself: a row is lost or won when the other
order agrees, by the ratio of the two medians, and everything from 0.97 to 1.03 is a tie.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from cells import LIMITS, cells  # noqa: E402

SDIM = ("sdim", "sdim-avx2", "sdim-symbols", "sdim-batched", "sdim-direct", "sdim-direct-signs",
        "sdim-one-shot")
TOOLS = (*SDIM, "stim", "ultsim")
KINDS = ("new", "prepared")
OPS = {"pauli": "one string", "gates": "gates alone", "oneshot": "one shot", "shots1k": "1,000 shots",
       "shots100k": "100 x 1,000 shots", "generators": "all n generators"}


def load(paths):
    """{(threads, cell, op, tool, kind): {order: [seconds]}} and the other records' status."""
    values: dict = defaultdict(lambda: defaultdict(list))
    status: dict = {}
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            key = (r["threads"], r["cell"], r["op"], r["tool"])
            if r["status"] != "ok":
                status[key] = r["status"]
                continue
            for kind in KINDS:
                if kind in r:
                    values[(*key, kind)][r["order"]].append(r[kind])
    return values, status


def show(seconds: float) -> str:
    ms = seconds * 1e3
    if ms >= 1000:
        return f"{ms / 1000:.3g} s"
    return f"{ms:.3g}"


def summary(by_order) -> str:
    every = [v for values in by_order.values() for v in values]
    return f"{show(statistics.median(every))} ({show(min(every))} to {show(max(every))}, n={len(every)})"


def compare(mine, other):
    """(verdict, ratio of sdim's median to the other's over both orders)."""
    orders = sorted(set(mine) & set(other))
    ratios = [statistics.median(mine[o]) / statistics.median(other[o]) for o in orders]
    ratio = statistics.median([v for x in mine.values() for v in x]) / statistics.median(
        [v for x in other.values() for v in x])
    if ratios and all(r > 1.03 for r in ratios):
        return "loss", ratio
    if ratios and all(r < 0.97 for r in ratios):
        return "win", ratio
    return "tie" if ratios and all(0.97 <= r <= 1.03 for r in ratios) else "unclear", ratio


def main() -> None:
    values, status = load(sys.argv[1:])
    threads = sorted({k[0] for k in values})
    losses = []
    out = ["Times are in ms unless marked: median of all processes (fastest to slowest, n = processes).", ""]
    for t in threads:
        for family, (title, paper, ours, why) in LIMITS.items():
            rows = []
            for name, fam, size, op in cells():
                if fam != family:
                    continue
                for kind in KINDS:
                    cols = []
                    for tool in TOOLS:
                        got = values.get((t, name, op, tool, kind))
                        cols.append(summary(got) if got else status.get((t, name, op, tool), "-"))
                    if all(c == "-" for c in cols):
                        continue
                    verdicts = []
                    for tool in SDIM:
                        mine = values.get((t, name, op, tool, kind))
                        for other in ("stim", "ultsim"):
                            theirs = values.get((t, name, op, other, kind))
                            if mine and theirs:
                                verdict, ratio = compare(mine, theirs)
                                verdicts.append(f"{tool} vs {other}: {verdict} {ratio:.2f}x")
                                if verdict == "loss" and tool == "sdim":
                                    losses.append((ratio, t, title, size, OPS[op], kind, other,
                                                   statistics.median([v for x in mine.values() for v in x]),
                                                   statistics.median([v for x in theirs.values() for v in x])))
                    rows.append(f"| {size} | {OPS[op]} | {kind} | " + " | ".join(cols) + " | "
                                + "; ".join(v for v in verdicts if v.startswith("sdim vs")) + " |")
            if rows:
                out += [f"### {title}, {t} thread{'s' if t > 1 else ''}", "",
                        f"Paper up to {paper}, here up to {ours} ({why}).", "",
                        "| Size | Call | Kind | " + " | ".join(TOOLS) + " | sdim against |",
                        "|---:|---|---|" + "---:|" * len(TOOLS) + "---|", *rows, ""]
    out += ["## sdim's losses, largest gap first", "",
            "| sdim/other | Threads | Table | Size | Call | Kind | Other | sdim | other |",
            "|---:|---:|---|---:|---|---|---|---:|---:|"]
    for ratio, t, title, size, op, kind, other, mine, theirs in sorted(losses, reverse=True):
        out.append(f"| {ratio:.2f} | {t} | {title} | {size} | {op} | {kind} | {other} | {show(mine)} | {show(theirs)} |")
    print("\n".join(out + columns(values) + worst(values)))


def median(by_order) -> float:
    return statistics.median([v for x in by_order.values() for v in x])


def columns(values) -> list[str]:
    """Won, tied and lost cells of each sdim column, over the cells it has."""
    out = ["", "## Won, tied, unclear and lost cells by column", "",
           "| Column | Threads | Kind | Against Stim | Against ultsim |", "|---|---:|---|---|---|"]
    counts: dict = defaultdict(lambda: defaultdict(int))
    for (t, cell, op, tool, kind), mine in values.items():
        for other in ("stim", "ultsim"):
            theirs = values.get((t, cell, op, other, kind))
            if tool in SDIM and theirs:
                counts[(SDIM.index(tool), t, kind, other)][compare(mine, theirs)[0]] += 1
    for key in sorted({k[:3] for k in counts}):
        text = [", ".join(f"{counts[(*key, o)][v]} {v}" for v in ("win", "tie", "unclear", "loss"))
                for o in ("stim", "ultsim")]
        out.append(f"| {SDIM[key[0]]} | {key[1]} | {key[2]} | {text[0]} | {text[1]} |")
    return out


def worst(values, count: int = 10) -> list[str]:
    """The cells where even the fastest sdim column is furthest behind the faster of Stim and ultsim."""
    best: dict = defaultdict(dict)
    for (t, cell, op, tool, kind), mine in values.items():
        if t != 1:                  # only one thread has every column
            continue
        side = "sdim" if tool in SDIM else "other"
        entry = (median(mine), tool)
        if side not in best[(t, cell, op, kind)] or entry < best[(t, cell, op, kind)][side]:
            best[(t, cell, op, kind)][side] = entry
    rows = sorted(((b["sdim"][0] / b["other"][0], key, b) for key, b in best.items() if len(b) == 2), reverse=True)
    out = ["", "## Worst cells at one thread, with the best sdim column", "",
           "| Factor | Threads | Cell | Call | Kind | Best sdim | Time | Best other | Time |",
           "|---:|---:|---|---|---|---|---:|---|---:|"]
    for ratio, (t, cell, op, kind), b in rows[:count]:
        out.append(f"| {ratio:.2f} | {t} | {cell} | {OPS[op]} | {kind} | {b['sdim'][1]} | {show(b['sdim'][0])} | "
                   f"{b['other'][1]} | {show(b['other'][0])} |")
    return out


if __name__ == "__main__":
    main()
