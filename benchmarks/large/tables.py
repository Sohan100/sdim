"""Markdown tables from the files that run.py writes.

    python tables.py RESULTS.jsonl ...            the tables
    python tables.py --short OUT.jsonl IN.jsonl   one short row for each cell, with medians

Each table is for one processor, one dimension, one family of circuits and one number of threads. Rows
from different processors are never put in one table. A cell has the time of the first call in a new
process, the median of the later calls and the peak memory. The growth is the exponent between the two
largest sizes that ran, from first calls at both sizes, and then from later calls if both sizes have some.
"""

import json
import math
import statistics
import sys

TOOLS = {"sdim": "sdim", "events": "sdim, event samplers", "core": "C++ circuit object", "stim": "Stim or PyMatching"}


def short(row: dict) -> dict:
    """The row with the median of its later calls instead of all of them."""
    row = dict(row)
    if isinstance(row.get("later"), list):
        later = row.pop("later")
        row["calls"] = 1 + len(later)
        row["later"] = statistics.median(later) if later else None
    for key, digits in (("first", 7), ("later", 7), ("base_mb", 0), ("peak_mb", 0)):
        if isinstance(row.get(key), float):
            row[key] = round(row[key], digits)
    return row


def rows(paths):
    for path in paths:
        machine, commit = "", ""
        for line in open(path):
            row = json.loads(line)
            if "machine" in row:
                machine, commit = row["machine"]["cpu"], row["commit"]
            else:
                yield machine, commit, short(row)


def seconds(t) -> str:
    if t is None:
        return "-"
    for unit, scale in (("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if t >= scale or unit == "us":
            return f"{t / scale:.3g} {unit}" if t / scale < 1000 else f"{t / scale:.0f} {unit}"


def growth(cells: dict) -> str:
    ran = sorted(x for x, c in cells.items() if c.get("first"))[-2:]
    if len(ran) < 2:
        return "-"
    out = []
    for key in ("first", "later", "peak_mb"):
        a, b = (cells[x].get(key) for x in ran)
        out.append(f"{math.log(b / a) / math.log(ran[1] / ran[0]):.1f}" if a and b else "-")
    return " / ".join(out)


def cell(c) -> str:
    if c is None:
        return ""
    if "first" not in c:
        why = c.get("stopped") or "failed, " + " ".join(c.get("failed", []))
        return why.replace("|", " ")
    return f"{seconds(c['first'])}, {seconds(c['later'])}, {c['peak_mb']:.0f} MB"


def main(argv) -> None:
    if argv[:1] == ["--short"]:
        with open(argv[1], "w") as out:
            for path in argv[2:]:
                for line in open(path):
                    out.write(json.dumps(short(json.loads(line))) + "\n")
        return
    tables = {}
    for machine, commit, r in rows(argv):
        if r["family"] == "rotated" and r["d"] != r["rounds"]:
            name, size = f"Rotated surface code at d = {r['d']}, by rounds", r["rounds"]
        else:
            name = {"rotated": "Rotated surface code with d rounds, by d", "repetition": "Repetition code with d rounds, by d",
                    "clifford": "Random Clifford circuits, by qudits"}[r["family"]]
            size = r["d"]
        table = tables.setdefault((machine, commit, name, r["q"], r["threads"]), {})
        table.setdefault((r["step"], r["tool"]), {})[size] = r
    for (machine, commit, name, q, threads), table in tables.items():
        sizes = sorted({x for cells in table.values() for x in cells})
        print(f"\n### {name}, q = {q}, {threads} thread{'s' * (threads > 1)}\n\n{machine}, commit {commit}\n")
        print("| step | tool | " + " | ".join(map(str, sizes)) + " | growth first / later / memory |")
        print("|---" * (len(sizes) + 3) + "|")
        steps = list(dict.fromkeys(step for step, _ in table))
        for step in steps:
            for tool in TOOLS:
                cells = table.get((step, tool))
                if cells:
                    print(f"| {step} | {TOOLS[tool]} | " + " | ".join(cell(cells.get(x)) for x in sizes) + f" | {growth(cells)} |")


if __name__ == "__main__":
    main(sys.argv[1:])
