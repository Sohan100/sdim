"""
The cells of one sdim that are slower than those of another.

    python benchmarks/grid/slower.py --base base.jsonl --new new.jsonl

A cell is named by the same rule as a loss in wins.py: the new median is at least 3 percent above
the base's in both run orders. Peak memory of mode "first" is held to the same rule.
"""

from __future__ import annotations

import argparse
import sys

from results import load
from wins import ORDERS, _by_row, _medians, _peaks, verdict


def compare(base, new, tool: str = "sdim") -> tuple[list, int]:
    """
    (rows, compared): the slower or failing cells as (factor, key, what, new, base), worst first,
    and how many cells both files hold in both orders.
    """
    old = _by_row(base)
    rows, compared = [], 0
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
                rows.append((min(ratios, default=float("inf")), key, what, a, b))
    rows.sort(key=lambda r: (-r[0], str(r[1])))
    return rows, compared


def report(base, new, tool: str = "sdim") -> str:
    rows, compared = compare(base, new, tool)
    lines = [f"# Cells of {tool} slower than the base ({len(rows)} of {compared})", ""]
    if not rows:
        return "\n".join(lines + ["None."]) + "\n"
    lines += ["| circuit | step | batch | output | mode | threads | measure | new, both orders | base, both orders "
              "| new / base |", "|---|---|---:|---|---|---:|---|---:|---:|---:|"]
    for _, (circuit, step, batch, output, mode, threads), what, a, b in rows:
        def show(v):
            if v is None:
                return "-"
            if what == "memory":
                return f"{v:,.0f} MiB"
            return f"{v * 1e9:,.1f} ns" if batch is not None else f"{v * 1e3:,.3g} ms"
        lines.append("| " + " | ".join([
            circuit, step, str(batch or ""), output or "", mode, str(threads), what,
            " / ".join(show(v) for v in a), " / ".join(show(v) for v in b),
            " / ".join(f"{x / y:.2f}" for x, y in zip(a, b) if x is not None)]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cells of one sdim that are slower than another's.")
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--tool", default="sdim")
    args = ap.parse_args(argv)
    sys.stdout.write(report(load(args.base), load(args.new), args.tool))
    return 0


if __name__ == "__main__":
    sys.exit(main())
