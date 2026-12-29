"""Recalculate the 29 December selected comparisons with the Python standard library."""

from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "2026-12-29" / "comparisons.csv"
RAW = HERE / "timings.jsonl"
KEY = ("circuit", "step", "batch", "output", "mode", "threads", "tool")
TOOLS = ("sdim", "stim", "xtim", "pymatching")
FIRST = ("frame_setup", "frame_first", "dem_first")


def require(value, message):
    if not value:
        raise ValueError(message)


def normalized(x):
    return "" if x is None else str(x)


def key(r):
    return tuple(normalized(r[k]) for k in KEY)


def digest(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, path.name)


def select():
    digest(PRIOR, "5196a8d604ddf5a12c81f34a4310f71a3cdc6e7f6d00909a349ce653efd9e22f")
    with PRIOR.open(encoding="utf-8", newline="") as src:
        rows = [
            r for r in csv.DictReader(src)
            if r["verdict"] == "loss" and (
                r["mode"] == "warm" or r["mode"] == "first" and r["step"] in FIRST
            )
        ]
    require(len(set(map(key, rows))) == len(rows) == 91, "selection")
    require(Counter(r["mode"] for r in rows) == {"first": 60, "warm": 31}, "modes")
    return rows


def layouts(output):
    return (output, "packed") if output == "default" else (output,)


def read_timings(original):
    digest(RAW, "b3e55b935b7658ed2d8b52f31e940b958d1ec65ab39dc082ab633e6910908eef")
    expected = {
        (*key(r)[:3], form, r["mode"], "1", tool, order)
        for r in original for form in layouts(r["output"])
        for tool in TOOLS for order in (0, 1)
    }
    result = {}
    for line in RAW.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        k = (*key(row), row["order"])
        require(k in expected and k not in result, ("unexpected or duplicate", k))
        result[k] = row
        if row["status"] == "not supported":
            continue
        require(row["status"] == "ok" and row["calls"] > 0, k)
        require(all(x > 0 and math.isfinite(x) for x in row["values"]), k)
        if "call_median" in row:
            require(row["mode"] == "warm" and row["batch"] == 1, k)
            require(len(row["values"]) == 1 and row["call_median"] > 0, k)
        else:
            require(len(row["values"]) == 5, k)
        if row["mode"] == "first":
            require(row["calls"] == 1, k)
        if row["unit"] == "s/shot":
            require(row["shots"] == row["batch"] > 0, k)
        else:
            require(row["unit"] == "s/call" and row["batch"] is None, k)
    require(expected == result.keys() and len(result) == 648, "timing coverage")
    shared = [r for r in result.values() if r.get("shots_sha")]
    require(len(shared) == 4 and len({r["shots_sha"] for r in shared}) == 1, "shared row")
    require({(r["step"], r["tool"], r["order"]) for r in shared} == {
        ("script", name, order) for name in ("sdim", "pymatching") for order in (0, 1)
    }, "script input coverage")
    return result


def measure(original, raw, *, fixed=False, call_median=False):
    c, s, batch, out, mode, threads, tool = key(original)
    a, b, forms, info = [], [], [], set()

    def lookup(name, form, order):
        rec = raw[c, s, batch, form, mode, threads, name, order]
        if rec["status"] != "ok":
            return None
        require(rec["unit"] == original["unit"], ("units", key(original)))
        value = median(rec["values"])
        if call_median and "call_median" in rec:
            value = rec["call_median"]
        return value, form, rec

    for order in (0, 1):
        lhs = lookup("sdim", out, order)
        require(lhs is not None, ("missing SDIM", key(original)))
        allowed = (out,) if fixed else layouts(out)
        others = [x for form in allowed if (x := lookup(tool, form, order)) is not None]
        if not others:
            require(fixed, ("missing opponent", key(original)))
            return None
        rhs = min(others, key=lambda candidate: candidate[0])
        require(lhs[2].get("shots_sha") == rhs[2].get("shots_sha"), "input hash")
        a.append(lhs[0])
        b.append(rhs[0])
        forms.append(rhs[1])
        if rhs[1] != out:
            info.add("fastest alternative layout")
        for _, _, record in (lhs, rhs):
            if "call_median" in record:
                require(record["calls"] == 20000, ("call count", key(original)))
                info.add("one mean of 20000 individually timed calls")
    if s == "frame_setup" and tool == "xtim":
        info.add("xtim parses inside timer")
    if s == "one_shot" and tool == "stim":
        info.add("RESET columns may differ")
    ratios = [x / y for x, y in zip(a, b)]
    result = "win" if max(ratios) <= .97 else "loss" if min(ratios) >= 1.03 else "tie"
    row = {name: original[name] for name in KEY}
    row.update(
        unit=original["unit"], verdict=result, ratio=math.sqrt(math.prod(ratios)),
        ratio_0=ratios[0], ratio_1=ratios[1], sdim_0=a[0], other_0=b[0],
        sdim_1=a[1], other_1=b[1], other_output_0=forms[0], other_output_1=forms[1],
        december_ratio=float(original["ratio"]), notes=" | ".join(sorted(info)),
    )
    return row


def scores(rows):
    totals = Counter(r["verdict"] for r in rows)
    return tuple(totals[k] for k in ("win", "tie", "loss"))


def table(rows):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return data.getvalue()


def report(rows):
    lines = [
        "# Selected pairs by step and opponent", "",
        "A lower ratio favors SDIM. For each pair, take the geometric mean of the two order ratios.",
        "The last column is the median of those pair ratios, including wins and losses.", "",
        "| Mode | Step | Opponent | Won | Level | Lost | Median ratio |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for mode in ("first", "warm"):
        current = [r for r in rows if r["mode"] == mode]
        keys = sorted({(r["step"], r["tool"]) for r in current})
        for step, tool in keys + [("All", "All")]:
            group = [r for r in current if step == "All" or (step, tool) == (r["step"], r["tool"])]
            wins, level, lost = scores(group)
            ratio = median(r["ratio"] for r in group)
            lines.append(f"| {mode} | {step} | {tool} | {wins} | {level} | {lost} | {ratio:.3f} |")
    for mode, title in (("first", "First calls"), ("warm", "Warm calls")):
        remaining = [r for r in rows if r["mode"] == mode and r["verdict"] == "loss"]
        lines.extend([
            "", f"## {title} still behind ({len(remaining)})", "",
            "Output shows SDIM followed by the other tool in orders 0 and 1. A dash means the step has no such field.",
            "Three ratios cover the original run and each new order. The last column combines the two new orders.", "",
            "| Circuit | Step | Shots | Opponent | Output | Original | Order 0 | Order 1 | Combined |",
            "|---|---|---:|---|---|---:|---:|---:|---:|",
        ])
        for r in sorted(remaining, key=lambda row: (-row["ratio"], key(row))):
            fmt = r["output"] or "-"
            if fmt != "-":
                fmt += f' → {r["other_output_0"]}, {r["other_output_1"]}'
            lines.append(
                f'| {r["circuit"]} | {r["step"]} | {r["batch"] or "-"} | {r["tool"]} | {fmt} '
                f'| {r["december_ratio"]:.3f} | {r["ratio_0"]:.3f} | {r["ratio_1"]:.3f} | {r["ratio"]:.3f} |'
            )
    return "\n".join(lines) + "\n"


def calculate():
    original = select()
    raw = read_timings(original)
    rows = [measure(r, raw) for r in original]
    fixed = [x for r in original if (x := measure(r, raw, fixed=True)) is not None]
    require(scores([r for r in rows if r["mode"] == "first"]) == (29, 0, 31), "first")
    require(scores([r for r in rows if r["mode"] == "warm"]) == (9, 0, 22), "warm")
    require(scores([r for r in fixed if r["mode"] == "warm"]) == (5, 2, 20), "same format")
    require(len(fixed) == 87, "fixed coverage")
    require(all(r["mode"] == "warm" and r["tool"] == "xtim"
                for r in rows if key(r) not in set(map(key, fixed))), "omitted formats")
    for variant, score, n in ((rows, (9, 0, 16), 25), (fixed, (5, 0, 16), 21)):
        five = [r for r in variant if r["mode"] == "warm" and "one mean" not in r["notes"]]
        require(len(five) == n and scores(five) == score, "five values")
    one = [measure(r, raw, call_median=True) for r, row in zip(original, rows)
           if "one mean" in row["notes"]]
    require(scores(one) == (0, 0, 6), "single-call median")
    require(sum("alternative" in r["notes"] for r in rows) == 7, "output changes")
    return {
        "comparisons.csv": table(rows),
        "same-output.csv": table(fixed),
        "remaining.csv": table([r for r in rows if r["verdict"] == "loss"]),
        "results.md": report(rows),
    }


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--write"]), "usage: python replay.py [--write]")
    for name, contents in calculate().items():
        file = HERE / name
        if sys.argv[1:]:
            file.write_bytes(contents.encode("utf-8"))
        else:
            require(file.read_bytes() == contents.encode("utf-8"), name)
        print(name, "OK")
    print("648 raw cells, 91 comparisons, 53 losses, 87 same-output comparisons")
