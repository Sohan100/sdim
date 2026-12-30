"""Recalculate the SDIM timing tables from the supplied CSV files. Requires Python 3.11+."""
import csv
import hashlib
import io
import itertools
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
STAGES = ("frame_sample", "dem_sample", "measure_sample")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def as_csv(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf8")


def read_csv(path, columns):
    with path.open(encoding="utf8", newline="") as stream:
        records = csv.DictReader(stream)
        require(records.fieldnames == columns, "Unexpected fields in " + path.name)
        rows = list(records)
    require(all(None not in x and None not in x.values() for x in rows), "Missing or extra fields")
    return rows


def circuits():
    sizes = [("rotated", 5, 290), ("rotated", 9, 1602), ("unrotated", 5, 482),
             ("repetition", 9, 162), ("repetition", 27, 1458)]
    for q, p, noise, (name, n, width) in itertools.product(
        [2, 3, 5, 7, 65537, 1000003, 2147483629], [0.001, 0.01], ["biased10", "dep"], sizes
    ):
        yield f"{name}-L{n}-r{n}-d{q}-{noise}-p{p:g}", width


def grid(path):
    """Each sweep provides a first-call duration and five values in seconds per shot."""
    fields = ["cell"]
    for role in ("qudits", "before"):
        fields += [role + "_shots", role + "_first_s"] + [f"{role}_s_per_shot_{i}" for i in range(1, 6)]
    records = read_csv(path, fields)
    require(len(records) == 420, "Incomplete sweep")
    result = []
    for record, ((key, width), step) in zip(records, itertools.product(circuits(), STAGES), strict=True):
        cell = key + "/" + step
        require(record["cell"] == cell, "Unexpected sweep cell")
        times = {}
        for role in ("qudits", "before"):
            n = int(record[role + "_shots"])
            first = float(record[role + "_first_s"])
            values = [float(record[f"{role}_s_per_shot_{i}"]) for i in range(1, 6)]
            require(4096 <= n <= min(2**20, 2**29 // width), cell + " batch")
            require(all(x > 0 and math.isfinite(x) for x in (first, *values)), cell + " duration")
            times[role] = n, first, median(values)
        na, fa, a = times["qudits"]
        nb, fb, b = times["before"]
        result.append(dict(cell=cell, qudits_shots=na, before_shots=nb, equal=int(na == nb),
                           qudits_ns=1e9 * a, before_ns=1e9 * b, ratio=a / b, over5=int(a > 1.05 * b),
                           reverse_over5=int(b > 1.05 * a), first_ratio=fa / fb))
    return result


RUNS = ("A", "B")
METRICS = ("warm", "first")


def selection(path):
    """Reconstruct the 13 circuits and choose the larger batch from the later adaptive sweep."""
    early = grid(path / "adaptive-a.csv")
    later = grid(path / "adaptive-b.csv")
    a = {r["cell"] for r in early if r["over5"]}
    b = {r["cell"] for r in later if r["over5"]}
    require(len(a) == 9 and len(b) == 4 and not a.intersection(b), "Adaptive selection changed")
    names = {cell.split("/")[0] for cell in a | b}
    require(len(names) == 13, "Expected 13 distinct circuits")
    chosen = {}
    for row in later:
        cell = row["cell"]
        if cell.split("/")[0] in names:
            source = "A" if cell in a else "B" if cell in b else ""
            chosen[cell] = (max(row["before_shots"], row["qudits_shots"]), source)
    require(len(chosen) == 39, "Stage coverage")
    return chosen


def paired_times(path, chosen):
    fields = ["run", "cell", "pair", "order", "shots"]
    for role in ("base", "new"):
        fields += [role + "_first_s"] + [f"{role}_s_per_shot_{i}" for i in range(1, 6)]
    rows = read_csv(path / "pairs.csv", fields)
    require(len(rows) == len(RUNS) * len(chosen) * 4, "Pair coverage")
    result = {}
    expected = itertools.product(RUNS, sorted(chosen), range(1, 5))
    for (run, cell, index), row in zip(expected, rows, strict=True):
        order = "AB" if index % 2 else "BA"
        shots, _ = chosen[cell]
        require([row[k] for k in fields[:5]] == [run, cell, str(index), order, str(shots)],
                "Changed run, order, circuit or shared batch")
        pair = dict(order=order)
        for role in ("base", "new"):
            first = float(row[role + "_first_s"])
            values = [float(row[f"{role}_s_per_shot_{i}"]) for i in range(1, 6)]
            require(all(x > 0 and math.isfinite(x) for x in (first, *values)), "Invalid times")
            pair[role] = dict(first=first * 1e9, warm=median(values) * 1e9)
        result.setdefault((run, cell), []).append(pair)
    return result


def scores(pairs, metric):
    base = [x["base"][metric] for x in pairs]
    new = [x["new"][metric] for x in pairs]
    ratios = [y / x for x, y in zip(base, new, strict=True)]
    overall = median(ratios)
    ab = median(r for r, x in zip(ratios, pairs, strict=True) if x["order"] == "AB")
    ba = median(r for r, x in zip(ratios, pairs, strict=True) if x["order"] == "BA")
    return dict(base_ns=median(base), new_ns=median(new),
                delta_ns=median(y - x for x, y in zip(base, new, strict=True)),
                ratio=overall, ab=ab, ba=ba, faster_pairs=sum(r < 1 for r in ratios),
                over5_pairs=sum(r > 1.05 for r in ratios),
                both_orders_over5=int(min(overall, ab, ba) > 1.05))


def matched(path):
    chosen = selection(path)
    times = paired_times(path, chosen)
    per_run, result = [], []
    for cell, (shots, source) in sorted(chosen.items()):
        for metric in METRICS:
            info = dict(cell=cell, selected_in=source, shots=shots, metric=metric)
            entries = []
            for run in RUNS:
                marks = scores(times[run, cell], metric)
                per_run.append(dict(**info, run=run, **marks))
                entries.append(marks)
            pooled = scores(times["A", cell] + times["B", cell], metric)
            result.append(dict(**info,
                               ratio_a=entries[0]["ratio"], ratio_b=entries[1]["ratio"],
                               pooled_ratio=pooled["ratio"], pooled_base_ns=pooled["base_ns"],
                               pooled_new_ns=pooled["new_ns"], pooled_delta_ns=pooled["delta_ns"],
                               faster_pairs=pooled["faster_pairs"],
                               orders_over5_a=entries[0]["both_orders_over5"],
                               orders_over5_b=entries[1]["both_orders_over5"],
                               replicated_slower=int(all(x["both_orders_over5"] for x in entries))))
    summary = []
    for scope, metric in itertools.product(("all", "historical", *STAGES), METRICS):
        group = [r for r in result if r["metric"] == metric and (
            scope == "all" or (scope == "historical" and r["selected_in"]) or r["cell"].endswith("/" + scope)
        )]
        record = dict(scope=scope, metric=metric, cells=len(group))
        for run in ("a", "b"):
            record["faster_" + run] = sum(r["ratio_" + run] < 1 for r in group)
            record["over5_" + run] = sum(r["ratio_" + run] > 1.05 for r in group)
            record["orders_over5_" + run] = sum(r["orders_over5_" + run] for r in group)
        pooled = [r["pooled_ratio"] for r in group]
        summary.append(dict(**record, replicated_slower=sum(r["replicated_slower"] for r in group),
                            pooled_faster=sum(x < 1 for x in pooled),
                            pooled_over5=sum(x > 1.05 for x in pooled),
                            best_ratio=min(pooled), median_ratio=median(pooled),
                            worst_ratio=max(pooled), worst_cell=group[pooled.index(max(pooled))]["cell"]))
    return {"by-run.csv": as_csv(per_run), "cells.csv": as_csv(result), "summary.csv": as_csv(summary)}



INPUTS = ['adaptive-a.csv', 'adaptive-b.csv', 'pairs.csv']
replay = matched


def verify():
    table = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        token, name = line.split("  ", 1)
        require(name not in table, "Repeated checksum")
        table[name] = token
    outputs = replay(ROOT)
    require(set(table) == {"README.md", "verify.py", *INPUTS, *outputs}, "Checksum inventory")
    for name, data in outputs.items():
        require((ROOT / name).read_bytes() == data, "Recalculation differs for " + name)
    for name, checksum in table.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum, "Digest mismatch for " + name)
    print(f"Recalculated {len(outputs)} timing tables and verified {len(table)} file digests")


if __name__ == "__main__":
    verify()
