"""Rebuild the nine paired qudit comparisons with the Python standard library."""

import argparse
import csv
import hashlib
from io import StringIO
from itertools import product
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
HASHES = {
    "adaptive.csv": "95219c6e660352e268d088a9e9958c0fd5f320d117dc72b740c7f7377b98833d",
    "paired-ns.csv": "4940bb462015ada75e5cd89ba5d59f71514d75ab0851a4c94c5538293d7716b1",
}
RUNS = {"control": 6, "probe": 12}
EXTENTS = {"lower": min, "upper": max}
LANES = list(product(RUNS, EXTENTS))


def require(test, detail):
    if not test:
        raise ValueError(detail)


def read(name):
    data = (ROOT / name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == HASHES[name], name)
    return list(csv.DictReader(StringIO(data.decode("ascii"))))


def key(row):
    return row["circuit"], row["step"]


def original_ratio(row):
    def elapsed(build):
        return median(float(row[f"{build}_repeat_{i}"]) for i in range(1, 6))

    ratio = elapsed("sdim") / elapsed("baseline")
    require(isclose(ratio, float(row["warm_ratio"]), rel_tol=1e-12), key(row))
    return ratio


def read_cases():
    rows = read("adaptive.csv")
    cases = {key(row): row for row in rows}
    require(len(rows) == len(cases) == 9, "adaptive cases")
    require(sum(step == "measure_sample" for _, step in cases) == 7, "record cases")
    require(sum(step == "frame_sample" for _, step in cases) == 2, "detector cases")
    for row in rows:
        require(row["layout"] == "default" and row["unit"] == "s/shot", key(row))
        require(original_ratio(row) > 1.05, key(row))
    return cases


def read_turns(cases):
    rows = read("paired-ns.csv")
    require(len(rows) == 324, "match count")
    result = {}
    for run, extent in LANES:
        for turn in range(1, RUNS[run] + 1):
            group = [r for r in rows if (r["run"], r["extent"], int(r["turn"])) == (run, extent, turn)]
            require(len(group) == 9 and set(map(key, group)) == cases.keys(), (run, extent, turn))
            first = True
            for i, record in enumerate(group, 1):
                pair = key(record)
                case = cases[pair]
                batch = EXTENTS[extent](int(case[f"{b}_batch_shots"]) for b in ("baseline", "sdim"))
                require(int(record["position"]) == i and int(record["shots"]) == batch, pair)
                require(record["lead"] == ("base" if turn % 2 else "new"), pair)
                measurement = record["step"] == "measure_sample"
                require(int(record["first_measurement"]) == int(measurement and first), pair)
                first = first and not measurement
                times = [int(v) for k, v in record.items() if k.endswith("_ns")]
                require(len(times) == 16 and min(times) > 0, pair)
                result.setdefault((pair, run, extent), []).append(record)
    require(len(result) == 36, "lane coverage")
    return result


def summarize(pair, run, extent, records):
    batch = int(records[0]["shots"])

    def elapsed(record, build):
        return median(int(record[f"{build}_warm_{i}_ns"]) for i in range(1, 8))

    base = [elapsed(r, "base") for r in records]
    new = [elapsed(r, "new") for r in records]
    ratios = [n / b for n, b in zip(new, base, strict=True)]
    first = [int(r["new_first_16_ns"]) / int(r["base_first_16_ns"]) for r in records]
    return dict(circuit=pair[0], step=pair[1], run=run, extent=extent, shots=batch,
                pairs=len(records), base_ns_per_shot=median(base) / batch, new_ns_per_shot=median(new) / batch,
                warm_ratio=median(ratios), base_leads=median(ratios[::2]), new_leads=median(ratios[1::2]),
                low=min(ratios), high=max(ratios), above_105=sum(r > 1.05 for r in ratios),
                first_16_ratio=median(first), first_measurement_count=sum(int(r["first_measurement"]) for r in records))


def csv_text(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def tables(cases, rows, comparisons):
    lines = [
        "# Matched qudit comparisons", "",
        "Times are integrated build divided by reference. A ratio of 0.98 means 2% less time.",
        "The [methods](README.md) describe the two schedules and the [full table](summary.csv) gives both order medians.", "",
        "## Warm trials", "",
        "| Circuit | Step | Adaptive | Control low | Control high | Probe low | Probe high |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for pair, original in cases.items():
        values = [original_ratio(original)] + [rows[pair, *lane]["warm_ratio"] for lane in LANES]
        fields = " | ".join(f"{v:.4f}" for v in values)
        lines.append(f"| {pair[0]} | {pair[1]} | {fields} |")
    lines.extend([
        "", "## Variation by order and batch", "",
        "Low and high use the smaller and larger original batch sizes, respectively. The order columns count",
        "case medians above 1.05 when the named build ran first. The final columns cover individual pairs.", "",
        "| Run | Batch | Faster cases | Worst median | Reference leads | Integrated leads | Pairs over 1.05 | Worst pair |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for run, extent in LANES:
        group = [rows[pair, run, extent] for pair in cases]
        faster = sum(g["warm_ratio"] < 1 for g in group)
        worst = max(g["warm_ratio"] for g in group)
        ref = sum(g["base_leads"] > 1.05 for g in group)
        new = sum(g["new_leads"] > 1.05 for g in group)
        over = sum(g["above_105"] for g in group)
        total = sum(g["pairs"] for g in group)
        high = max(g["high"] for g in group)
        lines.append(f"| {run} | {extent} | {faster}/9 | {worst:.4f} | {ref}/9 | {new}/9 | {over}/{total} | {high:.4f} |")
    lines.extend([
        "", "## First 16 shots within the worker", "",
        "The first call for each selected stage follows any earlier stage primers. Other circuits in the worker",
        "may already have populated common caches. These ratios are separate from the warm gate.", "",
        "| Circuit | Step | Control low | Control high | Probe low | Probe high |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for pair in cases:
        values = [rows[pair, *lane]["first_16_ratio"] for lane in LANES]
        fields = " | ".join(f"{v:.4f}" for v in values)
        lines.append(f"| {pair[0]} | {pair[1]} | {fields} |")
    lines.extend([
        "", "## Where the record call occurs", "",
        "Each build visits the circuits in the same shuffled order as its partner. This groups 16-shot",
        "record calls by position in a worker. The two positions have different circuit mixes.", "",
        "| Run | Position | Pairs | Median | Reference leads | Integrated leads | Pairs over 1.05 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for run in RUNS:
        for flag, label in ((1, "first record"), (0, "later record")):
            group = [r for (p, k, _), turn in comparisons.items() if k == run and p[1] == "measure_sample"
                     for r in turn if int(r["first_measurement"]) == flag]
            ratios = [int(r["new_first_16_ns"]) / int(r["base_first_16_ns"]) for r in group]
            require(len(group) == 2 * RUNS[run] * (1 if flag else 6), (run, flag))
            orders = [median(x for x, r in zip(ratios, group, strict=True) if r["lead"] == role)
                      for role in ("base", "new")]
            lines.append(f"| {run} | {label} | {len(group)} | {median(ratios):.5f} "
                         f"| {orders[0]:.5f} | {orders[1]:.5f} | {sum(x > 1.05 for x in ratios)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate derived tables")
    args = parser.parse_args()
    cases = read_cases()
    comparisons = read_turns(cases)
    rows = {k: summarize(*k, records) for k, records in comparisons.items()}
    for name, content in (("summary.csv", csv_text(list(rows.values()))), ("tables.md", tables(cases, rows, comparisons))):
        path = ROOT / name
        if args.write:
            path.write_bytes(content.encode())
        require(path.read_bytes() == content.encode(), name)
        print(name, "OK")
    misses = sum(r["warm_ratio"] > 1.05 for r in rows.values())
    outliers = sum(r["above_105"] for r in rows.values())
    print(f"Over 1.05 warm time ratio in {misses} of 36 medians and {outliers} of 324 individual pairs")


if __name__ == "__main__":
    main()
