"""Rebuild the December Linux memory tables with the Python standard library."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "2026-12-29"
MIB = 2**20
NAMES = ("rot-d3", "rot-d11")
STEPS = ("frame_sample", "measure_sample")
FORMATS = ("default", "packed", "int64")
BATCHES = (1, 64, 1024, 65536, 1048576)
INPUTS = {
    ARCHIVE / "first.jsonl": "026897ed5b45bb81ffc738556e25b3d7c4a98925e16d34b69abc1bd4e69e75b8",
    ARCHIVE / "memory-by-order.csv": "01f47b6832e2c3d4949dbe422d0871f2c3c965d0c2374824ed6852cdf1aec82a",
    HERE / "resident.csv": "5af49bdc8d3f3412e0d43edecc4f2d93a03309bb3d5b42bf032a2e3bbc95aa96",
    HERE / "outputs.csv": "2757b48252125514c23ab38c0e1f4f159fec81f4b8bbb3fbd69ded672a9110c5",
    HERE / "allocations.csv": "00b9ff14c083d39885cb35efb9f6d6c51b915612d6726fad5610b23c3111178e",
    HERE / "retention.csv": "a4f56f186d310d6af6a6ba61321c39a54fd7c0f2e9174b923b2b772a59422931",
}
ALL = list(product(NAMES, STEPS, BATCHES, FORMATS))
CASES = [key for key in ALL if not (key[0] == "rot-d11" and key[2:] == (1048576, "int64"))]


def check(value, detail):
    if not value:
        raise ValueError(detail)


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def csv_text(records):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return f.getvalue()


def field_median(group, name):
    return median(float(r[name]) for r in group)


def key(r):
    return r["name"], r["step"], int(r["batch"]), r["output"]


def archive():
    paired = rows(ARCHIVE / "memory-by-order.csv")
    check(len(paired) == 1546, "archived order records")

    def summary(items):
        return tuple(field_median(items, f"sdim_{k}_mib") for k in ("held", "peak"))

    check(summary(paired) == (46, 70), "full paired medians")
    for name, step in product(NAMES, STEPS):
        group = [r for r in paired if r["circuit"] == name and r["step"] == step]
        check(len(group) == (30 if step == STEPS[0] else 20), (name, step))
        check(summary(group) == (46, 62), "group medians")
    records = {}
    with (ARCHIVE / "first.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["event"] != "cell" or r["tool"] != "sdim":
                continue
            k = r["circuit"], r["step"], r["batch"], r["output"]
            if k not in ALL:
                continue
            sample = (*k, r["order"])
            check(sample not in records and r["threads"] == 1, sample)
            if k not in CASES:
                check(r["status"] == "too large", k)
                records[sample] = None
                continue
            check(r["status"] == "ok" and len(r["peaks"]) == len(r["added"]) == 5, k)
            held = [p - delta for p, delta in zip(r["peaks"], r["added"])]
            records[sample] = (median(held), median(r["peaks"]))
    check(set(records) == {(*k, order) for k in ALL for order in (0, 1)}, "raw baseline")
    return records


def table_lookup():
    records = {}
    for r in rows(HERE / "outputs.csv"):
        name, step, n, fmt = key(r)
        k = (*key(r), int(r["rep"]), r["kind"])
        check(k not in records, k)
        d = int(name[5:])
        det = d * (d*d - 1)
        meas = (d + 1) * (d*d - 1) + 1
        check(tuple(int(r[x]) for x in ("detectors","observables","measurements","resets"))
              == (det, 1, meas, meas), k)
        columns = (det, 1) if step == STEPS[0] else (2*meas, 0)
        if fmt == "packed":
            columns = tuple((v+7)//8 for v in columns)
        width = 8 if fmt == "int64" else 1
        check(r["dtype"] == ("int64" if width == 8 else "uint8"), k)
        check((int(r["columns"]), int(r["observable_columns"])) == columns, k)
        check(int(r["output_bytes"]) == n * width * sum(columns), k)
        estimate = n * (det+1 if step == STEPS[0] else meas) * (1/8 if fmt == "packed" else width)
        check(float(r["estimate_bytes"]) == estimate <= 2e9, k)
        records[k] = r
    detail = [r for r in records.values() if r["kind"] == "detail"]
    check(len(records) == 246 and len(detail) == 174, "payload coverage")
    check(sum(int(r["output_bytes"]) > 2e9 for r in detail) == 3, "2 GB screen")
    check(sum(int(r["output_bytes"]) != float(r["estimate_bytes"]) for r in detail) == 117, "estimate")
    return records


def memory():
    stages = {
        "imports": ("worker", "numpy", "sdim", "native", "versions", "reset", "setup", "done"),
        "anchor": ("reset", "setup", "released", "done"),
        "detail": ("reset", "setup", "live", "released", "done"),
        "retain": ("reset", "setup", "live", "released", "third", "fourth_live", "fourth_released", "done"),
    }
    resident = defaultdict(dict)
    for r in rows(HERE / "resident.csv"):
        k = (*key(r), int(r["rep"]), r["kind"])
        values = {a[:-4]:int(v) for a, v in r.items() if a.endswith("_kib")}
        check(all(v >= 0 for v in values.values()), k)
        check(values["total"] == sum(values[v] for v in
              ("native", "numpy", "python", "support", "other", "anon")), k)
        check(r["stage"] not in resident[k], k)
        resident[k][r["stage"]] = values
    want = {(*k, i, kind) for k in CASES for i in range(3) for kind in stages
            if (kind != "imports" or k[2:] == (1, "packed")) and
            (kind != "retain" or k[2] in (1, 1024))}
    check(resident.keys() == want and len(want) == 432, "process coverage")
    for k, v in resident.items():
        check(tuple(v) == stages[k[-1]], k)
    return resident


def traces():
    by_stage = {}
    largest = 0
    for r in rows(HERE / "allocations.csv"):
        k = (*key(r), int(r["rep"]), r["stage"])
        check(k not in by_stage, k)
        current = int(r["scope_current_bytes"])
        groups = ("python_sdim", "python_sdim_caller", "python_other", "numpy_data", "other_domain")
        counted = sum(int(r[g + "_bytes"]) for g in groups)
        largest = max(largest, abs(counted - current))
        check(0 < current <= int(r["scope_peak_bytes"]), k)
        by_stage[k] = r
    stages = ("reset", "setup", "live", "released")
    check(set(by_stage) == {(*k, i, tag) for k in CASES for i in range(3) for tag in stages}, "tracing")
    check(largest == 124, "tracer counter difference")
    return by_stage


def derive(reference, samples, storage, traced):
    result = []
    for k in CASES:
        name, step, n, fmt = k
        detail = [samples[*k, i, "detail"] for i in range(3)]
        anchor = [samples[*k, i, "anchor"] for i in range(3)]
        plans = [storage[*k, i, "detail"] for i in range(3)]

        def snapshot(tag, column="total"):
            return median(item[tag][column] for item in detail) / 1024

        def change(first, last):
            return median(item[last]["total"] - item[first]["total"] for item in detail) / 1024

        def count(field):
            values = {int(r[field]) for r in plans}
            check(len(values) == 1, (k, field))
            return values.pop()

        row = dict(circuit=name, step=step, shots=n, layout=fmt)
        for order in (0, 1):
            old, peak = reference[*k, order]
            row[f"original_reset_{order}"] = old
            row[f"original_peak_{order}"] = peak
        row.update(
            anchor_reset=median(x["reset"]["rss"] for x in anchor)/1024,
            anchor_peak=median(x["released"]["hwm"] for x in anchor)/1024,
            detail_reset=snapshot("reset","rss"), detail_peak=snapshot("live","hwm"),
        )
        for tag in ("reset", "setup", "live", "released", "done"):
            row["pages_" + tag] = snapshot(tag)
        for tag in ("reset", "live"):
            for group in ("numpy", "native", "anon", "python", "support", "other"):
                row[f"{tag}_{group}"] = snapshot(tag, group)
        payload = count("output_bytes")
        row.update(
            setup_change=change("reset", "setup"),
            live_change=change("setup", "live"),
            released_change=change("setup", "released"),
            payload=payload/MIB, native_plan_bytes=count("native_plan_bytes"),
            live_change_minus_payload=change("setup", "live") - payload/MIB,
            estimate_bytes=float(plans[0]["estimate_bytes"]), output_bytes=payload,
        )
        for tag in ("reset", "setup", "live", "released"):
            for group in ("python_sdim", "python_sdim_caller", "numpy_data"):
                row[f"traced_{tag}_{group}"] = median(
                    int(traced[*k, i, tag][group+"_bytes"]) for i in range(3)
                ) / MIB
        result.append(row)
    return result


def pool_results():
    groups = defaultdict(dict)
    for r in rows(HERE / "retention.csv"):
        k = (*key(r), r["mode"])
        check(r["phase"] not in groups[k], k)
        groups[k][r["phase"]] = r
    phases = ("versions", "reset", "setup", "live1", "drop1", "live2", "drop2", "done", "gc", "trim")
    check(len(groups) == 36 and all(tuple(g) == phases for g in groups.values()), "retention")
    result = []
    for k, g in groups.items():
        name, step, n, fmt, mode = k
        check(int(g["trim"]["spare_bytes"]) == int(g["trim"]["retained_bytes"]) == 0, k)
        if mode != "on":
            check(all(int(row["retained_bytes"]) == int(row["spare_bytes"]) == 0 for row in g.values()), k)
            continue
        check(all((*k[:-1], m) in groups for m in ("fresh", "off")), k)
        delta = int(g["gc"]["rss_kib"]) - int(g["trim"]["rss_kib"])
        result.append(dict(circuit=name, step=step, shots=n, layout=fmt,
                           retained=int(g["drop2"]["retained_bytes"])/MIB,
                           spare=int(g["drop2"]["spare_bytes"])/MIB,
                           reclaimable=int(g["gc"]["lazy_free_kib"])/1024,
                           rss_released=delta/1024, hits=int(g["drop2"]["hits"])))
    check(len(result) == 12, "pool scenarios")
    return result


def display(records, samples, pools):
    lines = [
        "# Frame and measurement memory by cell", "",
        "All sizes are MiB, except the final column of the payload tables. See the [methods and limitations](README.md).",
        "The original fields use the two tool orders. The main cell tables report medians from three fresh workers per cell.",
        "The order of a pair of values is reset, then peak. A smaller peak than a simultaneous sum of resident pages can",
        "occur because Linux updates the process status counters in batches.", "",
        "## Imports, in separate workers", "",
        "The change column takes the median of the changes within each worker. File pages exclude anonymous copies.", "",
        "| After | All pages | Change | NumPy files | SDIM extension | Python runtime | Anonymous | Other files |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    imports = [v for k, v in samples.items() if k[-1] == "imports"]
    previous = None
    for tag in ("worker", "numpy", "sdim", "native", "versions", "reset", "setup"):
        def amount(field):
            return median(worker[tag][field] for worker in imports) / 1024

        delta = "-"
        if previous:
            delta = f"{median(v[tag]['total']-v[previous]['total'] for v in imports)/1024:.3f}"
        lines.append(f"| {tag} | {amount('total'):.3f} | {delta} | {amount('numpy'):.3f} | {amount('native'):.3f} | "
                     f"{amount('python'):.3f} | {amount('anon'):.3f} | {amount('other')+amount('support'):.3f} |")
        previous = tag
    lines.extend([
        "", "## Memory at reset and with the output live", "",
        "Each cell contributes once to a group median. The two stages use separate file and anonymous page counts.",
        "Direct Python counts come from traced allocations in different workers. They overlap with the page totals.", "",
        "| Circuit | Step | Stage | All pages | NumPy files | SDIM extension | Anonymous | Direct Python | Python with SDIM caller |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, step in product(NAMES, STEPS):
        group = [r for r in records if r["circuit"] == name and r["step"] == step]
        for tag in ("reset", "live"):
            keys = ["pages_"+tag] + [tag+"_"+k for k in ("numpy", "native", "anon")] + [
                "traced_"+tag+"_"+k for k in ("python_sdim", "python_sdim_caller")]
            values = " | ".join(f"{field_median(group, k):.3f}" for k in keys)
            lines.append(f"| {name} | {step} | {tag} | {values} |")

    for name, step in product(NAMES, STEPS):
        lines.extend([
            "", f"## {name} {step}", "",
            "The first three pairs are Linux process counters. The next three entries use mapped resident pages.",
            "Returned bytes follow the actual array shapes. The last column is selected capacity reported by the native plan.", "",
            "| Shots | Layout | Original 0 | Original 1 | Probe | Setup minus reset | Live minus setup | Released minus setup | Output | Plan KiB |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in records:
            if (r["circuit"], r["step"]) != (name, step):
                continue
            def pair(a, b):
                return f"{r[a]:.2f} / {r[b]:.2f}"

            a = pair("original_reset_0", "original_peak_0")
            b = pair("original_reset_1", "original_peak_1")
            d = pair("detail_reset", "detail_peak")
            lines.append(f"| {r['shots']:,} | {r['layout']} | {a} | {b} | {d} | {r['setup_change']:.3f} "
                         f"| {r['live_change']:.3f} | {r['released_change']:.3f} | {r['payload']:.6f} "
                         f"| {r['native_plan_bytes']/1024:.2f} |")
    lines.extend([
        "", "## Output allocation after two calls", "",
        "A separate worker holds the program while releasing each result. The table shows the ordinary pool and",
        "spare capacities, Linux LazyFree, the RSS decrease after disabling the pool and the second call’s reuse count.",
        "Capacity is a virtual size. The size of the reclaimable subset depends on memory pressure.", "",
        "| Circuit | Step | Shots | Layout | Ordinary | Spare | LazyFree | RSS decrease | Hits |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in pools:
        lines.append(f"| {r['circuit']} | {r['step']} | {r['shots']:,} | {r['layout']} | {r['retained']:.3f} "
                     f"| {r['spare']:.3f} | {r['reclaimable']:.3f} | {r['rss_released']:.3f} | {r['hits']} |")
    return "\n".join(lines) + "\n"


def main():
    check(sys.argv[1:] in ([], ["--write"]), "usage: python replay.py [--write]")
    for path, digest in INPUTS.items():
        check(sha256(path.read_bytes()).hexdigest() == digest, path.name)
    samples = memory()
    records = derive(archive(), samples, table_lookup(), traces())
    pools = pool_results()
    for name, content in (("cells.csv", csv_text(records)), ("tables.md", display(records, samples, pools))):
        path = HERE / name
        if sys.argv[1:]:
            path.write_bytes(content.encode("utf-8"))
        else:
            check(path.read_bytes() == content.encode("utf-8"), name)
        print(name, "OK")
    print("58 cells, 432 resident workers, 696 allocation snapshots and 36 output pool workers")


if __name__ == "__main__":
    main()
