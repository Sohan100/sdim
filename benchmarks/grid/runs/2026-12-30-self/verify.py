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


def self_control(path):
    rows = grid(path / "sweeps.csv")
    summary = []
    for name in ("all", *STAGES):
        subset = [r for r in rows if name == "all" or r["cell"].endswith("/" + name)]
        summary.append(dict(step=name, cells=len(subset), equal=sum(r["equal"] for r in subset),
                            over5=sum(r["over5"] for r in subset),
                            equal_over5=sum(r["over5"] * r["equal"] for r in subset),
                            reverse_over5=sum(r["reverse_over5"] for r in subset),
                            reverse_equal_over5=sum(r["reverse_over5"] * r["equal"] for r in subset),
                            paired_label_ratio_median=median(r["ratio"] for r in subset)))
    return {"cells.csv": as_csv(rows), "summary.csv": as_csv(summary)}




INPUTS = ['sweeps.csv']
replay = self_control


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
