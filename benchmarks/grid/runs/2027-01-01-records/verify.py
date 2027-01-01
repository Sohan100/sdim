"""Recompute the comparison rows from the measurements of the two orders."""
import csv
import math
from collections import Counter
from pathlib import Path


def rows(filename):
    with Path(__file__).with_name(filename).open(newline="") as f:
        yield from csv.DictReader(f)


def verify():
    times = {}
    for row in rows("measurements.csv"):
        key = tuple(row[k] for k in ("tool", "circuit", "step", "shots", "output", "mode", "order"))
        assert key not in times and key[-1] in ("0", "1")
        assert int(row["samples"]) == (1 if row["median_call_us"] else 5)
        assert int(row["calls"]) > 0
        times[key] = float(row["time_us"])
        if row["mode"] == "first":
            times[key[:-2] + ("memory", key[-1])] = float(row["peak_MiB"])
    assert all(t > 0 and math.isfinite(t) for t in times.values())
    expected = {}
    for (ref, c, step, shots, output, mode, order), ours in times.items():
        if ref not in ("sdim", "sdim_measured"):
            continue
        formats = [output]
        if mode != "memory" and output == "default":
            formats.append("packed")
        for rival in ("stim", "xtim", "quickqudits"):
            them = min((times.get((rival, c, step, shots, form, mode, order), math.inf)
                        for form in formats))
            if math.isfinite(them):
                k = (ref, c, step, shots, output, mode, rival)
                expected.setdefault(k, {})[order] = (ours, them)
    count = Counter()
    for row in rows("comparisons.csv"):
        k = tuple(row[i] for i in ("reference", "circuit", "step", "shots", "output", "mode", "rival"))
        values = expected.pop(k)
        assert set(values) == {"0", "1"}
        assert row["unit"] == ("MiB" if k[-2] == "memory" else "us")
        for order, (a, b) in values.items():
            assert math.isclose(a, float(row["sdim_" + order]), rel_tol=1e-12)
            assert math.isclose(b, float(row["rival_" + order]), rel_tol=1e-12)
        ratios = [a / b for a, b in values.values()]
        score = "win" if max(ratios) <= .97 else "loss" if min(ratios) >= 1.03 else "tie"
        assert score == row["verdict"]
        assert math.isclose(math.prod(ratios) ** -.5, float(row["rival_over_sdim"]), rel_tol=1e-12)
        count[k[0], k[-2], score] += 1
    assert not expected
    for key, n in sorted(count.items()):
        print(*key, n)


if __name__ == "__main__":
    verify()
