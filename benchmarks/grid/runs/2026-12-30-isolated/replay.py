"""Replay measured comparisons and changes from the JSON lines, with the standard library."""
import argparse
from collections import Counter
import csv
from io import StringIO
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "2026-12-30-compiled"
MODES = ("first", "memory")
INPUTS = ("first",)
PREVIOUS_REV = "3def83e36238"
CURRENT_REV = "3def83e36238"
TOOLS = ("stim", "xtim", "pymatching", "quickqudits")
REFERENCE = ("sdim", "sdim_measured", "sdim_method_phase", "sdim_reference_phase")
KEY = ("circuit", "step", "batch", "output", "mode", "threads", "tool")
COLUMNS = ("measure_sample", "one_shot", "one_shot_again")
DISPLAY = {"stim": "Stim", "xtim": "xtim", "pymatching": "PyMatching", "quickqudits": "QuickQudits"}
MODENAME = {"first": "First call", "warm": "Warm", "memory": "Peak memory"}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def csv_rows(folder, name):
    with (folder / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read(folder, rev):
    values = {}
    sizes = Counter()
    for mode in INPUTS:
        cases = set()
        versions = set()
        seen = set()
        with (folder / (mode + ".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["event"] == "header":
                    args = r["argv"]
                    for name, expected in (("--orders", "2"), ("--threads", "1"), ("--repeats", "5"), ("--mode", mode)):
                        require(args[args.index(name) + 1] == expected, (mode, name))
                    cases.add(args[args.index("--circuits") + 1])
                    continue
                if r["event"] == "versions":
                    versions.add(r["tool"])
                    if r["tool"] == "sdim":
                        require(r["versions"]["commit"] == rev and r["versions"]["dirty"] is False, rev)
                    continue
                if r["event"] != "cell":
                    continue
                key = (r["tool"], r["circuit"], r["step"], r["batch"], r["output"], mode, r["order"])
                require(key not in seen and r["mode"] == mode and r["order"] in (0, 1) and r["threads"] == 1, key)
                seen.add(key)
                sizes[mode] += 1
                if r["status"] != "ok":
                    require(not r.get("values"), key)
                    values[key] = None
                    continue
                raw = r["values"]
                require(raw and all(x > 0 and isfinite(x) for x in raw), key)
                if mode == "first":
                    require(len(raw) == 5, key)
                    if r["step"] != "script":
                        require(len(r["peaks"]) == len(r["added"]) == 5, key)
                        require(all(isfinite(p) and p > 0 for p in r["peaks"]), key)
                values[key] = r
        require(len(cases) == 18 and versions == set(TOOLS + REFERENCE), (cases, versions))
    return values, sizes


def rating(a, b):
    if any(x is None and y is not None for x, y in zip(a, b)):
        return "failed"
    if None in b:
        return "one order"
    if all(x <= y * 0.97 for x, y in zip(a, b)):
        return "win"
    if all(x >= y * 1.03 for x, y in zip(a, b)):
        return "loss"
    return "tie"


def pairs(records, view):
    reference = "sdim_measured" if view == "measurements" else "sdim"
    table = {}
    for t, case, step, batch, form, timing, order in records:
        if t != reference or order != 0:
            continue
        if view == "measurements" and step not in COLUMNS:
            continue
        for mode in ((timing, "memory") if timing == "first" else (timing,)):
            field = "peaks" if mode == "memory" else "values"

            def pick(name, layouts, pos):
                candidates = []
                for layout in layouts:
                    result = records.get((name, case, step, batch, layout, timing, pos))
                    if result and result.get(field):
                        candidates.append((median(result[field]), layout, result))
                return min(candidates, key=lambda item: item[0], default=(None, None, None))

            our = [pick(t, [form], i) for i in range(2)]
            if mode == "memory" and not all(x[0] for x in our):
                continue
            layouts = [form]
            if view == "grid" and form == "default" and mode != "memory":
                layouts.append("packed")
            for other in TOOLS:
                right = [pick(other, layouts, i) for i in range(2)]
                if not any(x[0] for x in right):
                    continue
                if view != "grid":
                    if not all(x[2] and len(x[2][field]) == 5 for x in our + right):
                        continue
                    differing = step in COLUMNS and other in ("stim", "quickqudits")
                    if (view == "fixed" and differing) or (view == "measurements" and not differing):
                        continue
                key = tuple("" if x is None else str(x) for x in (case, step, batch, form, mode, 1, other))
                require(key not in table, key)
                a, b = [x[0] for x in our], [x[0] for x in right]
                data = dict(zip(KEY, key))
                data["verdict"] = rating(a, b)
                for i in (0, 1):
                    l, r = our[i][2], right[i][2]
                    if l and r:
                        require(l["unit"] == r["unit"], key)
                        if l.get("shots_sha") and r.get("shots_sha"):
                            require(l["shots_sha"] == r["shots_sha"], key)
                    data["sdim_" + str(i)] = a[i]
                    data["other_" + str(i)] = b[i]
                    data["other_output_" + str(i)] = right[i][1] or ""
                    data["ratio_" + str(i)] = a[i] / b[i] if a[i] and b[i] else None
                data["unit"] = "MiB" if mode == "memory" else next(x[2]["unit"] for x in right if x[2])
                data["ratio"] = sqrt(data["ratio_0"] * data["ratio_1"]) if all(a + b) else None
                table[key] = data
    return table


def check_csv(folder, table, cells_file, totals_file):
    seen = set()
    for row in csv_rows(folder, cells_file):
        key = tuple(row[k] for k in KEY)
        require(key in table and key not in seen, key)
        seen.add(key)
        for label, expect in table[key].items():
            if isinstance(expect, (float, int)):
                require(isclose(float(row[label]), expect, rel_tol=1e-12), (key, label, expect))
            else:
                require(row[label] == (expect or ""), (key, label, expect, row[label]))
    require(seen == set(table), (cells_file, len(table), len(seen)))
    seen = set()
    for row in csv_rows(folder, totals_file):
        mode, against = row["mode"], row["against"]
        require((mode, against) not in seen, (mode, against))
        seen.add((mode, against))
        group = [r for r in table.values() if r["mode"] == mode and against in ("all", r["tool"])]
        counts = Counter(r["verdict"] for r in group)
        require(len(group) == int(row["pairs"]), row)
        for name, result in zip(("won", "level", "lost", "no_time", "one_order"), ("win", "tie", "loss", "failed", "one order")):
            require(int(row[name]) == counts[result], (row, name))
        for name in ("win", "loss"):
            ratios = [r["ratio"] for r in group if r["verdict"] == name]
            observed = row[name + "_ratio"]
            require(isclose(float(observed), median(ratios), rel_tol=1e-12) if ratios else not observed, row)
    require(seen == {(m, t) for m in MODES for t in ("all",) + TOOLS}, totals_file)

def summarize(table, mode, other=None):
    return Counter(r["verdict"] for r in table.values() if r["mode"] == mode and (other is None or r["tool"] == other))


def counts(group):
    return "/".join(str(group[r]) for r in ("win", "tie", "loss", "failed", "one order"))


def fastest(table):
    """Choose the lowest available rival median in each order, including a change of tool."""
    groups = {}
    for key, data in table.items():
        groups.setdefault(key[:-1], []).append(data)
    result = {}
    for k, options in groups.items():
        a, b = [], []
        row = dict(zip(KEY[:-1], k))
        for i in ("0", "1"):
            fastest_row = min((r for r in options if r["other_" + i]), key=lambda r: r["other_" + i], default=None)
            row["tool_" + i] = fastest_row["tool"] if fastest_row else ""
            row["other_output_" + i] = fastest_row["other_output_" + i] if fastest_row else ""
            row["sdim_" + i] = options[0]["sdim_" + i]
            row["other_" + i] = fastest_row["other_" + i] if fastest_row else None
            a.append(row["sdim_" + i])
            b.append(row["other_" + i])
        row["verdict"] = rating(a, b)
        row["unit"] = options[0]["unit"]
        row["ratio"] = sqrt((a[0] / b[0]) * (a[1] / b[1])) if all(a + b) else None
        result[k] = row
    return result


def as_csv(items):
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=tuple(items[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return output.getvalue()


def describe(old, new, previous_name, current_name):
    lines = [
        "# Where the results changed", "",
        f"We compared {previous_name} and {current_name} on the same SDIM tree. Each run has its own rival timings.",
        "A changed result can reflect a change on either side. Times and peak memory are separate.",
        "Each group lists wins / level / losses / missing SDIM results / one-order results.",
        "A win requires at least 3% less time or memory in both orders. A loss requires at least 3% more in both orders.",
        "Level covers smaller gaps and differences that change direction. The two incomplete categories are unscored.", "",
        "## Against each tool", "",
        "| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |",
        "|---|---|---:|---:|---:|---:|",
    ]
    changes, reverse, strongest = [], [], []
    for view, earlier, current in (("grid", old["grid"], new["grid"]), ("fixed", old["fixed"], new["fixed"]),
                                   ("measurements", old["measurements"], new["measurements"])):
        if view == "fixed":
            lines.extend([
                "", "## Same layout with five measurements in both orders", "",
                "This view fixes the format on both sides. It drops the measurement and one-shot comparisons with",
                "Stim and QuickQudits where SDIM can include extra RESET columns. The number of complete pairs can change.", "",
                "| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |",
                "|---|---|---:|---:|---:|---:|",
            ])
        if view == "measurements":
            lines.extend([
                "", "## Measurement columns only", "",
                "Here the separate SDIM option omits RESET columns. Its measurement and one-shot rows use the same",
                "layout and five measurements per order against Stim and QuickQudits. They stay outside the main counts.", "",
                "| Measurement | Opponent | Earlier | New | Loss to win | Win to loss |",
                "|---|---|---:|---:|---:|---:|",
            ])
        for mode in MODES:
            for tool in (None,) + TOOLS:
                first, last = summarize(earlier, mode, tool), summarize(current, mode, tool)
                if not first and not last:
                    continue
                switch = Counter((earlier[k]["verdict"], current[k]["verdict"]) for k in earlier.keys() & current.keys()
                                 if earlier[k]["mode"] == mode and tool in (None, earlier[k]["tool"]))
                lines.append(f"| {MODENAME[mode]} | {DISPLAY.get(tool, 'All')} | {counts(first)} | {counts(last)} | "
                             f"{switch['loss', 'win']} | {switch['win', 'loss']} |")
        for key in sorted(earlier.keys() | current.keys()):
            left = earlier.get(key, {})
            right = current.get(key, {})
            result = {"view": view, **dict(zip(KEY, key))}
            for prefix, row in (("earlier_", left), ("new_", right)):
                for label in ("verdict", "unit", "sdim_0", "sdim_1", "other_0", "other_1", "ratio",
                              "other_output_0", "other_output_1"):
                    result[prefix + label] = row.get(label, "absent" if label == "verdict" else "")
            if (result["earlier_verdict"], result["new_verdict"]) == ("win", "loss"):
                reverse.append(result)
            changes.append(result)
    lines.extend([
        "", "## Against the fastest available rival", "",
        "Each circuit, step, batch size and layout counts once. The fastest rival can differ between orders.",
        "Only the available tools in this grid compete. A single ratio is the geometric mean of the two order ratios.", "",
        "| Measurement | View | Earlier | New | Median ratio in wins | Median ratio in losses |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for view in ("grid", "fixed", "measurements"):
        previous, current = fastest(old[view]), fastest(new[view])
        for mode in MODES:
            group = [r for r in current.values() if r["mode"] == mode]
            if not group:
                continue
            values = []
            for verdict in ("win", "loss"):
                ratios = [r["ratio"] for r in group if r["verdict"] == verdict]
                values.append(f"{median(ratios):.3f}" if ratios else "—")
            lines.append(f"| {MODENAME[mode]} | {view} | {counts(summarize(previous, mode))} | "
                         f"{counts(summarize(current, mode))} | {values[0]} | {values[1]} |")
        strongest.extend(dict(view=view, **current[k]) for k in sorted(current))
    lines.extend([
        "", "## Wins that became losses", "",
        "The ratios divide SDIM time or peak memory by the other tool's value. The table shows each comparison once",
        "when the grid and fixed views agree. All other changes, including missing cases, remain in the CSV.", "",
        "| View | Measurement | Circuit | Step | Batch | Output | Rival | Earlier | New |",
        "|---|---|---|---|---:|---|---|---:|---:|",
    ])
    shown = set()
    for r in reverse:
        key = tuple(r[k] for k in KEY) + (r["earlier_ratio"], r["new_ratio"])
        if key in shown:
            continue
        shown.add(key)
        lines.append(f"| {r['view']} | {MODENAME[r['mode']]} | {r['circuit']} | {r['step']} | {r['batch'] or '—'} | "
                     f"{r['output'] or '—'} | {DISPLAY[r['tool']]} | {r['earlier_ratio']:.3f} | {r['new_ratio']:.3f} |")
    if not reverse:
        lines.append("| — | — | — | — | — | — | — | — | — |")
    lines.extend([
        "", "[All changes](changes.csv) · [Fastest rivals by input](fastest.csv) · [Run details](README.md)", "",
        "Use Python 3.11 or later to run ~python -IB replay.py~ from this directory with the neighboring earlier",
        "results present. The replay checks both sets of original measurements, reconstructs both comparison tables,",
        "checks their totals and verifies the environment comparison by input and step. It does not execute the simulators or verify output equality.", "",
    ])
    return {"changes.csv": as_csv(changes), "fastest.csv": as_csv(strongest),
            "changes.md": "\n".join(lines).replace("~", chr(96))}


def compare_inputs(left, right, grid_left, grid_right):
    """Compare like SDIM records once per order, regardless of how many rivals finished."""
    def statuses(folder):
        data = {}
        with (folder / "first.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                if r["event"] != "cell":
                    continue
                key = tuple(r[k] for k in (*KEY, "order"))
                require(key not in data, key)
                data[key] = (r["status"], r.get("unit"), r.get("shots_sha"))
        return data

    require(statuses(PREVIOUS) == statuses(HERE), "changed inputs, units or coverage")
    require(left.keys() == right.keys() and grid_left.keys() == grid_right.keys(), "incomplete matched sets")
    used = set()
    rows = []
    for case, step, batch, output, mode, threads, tool in sorted(grid_left):
        for order in (0, 1):
            key = (case, step, batch, output, mode, threads, order)
            if key in used:
                continue
            used.add(key)
            k = ("sdim", case, step, int(batch) if batch else None, output or None, "first", order)
            a, b = left[k], right[k]
            if a is None:
                require(b is None, k)
                continue
            field = "peaks" if mode == "memory" else "values"
            av, bv = median(a[field]), median(b[field])
            for grid, value in ((grid_left, av), (grid_right, bv)):
                require(grid[key[:-1] + (tool,)]["sdim_" + str(order)] == value, key)
            rows.append(dict(zip(KEY[:-1] + ("order",), key), unit="MiB" if mode == "memory" else a["unit"],
                             earlier=av, revised=bv, difference=bv - av, ratio=bv / av))
    summary = []
    for mode in MODES:
        choices = [r for r in rows if r["mode"] == mode]
        for step in ["all"] + sorted({r["step"] for r in choices}):
            group = [r for r in choices if step in ("all", r["step"])]
            units = {r["unit"] for r in group}
            def absolute(name):
                return median(r[name] for r in group) if len(units) == 1 else ""
            summary.append(dict(mode=mode, step=step, orders=len(group), unit=next(iter(units)) if len(units) == 1 else "",
                                earlier=absolute("earlier"), revised=absolute("revised"), paired_change=absolute("difference"),
                                paired_ratio=median(r["ratio"] for r in group),
                                lower=sum(r["difference"] < 0 for r in group),
                                equal=sum(r["difference"] == 0 for r in group),
                                higher=sum(r["difference"] > 0 for r in group)))
    return {"environment.csv": as_csv(rows), "environment-by-step.csv": as_csv(summary)}


def cross_check(earlier, revised):
    """Reclassify one change of measured medians at a time, keeping the other side fixed."""
    rows, summary = [], []
    for view in ("grid", "fixed", "measurements"):
        before, after = earlier[view], revised[view]
        require(before.keys() == after.keys(), (view, "coverage differed"))
        for key in sorted(before):
            old, new = before[key], after[key]
            def vote(ours, theirs):
                return rating([ours["sdim_" + n] for n in "01"], [theirs["other_" + n] for n in "01"])
            def side_ratio(side):
                obs = [(old[side + n], new[side + n]) for n in "01"]
                if not all(a and b for a, b in obs):
                    return None
                return sqrt((obs[0][1] / obs[0][0]) * (obs[1][1] / obs[1][0]))
            require(vote(old, old) == old["verdict"] and vote(new, new) == new["verdict"], key)
            change = dict(view=view, **dict(zip(KEY, key)))
            change.update(earlier=old["verdict"], revised=new["verdict"],
                          replace_sdim=vote(new, old), replace_opponent=vote(old, new),
                          sdim_factor=side_ratio("sdim_"), opponent_factor=side_ratio("other_"),
                          same_layouts=all(old["other_output_" + n] == new["other_output_" + n] for n in "01"))
            rows.append(change)
        for mode in MODES:
            for tool in ("all", *TOOLS):
                group = [c for c in rows if c["view"] == view and c["mode"] == mode and tool in ("all", c["tool"])]
                if not group:
                    continue
                for a, b in (("loss", "win"), ("win", "loss")):
                    changed = [r for r in group if r["earlier"] == a and r["revised"] == b]
                    counts = Counter((r["replace_sdim"] == b, r["replace_opponent"] == b) for r in changed)
                    summary.append(dict(view=view, mode=mode, opponent=tool, earlier=a, revised=b,
                                        total=len(changed), sdim_only=counts[True, False],
                                        opponent_only=counts[False, True], either=counts[True, True],
                                        neither=counts[False, False],
                                        layout_change=sum(not r["same_layouts"] for r in changed)))
    return {"cross-check.csv": as_csv(rows), "reversals.csv": as_csv(summary)}


def consistent_results(earlier, revised):
    """Require the same direction and the full 3% margin in both orders of both runs."""
    rows, totals = [], []
    for view in ("grid", "fixed", "measurements"):
        for opponent in ("fastest", *TOOLS):
            def subset(tables):
                table = tables[view]
                if opponent == "fastest":
                    return fastest(table)
                return {k[:-1]: row for k, row in table.items() if k[-1] == opponent}
            before, after = subset(earlier), subset(revised)
            require(before.keys() == after.keys(), ("unmatched inputs", view, opponent))
            for key in sorted(before):
                first, second = before[key], after[key]
                require(first["unit"] == second["unit"], key)
                a = [rec["sdim_" + i] for rec in (first, second) for i in "01"]
                b = [rec["other_" + i] for rec in (first, second) for i in "01"]
                verdict = rating(a, b)
                if verdict in ("win", "loss"):
                    require(first["verdict"] == second["verdict"] == verdict, key)
                ratios = [x / y if x and y else None for x, y in zip(a, b)]
                complete = all(x is not None for x in ratios)
                worst = max(ratios) if complete else None
                best = min(ratios) if complete else None
                reduction = max(0, 1 - 0.97 / worst) if complete else None
                row = dict(view=view, opponent=opponent, **dict(zip(KEY[:-1], key)))
                row.update(unit=first["unit"], earlier=first["verdict"], revised=second["verdict"],
                           verdict=verdict, minimum_ratio=best, maximum_ratio=worst, cut_for_win=reduction)
                for tag, rec in (("earlier", first), ("revised", second)):
                    for i in "01":
                        row[tag + "_tool_" + i] = rec.get("tool_" + i, opponent)
                        row[tag + "_output_" + i] = rec["other_output_" + i]
                rows.append(row)
            for mode in MODES:
                group = [r for r in rows if (r["view"], r["opponent"], r["mode"]) == (view, opponent, mode)]
                if not group:
                    continue
                for step in ["all", *sorted({r["step"] for r in group})]:
                    work = [r for r in group if step == "all" or r["step"] == step]
                    n = Counter(r["verdict"] for r in work)
                    wins = [r["maximum_ratio"] for r in work if r["verdict"] == "win"]
                    losses = [r["minimum_ratio"] for r in work if r["verdict"] == "loss"]
                    cuts = [r["cut_for_win"] for r in work if r["verdict"] == "loss"]
                    totals.append(dict(view=view, opponent=opponent, mode=mode, step=step, total=len(work),
                                       won=n["win"], mixed=n["tie"], lost=n["loss"],
                                       incomplete=n["failed"] + n["one order"],
                                       median_weakest_win=median(wins) if wins else None,
                                       median_smallest_loss=median(losses) if losses else None,
                                       median_cut_for_win_on_losses=median(cuts) if cuts else None))
    return {"both-runs.csv": as_csv(rows), "both-runs-totals.csv": as_csv(totals)}


def check_stages(grid):
    """Reconcile every post-reset stage with the peak comparisons that selected it."""
    memory = {k[:4] + (k[-1],): v for k, v in grid.items() if k[4] == "memory"}
    paired = {k: v for k, v in memory.items() if v["verdict"] in ("tie", "loss")}
    cases = {}
    for key in paired:
        cases.setdefault(key[:4], set()).add(key[-1])
    expected = {k + ("sdim",) for k in cases}
    expected.update(k for k in memory if k[:4] in cases and k[-1] in ("stim", "xtim", "pymatching"))
    workers = {}
    for line in (HERE / "stages.jsonl").read_text().splitlines():
        entry = json.loads(line)
        base = tuple("" if x is None else str(x) for x in entry["key"])
        key = base + (entry["tool"],)
        require(key in expected and key not in workers, ("stage worker", key))
        require(sorted(entry["lost_to"]) == sorted(cases[base]), ("rivals", key))
        require(entry["total"] > 0 and sum(entry[f] for f in "abcd") == entry["total"], ("stage sum", key))
        workers[key] = entry
    require(expected == workers.keys(), "incomplete stages")
    seen = set()
    for row in csv_rows(HERE, "stage-pairs.csv"):
        key = tuple(row[n] for n in ("circuit", "step", "batch", "output", "tool"))
        require(key in paired and key not in seen and paired[key]["verdict"] == row["verdict"], key)
        seen.add(key)
        ours, other = workers[key[:4] + ("sdim",)], workers[key]
        group = "W13" if ours["d"] - other["d"] <= 0.03 * other["total"] else "W12"
        require(row["group"] == group, key)
        for label, values in (("sdim", ours), ("other", other)):
            for field, name in zip(("a", "b", "c", "d", "total"), ("numpy", "imports", "prime", "work", "peak")):
                require(float(row[f"{label}_{name}_mib"]) == values[field], (key, name))
    require(seen == paired.keys(), "incomplete stage pairs")
    print(len(workers), "stage workers for", len(cases), "cases and", len(seen), "pairs verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write derived files after checking the underlying results")
    args = parser.parse_args()
    sets, inputs = [], []
    for folder, commit in ((PREVIOUS, PREVIOUS_REV), (HERE, CURRENT_REV)):
        records, sizes = read(folder, commit)
        require(all(sizes[m] == 13000 for m in INPUTS), sizes)
        tables = {name: pairs(records, name) for name in ("grid", "fixed", "measurements")}
        check_csv(folder, tables["grid"], "comparisons.csv", "totals.csv")
        check_csv(folder, tables["fixed"], "fixed-comparisons.csv", "fixed-layout.csv")
        print(folder.name, dict(sizes), {view: len(rows) for view, rows in tables.items()})
        inputs.append(records)
        sets.append(tables)
    output = describe(*sets, "the compiled benchmark", "the compiled benchmark with version checks in separate processes and a smaller converter")
    check_stages(sets[1]["grid"])
    output.update(cross_check(*sets))
    output.update(consistent_results(*sets))
    output.update(compare_inputs(*inputs, sets[0]["grid"], sets[1]["grid"]))
    for name, data in output.items():
        path = HERE / name
        if args.write:
            path.write_bytes(data.encode())
        require(path.read_bytes() == data.encode(), name)
    print("Comparison medians, ratios, outcomes, changes and fastest rivals verified.")


if __name__ == "__main__":
    main()
