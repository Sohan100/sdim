"""
The win table of a results file.

    python benchmarks/grid/wins.py results.jsonl [more.jsonl ...] > wins.md

A row is one cell of sdim against one other tool. sdim wins it when its median is at least
3 percent below the other's in both run orders, and loses it when it is at least 3 percent above
in both, or when sdim has no time where the other tool has one. Anything else is a tie. Every
row that is not a win is listed. A call that is bit-packed is compared with bit-packed calls,
and sdim's unpacked output (dtype="auto") with the fastest form the other tool has.

Peak memory makes rows of its own, of mode "memory", by the same rule, from the cells of mode
"first", where a process has run nothing else, and only between the same forms of output. sdim's
own default output, int64, is in a table of its own. Runs with more than one thread get rows of their
own, and a table of how much faster each tool is with them.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter

from results import load, median

MARGIN = 0.03
ORDERS = (0, 1)
REFERENCE = "sdim"
# Verdicts in the order a summary shows them. Only "win" is a won row.
VERDICTS = ("win", "tie", "loss", "failed", "one order")


def verdict(ours: list, theirs: list) -> str:
    """
    The verdict of one row from the medians of each run order, None where an order has no time.
    "failed": the other tool has a time and sdim has none. "one order": only one order to compare.
    """
    pairs = [(a, b) for a, b in zip(ours, theirs) if b is not None]
    if any(a is None for a, _ in pairs):
        return "failed"
    if len(pairs) < len(ORDERS):
        return "one order"
    if all(a <= b * (1 - MARGIN) for a, b in pairs):
        return "win"
    if all(a >= b * (1 + MARGIN) for a, b in pairs):
        return "loss"
    return "tie"


def _by_row(data) -> dict:
    """{(circuit, step, batch, output, mode, threads): {tool: {order: cell}}}"""
    rows: dict = {}
    for (tool, circuit, step, batch, output, mode, order, threads), cell in data["cells"].items():
        key = (circuit, step, batch, output, mode, threads)
        rows.setdefault(key, {}).setdefault(tool, {})[order] = cell
    return rows


def _medians(orders: dict) -> list:
    return [median(orders.get(order)) for order in ORDERS]


def _peaks(orders: dict) -> list:
    """For each order the median peak memory in MiB, None where it was not measured."""
    out = []
    for order in ORDERS:
        row = orders.get(order)
        peaks = row.get("peaks") if row and row.get("status") == "ok" else None
        out.append(statistics.median(peaks) if peaks else None)
    return out


def _call_medians(orders: dict) -> list:
    """For each order the median call of a cell timed call by call, None for other cells."""
    out = []
    for order in ORDERS:
        row = orders.get(order)
        out.append(row.get("call_median") if row and row.get("status") == "ok" else None)
    return out


def _added(orders: dict) -> list:
    """For each order the median memory the step added to its process in MiB."""
    out = []
    for order in ORDERS:
        row = orders.get(order)
        added = row.get("added") if row and row.get("status") == "ok" else None
        out.append(statistics.median(added) if added else None)
    return out


# Decoding cells draw their own detectors. Rows whose two sides saw this much apart are marked.
FIRED_APART = 0.02


def _fired(orders: dict) -> float | None:
    """The mean number of fired detectors per shot a decode cell was handed, None where unknown."""
    seen = [c["fired_per_shot"] for c in orders.values() if c.get("status") == "ok" and "fired_per_shot" in c]
    return statistics.mean(seen) if seen else None


def _best(forms: list) -> list:
    """For each order the smallest time of several output forms."""
    return [min((t for t in times if t is not None), default=None) for times in zip(*forms)]


def table(data, reference: str = REFERENCE) -> list[dict]:
    """
    Every row: circuit, step, batch, output, mode, threads, tool, verdict, the medians of both
    orders of each side, and sdim's reason when it has no time. A cell where the other tool has
    no time either is not a row.
    """
    rows = _by_row(data)
    out = []
    for key, tools in sorted(rows.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        circuit, step, batch, output, mode, threads = key
        if reference not in tools:
            # sdim records only one of the forms a competitor has: handled from sdim's own rows.
            continue
        ours = _medians(tools[reference])
        forms = [output]
        if output == "default":
            forms.append("packed")
        names = set()
        for form in forms:
            names |= set(rows.get((circuit, step, batch, form, mode, threads), {}))
        # sdim's table leaves out sdim with other options, which has tables of its own.
        if reference == REFERENCE:
            names = {n for n in names if not n.startswith(REFERENCE + "_")}
        for tool in sorted(names - {reference}):
            theirs = _best([_medians(rows.get((circuit, step, batch, form, mode, threads), {}).get(tool, {}))
                            for form in forms])
            if all(t is None for t in theirs):
                continue
            result = verdict(ours, theirs)
            # At one shot the values are means over every call. The median call is shown too, and
            # a row is marked where it gives another verdict.
            middle = _call_medians(tools[reference])
            other_middle = _best([_call_medians(rows.get((circuit, step, batch, form, mode, threads), {})
                                                .get(tool, {})) for form in forms])
            by_median = None
            if any(m is not None for m in middle) and any(m is not None for m in other_middle):
                by_median = verdict(middle, other_middle)
            reason = ""
            if result == "failed":
                reason = next((f"{c['status']}: {c.get('reason', '')}" for c in tools[reference].values()
                               if c.get("status") != "ok"), "")
                if reason.startswith("too large") and output == "default":
                    # A limit of the byte output, not a crash. Say whether the bit-packed cell runs.
                    packed = rows.get((circuit, step, batch, "packed", mode, threads), {}).get(reference, {})
                    runs = any(c.get("status") == "ok" for c in packed.values())
                    reason += ", packed output runs here" if runs else ", no packed output here either"
            fired = (_fired(tools[reference]), _fired(rows.get(key, {}).get(tool, {})))
            if None not in fired and abs(fired[0] - fired[1]) > FIRED_APART * max(fired):
                reason = f"fired detectors per shot differ: {fired[0]:.3g} and {fired[1]:.3g}"
            shots = [{c["shots_sha"] for c in side.values() if "shots_sha" in c}
                     for side in (tools[reference], rows.get(key, {}).get(tool, {}))]
            if all(shots) and shots[0] != shots[1]:
                reason = "the two sides were handed different shots"
            out.append({"circuit": circuit, "step": step, "batch": batch, "output": output, "mode": mode,
                        "threads": threads, "tool": tool, "verdict": result, "ours": ours, "theirs": theirs,
                        "reason": reason, "ours_median": middle, "theirs_median": other_middle,
                        "by_median": by_median})
            if mode != "first":
                continue
            # Memory is held only between the same forms of output.
            same = rows.get(key, {}).get(tool, {})
            used, other = _peaks(tools[reference]), _peaks(same)
            if all(u is not None for u in used) and any(o is not None for o in other):
                out.append({"circuit": circuit, "step": step, "batch": batch, "output": output,
                            "mode": "memory", "threads": threads, "tool": tool, "verdict": verdict(used, other),
                            "ours": used, "theirs": other, "reason": "",
                            "ours_added": _added(tools[reference]), "theirs_added": _added(same)})
    return out


def scaling(data) -> list[tuple]:
    """(circuit, step, batch, output, mode, tool, threads, how many times faster than on one thread)."""
    out = []
    for key, tools in sorted(_by_row(data).items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        circuit, step, batch, output, mode, threads = key
        if threads == 1:
            continue
        one = _by_row(data).get((circuit, step, batch, output, mode, 1), {})
        for tool, orders in sorted(tools.items()):
            many = [t for t in _medians(orders) if t is not None]
            single = [t for t in _medians(one.get(tool, {})) if t is not None]
            if many and single:
                out.append((circuit, step, batch, output, mode, tool, threads,
                            statistics.mean(single) / statistics.mean(many)))
    return out


def not_compared(data, reference: str = REFERENCE) -> list[tuple]:
    """sdim's cells that have no time and that no other tool has either: (row key, status, reason)."""
    compared = {(r["circuit"], r["step"], r["batch"], r["output"], r["mode"], r["threads"]) for r in table(data, reference)}
    out = []
    for key, tools in _by_row(data).items():
        for cell in tools.get(reference, {}).values():
            if key not in compared and cell.get("status") != "ok":
                out.append((key, cell["status"], cell.get("reason", "")))
                break
    return sorted(out, key=str)


def _memory(peak, added) -> str:
    if peak is None:
        return "-"
    return f"{peak:,.0f} MiB" + ("" if added is None else f" (+{added:,.0f})")


def int64_memory(data) -> list[str]:
    """
    Peak memory of sdim in its default output, int64, next to its smallest form and every other
    tool's unpacked form. These are not rows of the win table: the types differ.
    """
    rows = _by_row(data)
    lines = []
    for key, tools in sorted(rows.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        circuit, step, batch, output, mode, threads = key
        if output != "int64" or mode != "first" or REFERENCE not in tools:
            continue
        small = rows.get((circuit, step, batch, "default", mode, threads), {})
        shown = [("sdim int64", tools[REFERENCE]), ("sdim auto", small.get(REFERENCE, {}))]
        shown += [(tool, orders) for tool, orders in sorted(small.items()) if tool != REFERENCE]
        for name, orders in shown:
            peak, added = _peaks(orders), _added(orders)
            if any(p is not None for p in peak):
                lines.append(f"| {circuit} | {step} | {batch} | {threads} | {name} | "
                             + " / ".join(_memory(p, a) for p, a in zip(peak, added)) + " |")
    if not lines:
        return []
    return ["", "## int64 by default (sdim's own default output, not counted)", "",
            "Peak of the process, and in brackets what the step added, both orders.", "",
            "| circuit | step | batch | threads | tool and form | peak (added) |", "|---|---|---:|---:|---|---:|"] + lines


def _time(seconds, shot: bool) -> str:
    if seconds is None:
        return "-"
    if shot:
        return f"{seconds * 1e9:,.1f} ns"
    return f"{seconds * 1e3:,.3g} ms" if seconds < 1 else f"{seconds:,.3g} s"


def _line(row) -> str:
    memory = row["mode"] == "memory"
    shot = row["batch"] is not None
    ratios = [a / b for a, b in zip(row["ours"], row["theirs"]) if a is not None and b is not None]
    if memory:
        ours, theirs = ([_memory(v, a) for v, a in zip(row[side], row[side + "_added"])]
                        for side in ("ours", "theirs"))
    else:
        ours, theirs = ([_time(v, shot) + (f" (median {_time(m, shot)})" if m is not None else "")
                         for v, m in zip(row[side], row.get(side + "_median", [None] * len(row[side])))]
                        for side in ("ours", "theirs"))
    cells = [row["circuit"], row["step"], str(row["batch"] or ""), row["output"] or "", row["mode"],
             str(row["threads"]), row["tool"], " / ".join(ours), " / ".join(theirs),
             " / ".join(f"{r:.2f}" for r in ratios),
             row["verdict"] + (f" ({row['reason'][:80]})" if row["reason"] else "")
             + (f", median says {row['by_median']}" if row.get("by_median") not in (None, row["verdict"]) else "")]
    return "| " + " | ".join(cells) + " |"


HEADER = ("| circuit | step | batch | output | mode | threads | against | sdim, both orders | other, both orders "
          "| sdim / other | verdict |\n|---|---|---:|---|---|---:|---|---:|---:|---:|---|")


# The steps whose output sdim writes wider than the other tools do.
RESET_STEPS = ("measure_first", "measure_sample", "one_shot", "one_shot_again")
RESET_NOTE = ("In the measurement and one-shot rows the output widths can differ. sdim returns a column for every "
              "RESET as well as for every M, where Stim returns one for every M only (rot-d21: 19,362 columns "
              "against 9,681 measurements). QuickQudits also returns one per M, on the circuit checked "
              "(fresh-rot-d5). xtim has no rows for these steps. Time and memory of these rows compare unequal "
              "outputs. `wins.py --reference sdim_measured` compares equal columns.")


def _comparison_groups(rows):
    """Keep warm calls, existing samplers and peak memory out of the first-call score."""
    for mode, title in (("warm", "Warm calls"), ("first", "First calls"), ("memory", "Peak memory")):
        selected = [row for row in rows if row["mode"] == mode]
        if mode == "warm":
            if selected:
                yield title, selected
            continue
        existing = ("frame_sample", "measure_sample")
        fresh = [row for row in selected if row["step"] not in existing]
        prepared = [row for row in selected if row["step"] in existing]
        if fresh:
            yield title, fresh
        if prepared:
            yield ("First call of an existing sampler" if mode == "first" else "Peak memory of existing samplers"), prepared


def _comparison_table(rows, reference, every_row):
    lines = ["| against | step | mode | " + " | ".join(VERDICTS) + " |",
             "|---|---|---|" + "---:|" * len(VERDICTS)]
    counts: dict = {}
    for r in rows:
        counts.setdefault((r["tool"], r["step"], r["mode"]), Counter())[r["verdict"]] += 1
    total = Counter()
    for key in sorted(counts):
        total += counts[key]
        lines.append(f"| {' | '.join(key)} | " + " | ".join(str(counts[key][v]) for v in VERDICTS) + " |")
    lines.append("| all | | | " + " | ".join(str(total[v]) for v in VERDICTS) + " |")
    lost = [r for r in rows if r["verdict"] != "win"]
    lines += ["", f"### Rows that are not won ({len(lost)} of {len(rows)})", ""]
    if lost:
        lines += [HEADER.replace("sdim", reference)] + [_line(r) for r in lost]
    else:
        lines.append("None.")
    if every_row:
        lines += ["", "### Every row", "", HEADER.replace("sdim", reference)] + [_line(r) for r in rows]
    return lines


def report(data, *, every_row: bool = False, reference: str = REFERENCE) -> str:
    rows = table(data, reference)
    lines = ["# Win table" + ("" if reference == REFERENCE else f" of {reference}"), ""]
    for tool, version in sorted(data["versions"].items()):
        lines.append(f"- {tool}: " + ", ".join(f"{k} {v}" for k, v in version.items() if k != "file"))
    for header in data["header"]:
        m = header["machine"]
        lines.append(f"- run of {header['time']} on {m['cpu']}, {m['cores']} cores"
                     + (f", with {m['simd']}" if m.get("simd") else ""))
    if reference == REFERENCE and any(r["step"] in RESET_STEPS for r in rows):
        lines += ["", RESET_NOTE]
    if any(r["step"] in ("frame_sample", "measure_sample") and r["mode"] == "first" for r in rows):
        lines += ["", "Stim and xtim can prepare their samplers before timing. An SDIM Program can still "
                  "build a plan on its first draw. The existing-sampler results are listed separately."]
    for title, group in _comparison_groups(rows):
        lines += ["", "## " + title, ""] + _comparison_table(group, reference, every_row)
    missing = not_compared(data, reference)
    if missing:
        lines += ["", f"## sdim cells without a time and without a competitor ({len(missing)})", ""]
        lines += [f"- {' '.join(str(x) for x in key if x is not None)}: {status} {reason}"
                  for key, status, reason in missing]
    if not any(r["mode"] == "memory" for r in rows):
        lines += ["", "Peak memory: not measured. It needs a run of mode first on Linux."]
    lines += int64_memory(data) if reference == REFERENCE else []
    faster = scaling(data)
    if faster:
        lines += ["", "## Thread scaling", "", "| circuit | step | batch | output | mode | tool | threads "
                  "| times faster than one thread |", "|---|---|---:|---|---|---|---:|---:|"]
        lines += [f"| {c} | {s} | {b or ''} | {o or ''} | {m} | {t} | {n} | {x:.2f} |"
                  for c, s, b, o, m, t, n, x in faster]
    else:
        lines += ["", "Thread scaling: not measured. It needs a run with --threads 1,N."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The win table of a results file.")
    ap.add_argument("results", nargs="+")
    ap.add_argument("--every-row", action="store_true", help="also list the rows that are won")
    ap.add_argument("--reference", default=REFERENCE, help="the tool whose rows these are, such as sdim_method_phase")
    args = ap.parse_args(argv)
    sys.stdout.write(report(load(args.results), every_row=args.every_row, reference=args.reference))
    return 0


if __name__ == "__main__":
    sys.exit(main())
