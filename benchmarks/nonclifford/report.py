"""
Tables and the list of losses from the results of `run.py`.

    python report.py results.jsonl [more.jsonl ...] > report.md

A cell is (circuit, step, batch, threads). Its value is the median of all samples of both orders,
and its spread is (largest - smallest) / median. sdim wins against a tool when the ratio of the
medians is under 0.97 in both orders, and loses when it is over 1.03 in both. The rest are ties.
Memory is the peak resident size of the "first" process. "clifft_best" is, for each cell, the
fastest of Clifft's settings that were run.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

SDIM = ("sdim_int", "sdim_tg")
# Which tools each sdim variant is held against. The AVX2 variants face AVX2 tools only.
AGAINST = {
    "sdim_int": ("clifft", "clifft_share", "clifft_recon", "tsim", "xtim", "lagsim"),
    "sdim_tg": ("clifft", "clifft_share", "clifft_recon", "tsim", "xtim", "lagsim"),
    "sdim_2c": ("clifft", "clifft_share", "clifft_recon", "tsim", "xtim"),
    "sdim_int_avx2": ("clifft_avx2", "clifft_share_avx2", "clifft_recon_avx2", "xtim"),
    "sdim_tg_avx2": ("clifft_avx2", "clifft_share_avx2", "clifft_recon_avx2", "xtim"),
    "sdim_2c_avx2": ("clifft_avx2", "clifft_share_avx2", "clifft_recon_avx2", "xtim"),
    "sdim_r2": ("clifft_best", "tsim", "xtim", "lagsim"),
    "sdim_r2_avx2": ("clifft_best_avx2", "xtim"),
    "sdim_r2_phase": ("lagsim",),
    "sdim_int_phase": ("lagsim",),
    "sdim_tg_phase": ("lagsim",),
}
STEPS = [("parse", None), ("compile", None), ("first_shot", None), ("sample", 1), ("sample", 1000),
         ("sample", "large"), ("postselect", "large"), ("memory", "large")]


def load(paths):
    cells = defaultdict(lambda: defaultdict(list))   # key -> order -> samples
    failed, versions, headers = {}, {}, []
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["event"] == "header":
                    headers.append(r)
                elif r["event"] == "versions":
                    versions[r["tool"]] = r["versions"]
                else:
                    batch = r.get("batch")
                    if batch is not None and batch >= 100_000:
                        batch = "large"
                    key = (r["circuit"], r["step"], batch, r["threads"], r["tool"])
                    if r["status"] == "ok":
                        samples = r.get("peaks") if r["step"] == "memory" else r["values"]
                        cells[key][r["order"]] += samples
                    else:
                        failed[key] = (r["status"], r.get("reason", ""))
    return cells, failed, versions, headers


def pooled(orders):
    return [v for samples in orders.values() for v in samples]


def add_clifft_best(cells):
    """Adds "clifft_best": per cell, the Clifft setting (default, shared states, reconstruction) with the
    smallest median."""
    for suffix in ("", "_avx2"):
        found = defaultdict(list)
        for key in list(cells):
            if key[4] in (f"clifft{suffix}", f"clifft_share{suffix}", f"clifft_recon{suffix}"):
                found[key[:4]].append(cells[key])
        for key, variants in found.items():
            cells[key + (f"clifft_best{suffix}",)] = min(variants, key=lambda c: statistics.median(pooled(c)))


def verdict(ours, theirs):
    pairs = [(statistics.median(ours[o]), statistics.median(theirs[o])) for o in ours if o in theirs]
    if len(pairs) < 2:
        return "one order"
    if all(a < b * 0.97 for a, b in pairs):
        return "win"
    if all(a > b * 1.03 for a, b in pairs):
        return "loss"
    return "tie"


def show(step, value):
    if step == "memory":
        return f"{value:.0f} MiB"
    for scale, unit in ((1, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns")):
        if value >= scale:
            return f"{value / scale:.3g} {unit}"
    return f"{value / 1e-9:.3g} ns"


def name(step, batch):
    if step == "sample":
        return f"per shot, {'large batch' if batch == 'large' else batch}"
    if step == "postselect":
        return "per shot, post-selected"
    return step.replace("_", " ")


def main(paths):
    cells, failed, versions, headers = load(paths)
    add_clifft_best(cells)
    tools = [t for t in versions]
    circuits = list(dict.fromkeys(k[0] for k in cells))
    threads = sorted({k[3] for k in cells})
    print("# Non-Clifford comparison\n")
    for h in headers[:1]:
        print(f"Machine: {h['cpu']}, {h['cores']} cores, {h['platform']}.\n")
    print("| Tool | Versions and instruction set |\n|---|---|")
    for tool in tools:
        print(f"| {tool} | {', '.join(f'{k} {v}' for k, v in versions[tool].items())} |")

    tally = defaultdict(lambda: defaultdict(int))
    losses = []
    for ours, others in AGAINST.items():
        for key in list(cells):
            circuit, step, batch, t, tool = key
            if tool != ours:
                continue
            for other in others:
                theirs = cells.get((circuit, step, batch, t, other))
                # lagsim has no compile step: it runs the list of gates as it is.
                if theirs is None or (other == "lagsim" and step == "compile"):
                    continue
                v = verdict(cells[key], theirs)
                tally[ours, other, t][v] += 1
                if v == "loss":
                    ratio = statistics.median(pooled(cells[key])) / statistics.median(pooled(theirs))
                    losses.append((ratio, ours, other, circuit, step, batch, t,
                                   statistics.median(pooled(cells[key])), statistics.median(pooled(theirs))))

    print("\n## Wins, ties and losses\n")
    print("| sdim | against | threads | wins | ties | losses |\n|---|---|---:|---:|---:|---:|")
    for (ours, other, t), count in sorted(tally.items()):
        print(f"| {ours} | {other} | {t} | {count['win']} | {count['tie']} | {count['loss']} |")

    print("\n## Losses, largest first\n")
    print("Each line is one cell and the tool with the largest gap to that sdim variant.\n")
    print("| times | sdim | against | circuit | step | threads | sdim | other |\n|---:|---|---|---|---|---:|---:|---:|")
    worst = {}
    for row in sorted(losses, reverse=True):
        worst.setdefault((row[1], row[3], row[4], row[5], row[6]), row)
    for ratio, ours, other, circuit, step, batch, t, a, b in sorted(worst.values(), reverse=True):
        print(f"| {ratio:.2f} | {ours} | {other} | {circuit} | {name(step, batch)} | {t} |"
              f" {show(step, a)} | {show(step, b)} |")

    print("\n## What a tool does not take\n")
    print("| circuit | tool | reason |\n|---|---|---|")
    seen = set()
    for (circuit, step, batch, t, tool), (status, reason) in failed.items():
        if (circuit, tool) in seen or tool.endswith("avx2"):
            continue
        seen.add((circuit, tool))
        print(f"| {circuit} | {tool} | {status}: {reason[:110].replace('|', '/')} |")

    print("\n## Every cell\n")
    print("Median of all samples, with the spread as a percentage in brackets.\n")
    for t in threads:
        for circuit in circuits:
            present = [tool for tool in tools if any(k[0] == circuit and k[3] == t and k[4] == tool for k in cells)]
            if not present:
                continue
            print(f"### {circuit}, {t} thread{'s' if t > 1 else ''}\n")
            print("| step | " + " | ".join(present) + " |\n|---|" + "---:|" * len(present))
            for step, batch in STEPS:
                row = []
                for tool in present:
                    samples = pooled(cells.get((circuit, step, batch, t, tool), {}))
                    if samples:
                        m = statistics.median(samples)
                        row.append(f"{show(step, m)} ({100 * (max(samples) - min(samples)) / m:.0f})")
                    else:
                        row.append("")
                if any(row):
                    print(f"| {name(step, batch)} | " + " | ".join(row) + " |")
            print()


if __name__ == "__main__":
    main(sys.argv[1:])
