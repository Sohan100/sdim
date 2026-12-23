"""
Circuits that Clifft or Tsim sample and `sdim.magic` refuses, one for each reason, with their times.

    python refusals.py TOOL [DIR]    (in the tool's Python; prints one JSON line per circuit)
    python refusals.py table sdim.jsonl clifft.jsonl clifft_share.jsonl tsim.jsonl

A tool "takes" a circuit when it compiles it and samples it. The time is the median of five calls of
100,000 shots on one thread, so it holds no set-up. With DIR, the Stim files in it are run instead
of the circuits made here.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from circuits import mirror_cnot_t, random_clifford_t  # noqa: E402

SHOTS = 100_000


def _noisy(n: int) -> str:
    return "DEPOLARIZE1(0.001) " + " ".join(map(str, range(n))) + "\n"


def _ladder(n: int) -> tuple:
    """The two halves of a chain of CX around a gate on every qubit that is undone again."""
    chain = [f"CX {i} {i + 1}" for i in range(n - 1)]
    head = "RX 0\nR " + " ".join(map(str, range(1, n))) + "\n" + "\n".join(chain) + "\n"
    every = " ".join(map(str, range(n)))
    return head, every, "\n".join(chain[::-1]) + "\n"


def _detectors(n: int) -> str:
    return "".join(f"DETECTOR rec[-{n - i}]\n" for i in range(n))


def _rotated(n: int, gate: str, undo: str) -> str:
    head, every, back = _ladder(n)
    return (head + f"{gate} {every}\n" + _noisy(n) + f"{undo} {every}\n" + back
            + f"M {every}\n" + _detectors(n))


def _random_bits(n: int, t: bool) -> str:
    every = " ".join(map(str, range(n)))
    gates = f"T {every}\n" if t else ""
    return f"RX {every}\n{gates}{_noisy(n)}M {every}\n" + _detectors(n)


PROBES = {
    "t_not_commuting_n12_t8": lambda: random_clifford_t(12, 20, 8, seed=1),
    "t_not_commuting_n20_t12": lambda: random_clifford_t(20, 30, 12, seed=2),
    "t_not_commuting_n12_t40": lambda: random_clifford_t(12, 40, 40, seed=5),
    "random_detectors_clifford_n20": lambda: _random_bits(20, False),
    "random_detectors_t_n12": lambda: _random_bits(12, True),
    "random_observable_t": lambda: mirror_cnot_t(12, 10, 8, seed=3)
    + "RX 0\nT 0\nMX 0\nOBSERVABLE_INCLUDE(1) rec[-1]\n",
    "born_feedback_t": lambda: "RX 0 1\nT 0\nH 0\nM 0\nCX rec[-1] 1\nH 1\n" + _noisy(2) + "M 1\nDETECTOR rec[-1]\n",
    "rotation_r_z": lambda: _rotated(12, "R_Z(0.1)", "R_Z(-0.1)"),
    "rotation_r_x": lambda: _rotated(12, "R_X(0.1)", "R_X(-0.1)"),
    "rotation_u3": lambda: _rotated(12, "U3(0.1,0.2,0.3)", "U3(-0.1,-0.3,-0.2)"),
    "heralded_erase": lambda: "R 0 1\nH 0\nCX 0 1\nHERALDED_ERASE(0.01) 0 1\nCX 0 1\nH 0\nM 0 1\n"
    + "DETECTOR rec[-1]\nDETECTOR rec[-2]\n",
    "noise_between_t_and_t": lambda: "RX 0\nT 0\nX_ERROR(0.01) 0\nT 0\nZ_ERROR(0.01) 0\nS_DAG 0\nMX 0\nDETECTOR rec[-1]\n",
}


def run(tool: str, folder: str | None = None) -> None:
    from tools import ADAPTERS
    adapter = ADAPTERS[tool](seed=3)
    if tool.startswith("clifft") or tool == "tsim":
        # Raw parities: a random detector needs no reference shot.
        adapter.raw = True
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-1:])
    probes = PROBES
    if folder:
        probes = {path.stem: path.read_text for path in sorted(Path(folder).glob("*.stim"))}
    for name, make in probes.items():
        record = {"tool": tool, "circuit": name}
        try:
            sampler = adapter.compile(make())
            adapter.sample(sampler, 1000, 1)
            times = []
            for _ in range(5):
                t = time.perf_counter()
                adapter.sample(sampler, SHOTS, 1)
                times.append((time.perf_counter() - t) / SHOTS)
            record["seconds_per_shot"] = statistics.median(times)
        except Exception as e:
            record["refused"] = f"{type(e).__name__}: {e}"[:300]
        print(json.dumps(record), flush=True)


def table(paths) -> None:
    rows: dict = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            rows.setdefault(r["circuit"], {})[r["tool"]] = r
    tools = list(dict.fromkeys(t for r in rows.values() for t in r if t != "sdim"))
    print("| circuit | sdim | " + " | ".join(f"{t}, per shot" for t in tools) + " |")
    print("|---|---|" + "---:|" * len(tools))
    for name, by_tool in rows.items():
        ours = by_tool["sdim"]
        sdim = ours.get("refused") or f"takes it, {1e9 * ours['seconds_per_shot']:.0f} ns"
        cells = []
        for tool in tools:
            r = by_tool[tool]
            cells.append("refused" if "refused" in r else f"{1e9 * r['seconds_per_shot']:.0f} ns")
        print(f"| {name} | {sdim[:90].replace('|', '/')} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2:])
    else:
        run(*sys.argv[1:3])
