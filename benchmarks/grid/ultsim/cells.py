"""
The circuits of the benchmark tables of arXiv 2612.28715 (the ultsim paper), as data.

One circuit is one Stim text, which every tool reads, so all of them run the same gates in the same
order. The paper's sizes go beyond this machine (4 cores, 15 GiB), so each table stops at the
size in LIMITS. Table 8 (thread scaling) is Table 4's circuits run with more threads, and Table 13
(the largest runs) is the longest Pauli string that fits here.
"""

from __future__ import annotations

import numpy as np

GATES = ("H", "S", "S_DAG", "X", "Y", "Z", "CX")

# Table, the paper's largest laptop or cluster size, ours, and what stops us.
LIMITS = {
    "pauli": ("T2 one Pauli string", "1e8 qubits", "3e5 qubits", "Python-side circuit objects of 2e8 gates"),
    "gates": ("T3 gates alone", "1.2e6 qubits", "20,000 qubits", "time of five runs of four tools"),
    "measure": ("T4 every qubit measured", "5e5 qubits", "10,000 qubits", "time of five runs of four tools"),
    "measure_k": ("T5 1000 qubits measured", "1.2e6 qubits", "20,000 qubits", "time of five runs of four tools"),
    "scrambled": ("T6 scrambled state", "5e5 qubits", "6,000 qubits", "time of five runs of four tools"),
    "generators": ("T7 all generators", "1.5e6 qubits", "10,000 qubits", "time of five runs of four tools"),
    "rep": ("T9 repetition code", "1e6 qubits", "5,999 qubits", "time of five runs of four tools"),
    "surface": ("T10 surface code", "d = 301", "d = 41", "time of five runs of four tools"),
    "stimrandom": ("T11 Stim paper random circuits", "n = 30,000", "n = 1,000", "circuit text of 3e7 gates"),
    "largest": ("T13 largest runs", "1e11 qubits, 1e6-qubit states", "1e6-qubit string, 4e6 gates",
                "a 1e6-qubit state needs 500 GB"),
}

# name -> (family, size). The size is qubits, or the distance for rep and surface.
SIZES = {
    "pauli": (100, 300, 1000, 3000, 10000, 30000, 100000, 300000),
    "gates": (100, 300, 1000, 3000, 10000, 20000),
    "measure": (100, 300, 1000, 3000, 6000, 10000),
    "measure_k": (3000, 10000, 20000),
    "scrambled": (300, 1000, 3000, 6000),
    "generators": (100, 300, 1000, 3000, 10000),
    "rep": (100, 1000, 3000),
    "surface": (5, 9, 15, 25, 41),
    "stimrandom": (300, 1000),
    "largest": (1000000,),
}

# Which calls each family times.
OPS = {
    "pauli": ("pauli",),
    "gates": ("gates",),
    "measure": ("oneshot", "shots1k"),
    "measure_k": ("oneshot",),
    "scrambled": ("oneshot", "shots1k"),
    "generators": ("generators",),
    "rep": ("oneshot", "shots1k"),
    "surface": ("oneshot", "shots1k", "shots100k"),
    "stimrandom": ("oneshot",),
    "largest": ("pauli",),
}


def cells():
    """Every (name, family, size, op) in table order. shots1k stops at 3000 qubits or records."""
    for family, sizes in SIZES.items():
        for size in sizes:
            for op in OPS[family]:
                if op == "shots1k" and family in ("measure", "scrambled") and size > 3000:
                    continue
                yield f"{family}-{size}", family, size, op


def _gate_lines(n: int, count: int, rng) -> list[str]:
    kinds = rng.integers(len(GATES), size=count)
    a = rng.integers(n, size=count)
    b = rng.integers(n - 1, size=count)
    b += b >= a
    return [f"CX {x} {y}" if GATES[k] == "CX" else f"{GATES[k]} {x}" for k, x, y in zip(kinds, a, b)]


def _join(name: str, targets) -> str:
    return name + " " + " ".join(map(str, targets))


def _repetition(d: int, rounds: int = 10) -> str:
    """d data qubits in |+>, d - 1 ancillas, rounds of Z Z checks with reset, then the data measured."""
    anc = range(d, 2 * d - 1)
    lines = [_join("H", range(d))]
    for _ in range(rounds):
        lines.append(_join("CX", (q for i, a in enumerate(anc) for q in (i, a))))
        lines.append(_join("CX", (q for i, a in enumerate(anc) for q in (i + 1, a))))
        lines.append(_join("MR", anc))
    lines.append(_join("M", range(d)))
    return "\n".join(lines)


def _stim_paper_random(n: int, rng) -> str:
    """n layers: H, S or nothing on each qubit, CX on a random pairing, 5% measured in a random basis."""
    lines = []

    def measure(qubits):
        basis = rng.integers(3, size=len(qubits))
        for b, before, after in ((0, (), ()), (1, ("H",), ("H",)), (2, ("S_DAG", "H"), ("H", "S"))):
            chosen = [int(q) for q, c in zip(qubits, basis) if c == b]
            if not chosen:
                continue
            lines.extend(_join(g, chosen) for g in before)
            lines.append(_join("M", chosen))
            lines.extend(_join(g, chosen) for g in after)

    for _ in range(n):
        choice = rng.integers(3, size=n)
        for code, name in ((0, "H"), (1, "S")):
            qs = np.flatnonzero(choice == code)
            if len(qs):
                lines.append(_join(name, qs))
        perm = rng.permutation(n)
        lines.append(_join("CX", perm[: n // 2 * 2]))
        measure(rng.choice(n, size=max(1, round(0.05 * n)), replace=False))
    measure(np.arange(n))
    return "\n".join(lines)


def circuit_text(family: str, size: int) -> tuple[str, int]:
    """(Stim text, number of qubits)."""
    rng = np.random.default_rng([size, len(family)])
    if family == "rep":
        return _repetition(size), 2 * size - 1
    if family == "stimrandom":
        return _stim_paper_random(size, rng), size
    if family == "surface":
        import stim
        c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=size, rounds=size).flattened()
        keep = ("R", "H", "CX", "M", "MR")
        text = "\n".join(str(i) for i in c if i.name in keep)
        return text, c.num_qubits
    if family == "largest":
        return "\n".join(_gate_lines(size, 4 * size, rng)), size
    per = 200 if family == "scrambled" else 20
    lines = _gate_lines(size, per * size, rng)
    if family in ("measure", "scrambled"):
        lines.append(_join("M", range(size)))
    elif family == "measure_k":
        lines.append(_join("M", rng.choice(size, size=1000, replace=False)))
    return "\n".join(lines), size


def pauli_string(n: int) -> str:
    """A uniform Pauli string over I, X, Y, Z, the same for every tool."""
    codes = np.random.default_rng([n, 7]).integers(4, size=n)
    return "+" + "".join("IXYZ"[c] for c in codes)
