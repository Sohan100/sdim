"""
Circuits where the order of the T gates and measurements sets the active width, as Stim text.

All of them are built here from published descriptions, no file is copied:

* `cultivation(distance)`: magic state cultivation on the triangular 6.6.6 colour code, after the protocol of
  Gidney, Shutty and Jones, arXiv 2409.17595: one T state, then for d = 3, 5, ... the code grows by Bell pairs,
  its faces are measured, and a cat state checks the logical (X + Y) / sqrt(2) between a layer of T_DAG and one
  of T.  It has 1 + 2 (7 + 19 + 37) = 127 T gates at d = 7.  The syndrome circuit and the cat state are plain
  ones, so its failure rate says nothing about the protocol.
* `distillation(num_out)`: 15 to 1 for one output, and the triorthogonal codes with 3k + 8 inputs of Bravyi and
  Haah, arXiv 1209.2426, for k = 2 and 4.
* `random_circuit`: random Clifford gates, T gates and measurements.
"""

from __future__ import annotations

import itertools

import numpy as np


class _ColourCode:
    """The triangular 6.6.6 colour code. Site (r, c) is a face when r + c = 1 mod 3 and a qubit otherwise."""

    def __init__(self, distance: int):
        rows = 3 * (distance - 1) // 2
        sites = [(r, c) for r in range(rows + 1) for c in range(r + 1)]
        self.data = [s for s in sites if sum(s) % 3 != 1]
        self.faces = [s for s in sites if sum(s) % 3 == 1]
        self.around = {f: [(f[0] + a, f[1] + b) for a, b in _STEPS] for f in self.faces}
        held = set(self.data)
        self.support = {f: [s for s in self.around[f] if s in held] for f in self.faces}


_STEPS = ((0, 1), (1, 1), (1, 0), (0, -1), (-1, -1), (-1, 0))


def _solve(rows, target):
    """A set of row indices whose sum over F_2 is `target`, or None. Rows and target are ints of bits."""
    basis: dict = {}
    for i, row in enumerate(rows):
        mask = 1 << i
        while row:
            top = row.bit_length()
            if top not in basis:
                basis[top] = row, mask
                break
            row ^= basis[top][0]
            mask ^= basis[top][1]
    used = 0
    while target:
        top = target.bit_length()
        if top not in basis:
            return None
        target ^= basis[top][0]
        used ^= basis[top][1]
    return [i for i in range(len(rows)) if used >> i & 1]


def _relations(rows) -> list:
    """A basis of the sets of rows that sum to zero over F_2, as ints of bits."""
    basis: dict = {}
    out = []
    for i, row in enumerate(rows):
        mask = 1 << i
        while row:
            top = row.bit_length()
            if top not in basis:
                basis[top] = row, mask
                break
            row ^= basis[top][0]
            mask ^= basis[top][1]
        else:
            out.append(mask)
    return out


def _pairs(sites) -> list:
    """A perfect matching of the new qubits by neighbours."""
    match: dict = {}
    held = set(sites)

    def place(s, seen) -> bool:
        for a, b in _STEPS:
            t = s[0] + a, s[1] + b
            if t in held and sum(t) % 3 == 2 and t not in seen:
                seen.add(t)
                if t not in match or place(match[t], seen):
                    match[t] = s
                    return True
        return False

    for s in sites:
        if sum(s) % 3 == 0 and not place(s, set()):
            raise ValueError("the new qubits have no perfect matching")
    return [(s, t) for t, s in match.items()]


class _Writer:
    def __init__(self, p: float):
        self.p = p
        self.lines: list = []
        self.records = 0

    def gate(self, name: str, *qubits) -> None:
        if qubits:
            self.lines.append(f"{name} {' '.join(map(str, qubits))}")
            if self.p:
                self.lines.append(f"DEPOLARIZE{2 if name[0] == 'C' else 1}({self.p}) {' '.join(map(str, qubits))}")

    def reset(self, *qubits) -> None:
        self.lines.append(f"R {' '.join(map(str, qubits))}")
        if self.p:
            self.lines.append(f"X_ERROR({self.p}) {' '.join(map(str, qubits))}")

    def measure(self, *qubits) -> list:
        if self.p:
            self.lines.append(f"X_ERROR({self.p}) {' '.join(map(str, qubits))}")
        self.lines.append(f"M {' '.join(map(str, qubits))}")
        self.records += len(qubits)
        return list(range(self.records - len(qubits), self.records))

    def back(self, records) -> str:
        return " ".join(f"rec[{r - self.records}]" for r in records)

    def detector(self, records) -> None:
        self.lines.append(f"DETECTOR {self.back(records)}")

    def feedback(self, name: str, record: int, qubits) -> None:
        self.lines += [f"{name} {self.back([record])} {q}" for q in qubits]


def cultivation(distance: int, p: float = 0.001, end: str = "fixed") -> str:
    """
    Cultivation up to `distance` (3, 5, 7, ...).

    With `end="fixed"` the logical qubit moves to a fresh qubit without noise and is read after a T_DAG, so
    the observable is deterministic (one more T gate). With `end="random"` every data qubit is read in the X
    basis instead, and the observable is random without noise.
    """
    code = _ColourCode(distance)
    index = {s: i for i, s in enumerate(code.data)}
    face = {f: len(index) + i for i, f in enumerate(code.faces)}
    first_cat = len(index) + len(face)
    w = _Writer(p)
    corner = (0, 0)
    w.reset(index[corner])
    w.gate("H", index[corner])
    w.gate("T", index[corner])
    old, old_faces = [corner], []

    def round_of(now) -> dict:
        found = {}
        ancillas = [face[f] for f in now.faces]
        for basis in "XZ":
            w.reset(*ancillas)
            if basis == "X":
                w.gate("H", *ancillas)
            for k in range(6):
                gates = []
                for f in now.faces:
                    s = now.around[f][k]
                    if s in index and s in now.support[f]:
                        gates += (face[f], index[s]) if basis == "X" else (index[s], face[f])
                w.gate("CX", *gates)
            if basis == "X":
                w.gate("H", *ancillas)
            found.update({(basis, f): r for f, r in zip(now.faces, w.measure(*ancillas))})
        return found

    for d in range(3, distance + 1, 2):
        now = _ColourCode(d)
        bits = {s: 1 << i for i, s in enumerate(now.data)}
        new = [s for s in now.data if s not in set(old)]
        pairs = _pairs(new)
        w.reset(*(index[s] for s in new))
        w.gate("H", *(index[a] for a, _ in pairs))
        w.gate("CX", *(index[s] for pair in pairs for s in pair))
        found = round_of(now)
        # Products of the new faces that the old faces and the Bell pairs fix. The old faces are +1.
        known = [sum(bits[s] for s in sup) for sup in old_faces] + [bits[a] | bits[b] for a, b in pairs]
        faces = [sum(bits[s] for s in now.support[f]) for f in now.faces]
        for mask in _relations(known + faces):
            chosen = [f for i, f in enumerate(now.faces) if mask >> (len(known) + i) & 1]
            for basis in "XZ":
                w.detector([found[basis, f] for f in chosen])
        # Pauli feedback makes every face +1. A correction has even weight, so it keeps the logical qubit.
        columns = [sum(1 << i for i, f in enumerate(now.faces) if s in now.support[f]) | 1 << len(now.faces)
                   for s in now.data]
        for i, f in enumerate(now.faces):
            fix = [index[now.data[k]] for k in _solve(columns, 1 << i)]
            w.feedback("CX", found["Z", f], fix)
            w.feedback("CZ", found["X", f], fix)
        for record in round_of(now).values():
            w.detector([record])
        # The check: T_DAG, the parity of X by a cat state with two qubits of data each, T.
        up = [index[s] for s in now.data if sum(s) % 3 == 0]
        down = [index[s] for s in now.data if sum(s) % 3 == 2]
        w.gate("T_DAG", *up)
        w.gate("T", *down)
        everyone = [index[s] for s in now.data]
        cat = list(range(first_cat, first_cat + (len(everyone) + 1) // 2))
        w.reset(*cat)
        w.gate("H", cat[0])
        for a, b in itertools.pairwise(cat):
            w.gate("CX", a, b)
        for k in (0, 1):
            w.gate("CX", *(x for a, q in zip(cat, everyone[k::2]) for x in (a, q)))
        for a, b in reversed(list(itertools.pairwise(cat))):
            w.gate("CX", a, b)
        w.gate("H", cat[0])
        for record in w.measure(*cat):
            w.detector([record])
        w.gate("T", *up)
        w.gate("T_DAG", *down)
        for record in round_of(now).values():
            w.detector([record])
        old, old_faces = now.data, [now.support[f] for f in now.faces]

    # A round without noise, so that a fault of the last noisy round is seen too.
    w.p = 0
    for record in round_of(code).values():
        w.detector([record])
    everyone = [index[s] for s in code.data]
    if end == "fixed":
        out = first_cat + (len(everyone) + 1) // 2
        w.reset(out)
        w.gate("CX", *(x for q in everyone for x in (q, out)))
    w.gate("H", *everyone)
    records = w.measure(*everyone)
    if end == "fixed":
        for r in records:
            w.feedback("CZ", r, [out])
        w.gate("T_DAG", out)
        w.gate("H", out)
        records = w.measure(out)
    w.lines.append(f"OBSERVABLE_INCLUDE(0) {w.back(records)}")
    return "\n".join(w.lines) + "\n"


def _triorthogonal(num_out: int) -> list:
    """
    The columns of a matrix whose rows are the logical qubits (the outputs first, then the checks).

    Each output row has odd weight, each check row even weight, and all products of two and of three rows
    have even weight. Every column has a non-zero check part, so one bad T gate is always seen.
    """
    if num_out == 1:
        # The 15 to 1 code: the points of F_2^4, with every column in the output row.
        return [1 | v << 1 for v in range(1, 16)]
    k = 2
    n = k + 3
    points = [v for v in range(1, 1 << n) if v >> k]
    terms = [t for size in (1, 2, 3) for t in itertools.combinations(range(n), size)]
    rows = [sum(1 << j for j, t in enumerate(terms) if all(v >> i & 1 for i in t)) for v in points]
    target = sum(1 << j for j, t in enumerate(terms) if len(t) == 1 and t[0] < k)
    first = _solve(rows, target)
    kernel = _relations(rows)
    base = sum(1 << i for i in first)
    words = [base]
    for word in kernel:
        words += [x ^ word for x in words]
    blocks = [frozenset(points[i] for i in range(len(points)) if x >> i & 1) for x in words if x.bit_count() == 14]
    if num_out == 2:
        return sorted(blocks[0])
    if num_out != 4:
        raise ValueError("num_out is 1, 2 or 4")
    # Two blocks on the same checks. Points outside every output row cancel when both have them.
    for a, b in itertools.product(blocks, repeat=2):
        left = {(v & 3) | v >> 2 << 4 for v in a}
        right = {(v & 3) << 2 | v >> 2 << 4 for v in b}
        if len(left ^ right) == 20:
            return sorted(left ^ right)
    raise RuntimeError("no code with 20 columns was found")


def distillation(num_out: int, p: float = 0.001, end: str = "fixed") -> str:
    """
    Distillation of `num_out` T states (1, 2 or 4) from 15, 14 or 20 noisy T gates.

    Every T gate acts on the parity of the logical qubits in its column. With `end="fixed"` each output is read
    after a noiseless inverse, which needs T_DAG and Clifford gates between the outputs. With `end="random"` the
    outputs are read in the X basis.
    """
    columns = _triorthogonal(num_out)
    n = max(columns).bit_length()
    lines = [f"R {' '.join(map(str, range(n + 1)))}", f"H {' '.join(map(str, range(n)))}"]
    for v in columns:
        on = [i for i in range(n) if v >> i & 1]
        gates = [f"CX {i} {on[0]}" for i in on[1:]]
        lines += [*gates, f"T {on[0]}"]
        lines += [f"Z_ERROR({p}) {on[0]}"] if p else []
        lines += reversed(gates)
    # The phase is sum over columns of |x.v| = sum_i w_i x_i - 2 sum_ij w_ij x_i x_j + 4 sum_ijk w_ijk x_i x_j x_k.
    for i in range(n):
        weight = sum(v >> i & 1 for v in columns)
        lines += [f"S_DAG {i}"] * ((weight - (i < num_out)) // 2 % 4)
    for i, j in itertools.combinations(range(n), 2):
        weight = sum(v >> i & v >> j & 1 for v in columns)
        lines += [f"CZ {i} {j}"] * (weight // 2 % 2)
        if weight % 2:
            raise RuntimeError("two rows overlap in an odd number of columns")
    if end == "fixed":
        lines += [f"T_DAG {i}" for i in range(num_out)]
    lines += [f"H {' '.join(map(str, range(n)))}", f"M {' '.join(map(str, range(n)))}"]
    lines += [f"DETECTOR rec[{i - n}]" for i in range(num_out, n)]
    lines += [f"OBSERVABLE_INCLUDE({i}) rec[{i - n}]" for i in range(num_out)]
    return "\n".join(lines) + "\n"


def random_circuit(num_qubits: int, num_t: int, num_measured: int, seed: int, spread: int = 3) -> str:
    """Random two-qubit gates with `num_t` T gates and `num_measured` measurements with reset mixed in."""
    rng = np.random.default_rng(seed)
    kinds = rng.permutation(["T"] * num_t + ["M"] * num_measured)
    lines = [f"H {' '.join(map(str, range(num_qubits)))}"]
    for kind in kinds:
        for _ in range(spread):
            a, b = rng.choice(num_qubits, 2, replace=False)
            lines += [f"{rng.choice(['H', 'S'])} {a}", f"{rng.choice(['CX', 'CZ'])} {a} {b}"]
        q = rng.integers(num_qubits)
        lines += [f"T {q}"] if kind == "T" else [f"MR {q}", "DETECTOR rec[-1]"]
    lines += [f"M {' '.join(map(str, range(num_qubits)))}"]
    lines += [f"OBSERVABLE_INCLUDE({i}) rec[{i - num_qubits}]" for i in range(num_qubits)]
    return "\n".join(lines) + "\n"
