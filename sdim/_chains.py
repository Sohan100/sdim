"""
A chain of E and ELSE_CORRELATED_ERROR on more than two qubits, as one N2 between Clifford gates (q = 2).

The Paulis of a chain are disjoint alternatives, which one pauli_probs table holds exactly. A table acts on at
most two qubits. But Clifford gates C can take the Paulis P_k of the chain to Paulis on two qubits, and C, the
channel with C P_k C^-1, and C^-1 is the channel with P_k. That needs a group of the P_k with at most 4
generators, and enough of them that anticommute: m pairs and l others take m + l qubits. An ancilla in |0> that
nothing reads later may get any Pauli along with a P_k, which can make two of them anticommute.
"""
from __future__ import annotations

import itertools

# A Pauli is {qubit: (x, z)} without the identities. Signs don't matter for a channel.
_H, _S, _SX = (lambda p: (p[1], p[0])), (lambda p: (p[0], p[0] ^ p[1])), (lambda p: (p[0] ^ p[1], p[1]))


def _times(a: dict, b: dict) -> dict:
    out = dict(a)
    for q, (x, z) in b.items():
        u, v = out.get(q, (0, 0))
        out[q] = (u ^ x, v ^ z)
    return {q: p for q, p in out.items() if p != (0, 0)}


def _anticommute(a: dict, b: dict) -> int:
    return sum(p[0] * b[q][1] + p[1] * b[q][0] for q, p in a.items() if q in b) % 2


def _generators(paulis: list) -> tuple:
    """(generators, for each Pauli the indices of the generators whose product it is)."""
    generators, reduced, words = [], [], []
    for pauli in paulis:
        rest, word = pauli, set()
        for pivot, letter, row, made in reduced:
            if rest.get(pivot, (0, 0))[letter]:
                rest, word = _times(rest, row), word ^ made
        if rest:
            pivot, p = next(iter(rest.items()))
            letter = 0 if p[0] else 1
            reduced.append((pivot, letter, rest, word ^ {len(generators)}))
            word = {len(generators)}
            generators.append(pauli)
        words.append(word)
    return generators, words


def _qubits_needed(generators: list) -> int:
    """m + l, where 2 m is the rank of the matrix of who anticommutes with whom."""
    rows = [sum(_anticommute(a, b) << i for i, b in enumerate(generators)) for a in generators]
    rank = 0
    while rows:
        row = rows.pop()
        if row:
            rank += 1
            low = row & -row
            rows = [r ^ row if r & low else r for r in rows]
    return len(generators) - rank // 2


def on_two_qubits(paulis: list, ancilla):
    """
    Clifford gates that take the Paulis to two qubits.

    Args:
        paulis (list): Dicts {qubit: (x, z)}.
        ancilla: The name of a qubit in |0> that nothing reads afterwards.

    Returns:
        (gates, targets, images, whether the ancilla is used). gates is a list of ("H", q), ("S", q),
        ("SX", q) and ("CX", control, target), targets one or two qubits, and images the Paulis after the
        gates. None if the Paulis have too many generators, or too few that anticommute.
    """
    generators, words = _generators(paulis)
    if len(generators) > 4:
        return None
    for extra in itertools.product(((0, 0), (1, 0), (0, 1), (1, 1)), repeat=len(generators)):
        extended = [_times(g, {ancilla: p}) if p != (0, 0) else g for g, p in zip(generators, extra)]
        if _qubits_needed(extended) <= 2:
            break
    else:
        return None
    images = []
    for word in words:
        image = {}
        for i in word:
            image = _times(image, extended[i])
        images.append(image)
    gates, targets, left = [], [], extended

    def apply(name, *qubits):
        gates.append((name, *qubits))
        for group in (left, images):
            for i, pauli in enumerate(group):
                if name == "CX":
                    (cx, cz), (tx, tz) = (pauli.get(q, (0, 0)) for q in qubits)
                    new = {qubits[0]: (cx, cz ^ tz), qubits[1]: (tx ^ cx, tz)}
                else:
                    new = {qubits[0]: {"H": _H, "S": _S, "SX": _SX}[name](pauli.get(qubits[0], (0, 0)))}
                group[i] = {q: p for q, p in {**pauli, **new}.items() if p != (0, 0)}

    while left:
        # u goes to X on its first qubit, and a v that anticommutes with it to Z there.
        at = next((i for i, a in enumerate(left) if any(_anticommute(a, b) for b in left)), 0)
        left.insert(0, left.pop(at))
        q = next(iter(left[0]))
        targets.append(q)
        for other, (x, _) in list(left[0].items()):
            if not x:
                apply("H", other)
            elif left[0][other][1]:
                apply("S", other)
        for other in list(left[0]):
            if other != q:
                apply("CX", q, other)
        at = next((i for i, b in enumerate(left) if _anticommute(left[0], b)), None)
        if at is not None:
            left.insert(1, left.pop(at))
            if left[1][q][0]:
                apply("SX", q)
            for other, (x, z) in list(left[1].items()):
                if other != q:
                    if x and z:
                        apply("S", other)
                    if x:
                        apply("H", other)
                    apply("CX", other, q)
        done = left[:1 if at is None else 2]
        # The others lose their part on q, which is a product of u and v.
        rest = [{o: p for o, p in pauli.items() if o != q} for pauli in left[len(done):]]
        left = [pauli for pauli in rest if pauli]
    return gates, targets, images, any(p != (0, 0) for p in extra)
