"""Small qubit circuits that undo themselves, with noise between the gates that would merge."""

import random

from sdim import Circuit

ONE = ["H", "H_INV", "P", "P_INV", "X", "Z", "X_INV", "Z_INV", "MUL"]
TWO = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]


def _gate(rng, n: int) -> tuple:
    """(name, qudits, the factors of a Pauli product or None)."""
    if rng.random() < 0.6:
        kind = rng.random()
        if kind < 0.45:
            return rng.choice(["T", "T_INV"]), (rng.randrange(n),), None
        if kind < 0.8:
            factors = []
            for a in rng.sample(range(n), rng.randint(1, n)):
                while True:
                    x, z = rng.randrange(2), rng.randrange(2)
                    if x or z:
                        break
                factors.append((a, x, z))
            return rng.choice(["TPP", "TPP_INV"] if rng.random() < 0.75 else ["SPP", "SPP_INV"]), (), factors
        if kind < 0.92 and n > 1:
            return rng.choice(["CS", "CS_INV"]), tuple(rng.sample(range(n), 2)), None
        if n > 1 and kind < 0.97:
            return "CH", tuple(rng.sample(range(n), 2)), None
        if n > 2:
            return "CCZ", tuple(rng.sample(range(n), 3)), None
        return "T", (0,), None
    if n > 1 and rng.random() < 0.45:
        return rng.choice(TWO), tuple(rng.sample(range(n), 2)), None
    name, qudits = rng.choice(ONE), (rng.randrange(n),)
    if name == "MUL":
        rng.randrange(1, 2)
    return name, qudits, None


def _undone(name: str) -> str:
    return name if name == "MUL" else name[:-4] if name.endswith("_INV") else name + "_INV"


def circuit(seed: int) -> tuple:
    """(the circuit without noise, the noisy one, [(after, qudits, {pauli: probability})])."""
    rng = random.Random(seed + 9000)
    n, ops = rng.choice([2, 3, 4]), []

    def noise():
        two = rng.random() < 0.5
        paulis = [tuple(rng.randrange(2) for _ in range(4 if two else 2)) for _ in range(rng.randint(2, 6))]
        table = {pauli: rng.choice([0.02, 0.05, 0.1]) for pauli in paulis if any(pauli)}
        if not table:
            table[(1, 0, 1, 1) if two else (1, 1)] = 0.1
        table[(0,) * (4 if two else 2)] = 1 - sum(table.values())
        ops.append(("NOISE", tuple(rng.sample(range(n), 2)) if two else (rng.randrange(n),), table))

    body = [_gate(rng, n) for _ in range(rng.randint(2, 6))]
    body = [gate for gate in body if gate[0] not in ("SWAP", "CCZ", "CH")]
    for gate in body:
        ops.append(gate)
        if rng.random() < 0.6:
            noise()
    noise()
    for name, qudits, factors in reversed(body):
        ops.append((_undone(name), qudits, factors))
        if rng.random() < 0.5:
            noise()

    quiet, noisy, tables = Circuit(n, 2), Circuit(n, 2), []
    for name, qudits, data in [("H", (a,), None) for a in range(n)] + ops + [("M_X", (a,), None) for a in range(n)]:
        if name == "NOISE":
            tables.append((len(quiet.operations) - 1, qudits, data))
            noisy.add_gate(f"N{len(qudits)}", *qudits, pauli_probs={k: p for k, p in data.items() if any(k)})
            continue
        for c in (quiet, noisy):
            if data:
                c.add_gate(name, "*".join(("Y" if x and z else "X" if x else "Z") + str(a) for a, x, z in data))
            elif name == "MUL":
                c.add_gate(name, qudits[0], a=1)
            else:
                c.add_gate(name, *qudits)
    for c in (quiet, noisy):
        for a in range(n):
            c.add_gate("LOGICAL_OBSERVABLE" if a == n - 1 else "DETECTOR", expr=f"rec[{a}]")
    return quiet, noisy, tables
