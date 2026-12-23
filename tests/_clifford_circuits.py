"""Random circuits built for sdim and Stim at once."""

# sdim name: (Stim name, number of qudits)
GATES = {"H": ("H", 1), "H_INV": ("H", 1), "P": ("S", 1), "P_INV": ("S_DAG", 1), "X": ("X", 1), "X_INV": ("X", 1), "Z": ("Z", 1), "Z_INV": ("Z", 1),
         "CNOT": ("CX", 2), "CNOT_INV": ("CX", 2), "CZ": ("CZ", 2), "CZ_INV": ("CZ", 2), "SWAP": ("SWAP", 2)}
ONE_QUDIT = [name for name, (_, k) in GATES.items() if k == 1]
TWO_QUDIT = [name for name, (_, k) in GATES.items() if k == 2]


def random_gates(rng, n, count):
    """`count` gates on n qudits, as (name, qudits)."""
    out = []
    for _ in range(count):
        names = TWO_QUDIT if n > 1 and rng.random() < 0.4 else ONE_QUDIT
        name = str(rng.choice(names))
        out.append((name, rng.choice(n, GATES[name][1], replace=False).tolist()))
    return out
