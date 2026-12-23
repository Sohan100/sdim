"""
The statement of sdim/tableau/SYMBOLIC_NOISE.md: Pauli faults add the record flips of a frame that starts at zero to
the forms of a circuit, with resets and feedback.
"""
import numpy as np
import pytest

from sdim import Circuit
from sdim._symbol_run import SymbolRun
from sdim.gatedata import feedback_label
from tests.test_fixed_records import random_circuit


def with_faults(circuit, faults):
    """The circuit with X^x Z^z on a qudit in front of operation i, for the faults (i, qudit, x, z)."""
    made = Circuit(circuit.num_qudits, circuit.dimension)

    def powers(name, qudit, k):
        if k:
            made.add_gate("MUL", qudit, a=k if name == "Z" else pow(k, -1, circuit.dimension))
            made.add_gate(name, qudit)
            made.add_gate("MUL", qudit, a=pow(k, -1, circuit.dimension) if name == "Z" else k)

    for i, op in enumerate(circuit.operations):
        for at, qudit, x, z in faults:
            if at == i:
                powers("X", qudit, x)
                powers("Z", qudit, z)
        made.add_gate(op.name, op.qudit_index, *([] if op.target_index is None else [op.target_index]),
                      **(op.params or {}))
    return made


def frame_flips(circuit, faults):
    """The record flips of M and M_X of a frame that starts at zero."""
    q = circuit.dimension
    x, z = [0] * circuit.num_qudits, [0] * circuit.num_qudits
    flips = []
    for i, op in enumerate(circuit.operations):
        for at, qudit, dx, dz in faults:
            if at == i:
                x[qudit], z[qudit] = (x[qudit] + dx) % q, (z[qudit] + dz) % q
        a, b = op.qudit_index, op.target_index
        if op.name == "H":
            x[a], z[a] = -z[a] % q, x[a]
        elif op.name == "P":
            z[a] = (z[a] + x[a]) % q
        elif op.name == "MUL":
            x[a], z[a] = x[a] * op.params["a"] % q, z[a] * pow(op.params["a"], -1, q) % q
        elif op.name == "CNOT":
            x[b], z[a] = (x[b] + x[a]) % q, (z[a] - z[b]) % q
        elif op.name == "CZ":
            z[a], z[b] = (z[a] + x[b]) % q, (z[b] + x[a]) % q
        elif op.name == "SWAP":
            x[a], x[b], z[a], z[b] = x[b], x[a], z[b], z[a]
        elif op.name == "M":
            flips.append(x[a])
        elif op.name == "M_X":
            flips.append(z[a])
        elif op.name == "RESET":
            x[a] = z[a] = 0
        elif op.name == "FEEDBACK":
            dx, dz = feedback_label(op.params["pauli"], q)
            by = flips[op.params["rec"]]
            x[a], z[a] = (x[a] + by * dx) % q, (z[a] + by * dz) % q
        else:
            assert op.name == "X"
    return np.array(flips, dtype=np.int64)


def matrix(run):
    made = np.zeros((run.num_records, run.num_symbols), dtype=np.int64)
    rows = np.repeat(np.arange(run.num_records), np.diff(run.start))
    made[rows, run.symbol] = run.coef if len(run.coef) else 1
    return made


@pytest.mark.parametrize("q", (2, 3, 5, 7, 65537))
def test_faults_add_the_flips_of_a_frame_from_zero(q):
    rng = np.random.default_rng(q)
    with_flips = 0
    for _ in range(150):
        n = int(rng.integers(1, 5))
        circuit = random_circuit(rng, n, q, int(rng.integers(5, 50)))
        size = len(circuit.operations)
        if not size:
            continue
        faults = [(int(rng.integers(size)), int(rng.integers(n)), int(rng.integers(q)), int(rng.integers(q)))
                  for _ in range(int(rng.integers(1, 5)))]
        clean, noisy = SymbolRun(circuit, resets=False), SymbolRun(with_faults(circuit, faults), resets=False)
        flips = frame_flips(circuit, faults)
        if not len(flips):
            continue
        # Both have uniform symbols, so the laws are equal if the matrices are and the constants differ by A t.
        a = matrix(clean)
        assert np.array_equal(a, matrix(noisy))
        # Record random[r] = s is symbol s itself, which gives t.
        left = (noisy.constant - clean.constant - flips) % q
        t = np.zeros(clean.num_symbols, dtype=np.int64)
        drawn = clean.random >= 0
        t[clean.random[drawn]] = left[drawn]
        assert not ((left.astype(object) - a.astype(object) @ t.astype(object)) % q).any()
        with_flips += flips.any()
    assert with_flips > 40
