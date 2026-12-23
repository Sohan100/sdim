"""Counting determined measurements, against Stim at q = 2 and against the tableau at q > 2."""

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._determined import count_determined_measurements

from ._clifford_circuits import GATES, random_gates


def _random_ops(rng, n):
    ops = []
    for _ in range(int(rng.integers(1, 6))):
        ops += random_gates(rng, n, int(rng.integers(0, 8)))
        for a in range(n):
            if rng.random() < 0.5:
                ops.append((str(rng.choice(["M", "M", "M_X", "RESET"])), [a]))
    return ops


def _circuit(q, n, ops):
    circuit = Circuit(n, q)
    for name, qudits in ops:
        circuit.add_gate(name, *qudits)
    return circuit


def _stim(n, ops):
    stim = pytest.importorskip("stim")
    names = {"M": "M", "M_X": "MX", "RESET": "R"}
    circuit = stim.Circuit()
    circuit.append("I", range(n))
    for name, qudits in ops:
        circuit.append(names.get(name) or GATES[name][0], qudits)
    return circuit


def _rank_of_bits(rows):
    pivots = {}
    for bits in rows:
        row = int("0" + "".join(map(str, bits)), 2)
        while row:
            top = row.bit_length() - 1
            if top not in pivots:
                pivots[top] = row
                break
            row ^= pivots[top]
    return len(pivots)


def test_equals_the_rank_of_samples_on_random_circuits():
    """The records vary over a subspace: its dimension is the number that are not determined."""
    rng = np.random.default_rng(1)
    for trial in range(1000):
        n = int(rng.integers(1, 6))
        ops = _random_ops(rng, n)
        theirs = _stim(n, ops)
        records = theirs.num_measurements
        if records:
            samples = theirs.compile_sampler(seed=trial).sample(records + 40).astype(np.uint8)
            free = _rank_of_bits(samples[1:] ^ samples[0])
        else:
            free = 0
        assert count_determined_measurements(_circuit(2, n, ops)) == records - free, trial


def test_equals_stim_on_random_circuits_without_resets():
    """With a RESET, Stim also counts records fixed by the outcome that the reset throws away."""
    rng = np.random.default_rng(2)
    for trial in range(1000):
        n = int(rng.integers(1, 6))
        ops = [op for op in _random_ops(rng, n) if op[0] != "RESET"]
        assert count_determined_measurements(_circuit(2, n, ops)) == _stim(n, ops).count_determined_measurements(), trial


def test_unknown_input_equals_stim():
    rng = np.random.default_rng(3)
    for trial in range(1000):
        n = int(rng.integers(1, 6))
        ops = [op for op in _random_ops(rng, n) if op[0] != "RESET"]
        found = count_determined_measurements(_circuit(2, n, ops), unknown_input=True)
        assert found == _stim(n, ops).count_determined_measurements(unknown_input=True), trial


@pytest.mark.parametrize("q", [2, 3, 7])
def test_unknown_input(q):
    once = _circuit(q, 1, [("M", [0])])
    assert (count_determined_measurements(once), count_determined_measurements(once, unknown_input=True)) == (1, 0)
    assert count_determined_measurements(_circuit(q, 1, [("M", [0]), ("M", [0])]), unknown_input=True) == 1


def test_reset_of_an_entangled_qudit_determines_nothing():
    circuit = _circuit(2, 2, [("H", [0]), ("CNOT", [0, 1]), ("RESET", [1]), ("M", [0])])
    assert count_determined_measurements(circuit) == 0


@pytest.mark.parametrize("task", ["repetition_code:memory", "surface_code:rotated_memory_x"])
def test_equals_stim_on_codes(task):
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    theirs = stim.Circuit.generated(task, distance=5, rounds=4)
    assert count_determined_measurements(from_stim(str(theirs))) == theirs.count_determined_measurements()


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_equals_the_determined_results_of_the_tableau(q):
    """A tableau run says of each measurement whether its result was fixed."""
    rng = np.random.default_rng(q % 1000)
    seen = 0
    for trial in range(200 if q < 7 else 40):
        n = int(rng.integers(1, 4))
        circuit = _circuit(q, n, [op for op in _random_ops(rng, n) if op[0] != "RESET"])
        results = Program(circuit).simulate()
        # Results are listed by qudit.
        flags = []
        order = [(op.name, op.qudit_index) for op in circuit.operations if op.name in ("M", "M_X")]
        taken = [0] * n
        for name, qudit in order:
            entry = results[_offset(order, qudit) + taken[qudit]]
            taken[qudit] += 1
            flags.append(entry.deterministic)
        assert count_determined_measurements(circuit) == sum(flags), trial
        seen += sum(flags)
    assert seen > 20


def _offset(order, qudit):
    return sum(other < qudit for _, other in order)


def test_composite_dimension_is_refused():
    with pytest.raises(ValueError, match="prime dimension"):
        count_determined_measurements(_circuit(9, 1, [("M", [0])]))
