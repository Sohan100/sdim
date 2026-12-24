"""Tests of sdim._circuit_utilities."""

import itertools

import numpy as np
import pytest

from sdim import Circuit
from sdim import _circuit_utilities as utilities
from tests._statevector import _product_rotation, gate_matrix

DIMENSIONS = (2, 3, 4, 5, 6)
ONE = ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "MUL")
TWO = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
GENERATORS = {"I", "X", "X_INV", "Z", "Z_INV", "H", "P", "CNOT"}
PRIMES = (2, 3, 5)


def unitary(circuit: Circuit) -> np.ndarray:
    """The dense matrix of a circuit of gates, from the matrices of the test oracle."""
    q, n = circuit.dimension, circuit.num_qudits
    state = np.eye(q ** n, dtype=complex).reshape((q,) * n + (q ** n,))
    for op in circuit.operations:
        if op.name in ("SPP", "SPP_INV"):
            from sdim.gatedata import parse_pauli_product
            matrix = _product_rotation(op.name, op.params["pauli"], q)
            axes = [factor[0] for factor in parse_pauli_product(op.params["pauli"], q).factors]
        else:
            matrix = gate_matrix(op.name, q, op.params, weyl=None)
            axes = [op.qudit_index] + ([] if op.target_index is None else [op.target_index])
        k = len(axes)
        tensor = matrix.reshape((q,) * (2 * k))
        state = np.moveaxis(np.tensordot(tensor, state, axes=(range(k, 2 * k), axes)), range(k), axes)
    return state.reshape(q ** n, q ** n)


def assert_same_up_to_phase(a, b):
    at = np.unravel_index(np.argmax(np.abs(a)), a.shape)
    phase = b[at] / a[at]
    assert abs(abs(phase) - 1) < 1e-9
    np.testing.assert_allclose(a * phase, b, atol=1e-8)


def units(q):
    return [a for a in range(1, q) if np.gcd(a, q) == 1]


def random_circuit(q, n, length, seed, spp=False):
    rng = np.random.default_rng(seed)
    circuit = Circuit(n, q)
    names = ONE + TWO + (("SPP", "SPP_INV") if spp else ())
    for _ in range(length):
        name = names[rng.integers(len(names))]
        a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        if name in TWO:
            circuit.add_gate(name, a, b)
        elif name == "MUL":
            circuit.add_gate(name, a, a=int(rng.choice(units(q))))
        elif name.startswith("SPP"):
            factors = []
            for qudit in rng.choice(n, int(rng.integers(1, n + 1)), replace=False):
                x, z = 0, 0
                while (x, z) == (0, 0):
                    x, z = (int(v) for v in rng.integers(q, size=2))
                factors.append((int(qudit), x, z))
            circuit.add_gate(name, pauli=factors)
        else:
            circuit.add_gate(name, a)
    return circuit


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("name", ONE + TWO)
def test_every_gate_is_rewritten_exactly(q, name):
    scalars = units(q) if name == "MUL" else [None]
    for a in scalars:
        circuit = Circuit(2, q)
        if name in TWO:
            circuit.add_gate(name, 0, 1)
            circuit.add_gate(name, 1, 0)
        elif name == "MUL":
            circuit.add_gate(name, 1, a=a)
        else:
            circuit.add_gate(name, 1)
        expanded = utilities.expand_to_generators(circuit)
        assert {op.name for op in expanded.operations} <= GENERATORS
        assert_same_up_to_phase(unitary(circuit), unitary(expanded))


@pytest.mark.parametrize("q", DIMENSIONS)
def test_random_circuits_are_rewritten_exactly(q):
    for seed in range(8):
        circuit = random_circuit(q, 3, 25, seed, spp=q in PRIMES)
        expanded = utilities.expand_to_generators(circuit)
        assert {op.name for op in expanded.operations} <= GENERATORS
        assert_same_up_to_phase(unitary(circuit), unitary(expanded))


def test_negated_spp_is_rewritten_exactly():
    circuit = Circuit(3, 2)
    circuit.add_gate("SPP", "!X0*Y1*Z2")
    circuit.add_gate("SPP_INV", "!Y2")
    assert_same_up_to_phase(unitary(circuit), unitary(utilities.expand_to_generators(circuit)))


@pytest.mark.parametrize("q", (7, 11, 9))
def test_mul_at_larger_q(q):
    for a in units(q):
        circuit = Circuit(1, q)
        circuit.add_gate("MUL", 0, a=a)
        assert_same_up_to_phase(unitary(circuit), unitary(utilities.expand_to_generators(circuit)))


def test_a_block_with_a_repeated_qudit_keeps_its_order():
    circuit = Circuit(3, 3)
    circuit.add_gate("CZ", [0, 1, 2], [1, 2, 0])
    circuit.add_gate("H_INV", [0, 0, 1])
    assert_same_up_to_phase(unitary(circuit), unitary(utilities.expand_to_generators(circuit)))


def test_measurements_noise_and_annotations_stay():
    circuit = Circuit(2, 3)
    circuit.add_gate("H_INV", 0)
    circuit.add_gate("N1", 0, prob=0.25, noise_channel="f")
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("TICK")
    circuit.add_gate("DETECTOR", expr="rec[-1] + 2*rec[-2]")
    circuit.add_gate("RESET", 0)
    expanded = utilities.expand_to_generators(circuit)
    kept = [(op.name, op.qudit_index, op.params) for op in circuit.operations[1:]]
    assert [(op.name, op.qudit_index, op.params) for op in expanded.operations[3:]] == kept


def test_expand_refuses():
    circuit = Circuit(1, 3)
    circuit.add_gate("T", 0)
    with pytest.raises(ValueError, match="T is not a Clifford gate"):
        utilities.expand_to_generators(circuit)
    circuit = Circuit(1, 1000003)
    circuit.add_gate("P_INV", 0)
    with pytest.raises(ValueError, match="max_operations"):
        utilities.expand_to_generators(circuit, max_operations=1000)


def reference_layers(circuit, noise):
    """The layers, one operation at a time."""
    front, records, made = {}, [], []
    for i, op in enumerate(circuit.operations):
        if op.name in ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE") or (op.name in ("N1", "N2") and not noise):
            continue
        if op.name == "CCZ":
            qudits = list(op.params["qudits"])
        elif op.name in ("SPP", "SPP_INV", "TPP"):
            from sdim.gatedata import parse_pauli_product
            qudits = [f[0] for f in parse_pauli_product(op.params["pauli"], circuit.dimension).factors]
        else:
            qudits = [v for v in (op.qudit_index, op.target_index) if v is not None]
        at = max([front.get(v, 0) for v in qudits])
        if op.name == "FEEDBACK":
            at = max(at, records[op.params["rec"]] + 1)
        for v in qudits:
            front[v] = at + 1
        if op.name in ("M", "M_X"):
            records.append(at)
        while len(made) <= at:
            made.append([])
        made[at].append(i)
    return made


def mixed_circuit(q, seed):
    rng = np.random.default_rng(seed)
    circuit = Circuit(6, q)
    for _ in range(60):
        kind = rng.integers(9)
        some = [int(v) for v in rng.choice(6, int(rng.integers(1, 4)), replace=False)]
        a, b, c = (int(v) for v in rng.choice(6, 3, replace=False))
        if kind == 0:
            circuit.add_gate("H", some)
        elif kind == 1:
            circuit.add_gate("CNOT", a, [b, c])
        elif kind == 2:
            circuit.add_gate("M", some)
        elif kind == 3:
            circuit.add_gate("TICK")
        elif kind == 4:
            circuit.add_gate("N1", some)
        elif kind == 5:
            circuit.add_gate("N2", a, b)
        elif kind == 6:
            circuit.add_gate("SPP", pauli=[(a, 1, 0), (b, 0, 1)])
        elif kind == 7 and any(op.name == "M" for op in circuit.operations):
            circuit.add_gate("CNOT", "rec[-1]", a)
        elif kind == 8:
            circuit.add_gate("CCZ", [a, b, c])
    return circuit


@pytest.mark.parametrize("q", (2, 5))
@pytest.mark.parametrize("noise", (False, True))
def test_layers_and_depth_against_a_loop(q, noise):
    for seed in range(20):
        circuit = mixed_circuit(q, seed)
        # The same from the list of instructions and from the arrays.
        arrays = mixed_circuit(q, seed)
        arrays = Circuit(6, q) + arrays
        fresh = circuit.copy()
        circuit.operations
        want = reference_layers(circuit, noise)
        for built in (circuit, fresh, arrays):
            assert [layer.tolist() for layer in utilities.layers(built, noise=noise)] == want
            assert utilities.depth(built, noise=noise) == len(want)


def loop_texts():
    return ("QUBIT_COORDS(0) 0\nR 0 1 2\nREPEAT 7 {\n  H 0\n  CZ 0 1\n  X_ERROR(0.1) 2\n  M 1\n"
            "  DETECTOR rec[-1]\n  REPEAT 2 {\n    CX 1 2\n    S_DAG 2\n  }\n}\n")


def looped_and_unrolled(q):
    body = Circuit(3, q)
    body.add_gate("H", 0)
    body.add_gate("CZ", 0, 1)
    body.add_gate("MUL", 2, a=q - 1)
    body.add_gate("N1", 2)
    body.add_gate("M", [1, 2])
    body.add_gate("X_INV", 2)
    body.add_gate("DETECTOR", expr="rec[-1]")
    looped = body * 50
    looped += body * 3
    unrolled = Circuit(3, q)
    for _ in range(53):
        for op in body.operations:
            unrolled.add_gate(op.name, op.qudit_index, op.target_index, **dict(op.params))
    return body, looped, unrolled


@pytest.mark.parametrize("q", (2, 3))
def test_loops_give_what_the_unrolled_circuit_gives(q):
    _, looped, unrolled = looped_and_unrolled(q)
    _, again, _ = looped_and_unrolled(q)
    again *= 1
    assert utilities.depth(again) == utilities.depth(unrolled)
    for a, b in zip(utilities.ops_array(looped), utilities.ops_array(unrolled)):
        np.testing.assert_array_equal(a, b)
    got, want = utilities.pauli_arrays(looped), utilities.pauli_arrays(unrolled)
    for a, b in zip(got[:6], want[:6]):
        np.testing.assert_array_equal(a, b)
    assert not utilities.is_unitary(looped)
    assert str(utilities.expand_to_generators(looped)) == str(utilities.expand_to_generators(unrolled))


def test_ops_array():
    circuit = Circuit(3, 5)
    circuit.add_gate("H", [0, 2])
    circuit.add_gate("MUL", 1, a=-2)
    circuit.add_gate("CNOT", 2, 1)
    circuit.add_gate("TICK")
    circuit.add_gate("CCZ", [0, 1, 2])
    for built in (circuit.copy(), circuit):
        got = utilities.ops_array(built)
        assert [built.gate_data.get_gate_name(int(g)) for g in got.gate] == ["H", "H", "MUL", "CNOT", "TICK", "CCZ"]
        assert got.qudit.tolist() == [0, 2, 1, 2, -1, -1]
        assert got.target.tolist() == [-1, -1, -1, 1, -1, -1]
        assert got.scalar.tolist() == [0, 0, 3, 0, 0, 0]
        built.operations


def test_is_unitary():
    circuit = Circuit(2, 3)
    assert utilities.is_unitary(circuit)
    circuit.add_gate("H", 0)
    circuit.add_gate("TICK")
    circuit.add_gate("T", 0)
    assert utilities.is_unitary(circuit)
    for name in ("M", "M_X", "RESET", "N1"):
        other = circuit.copy()
        other.add_gate(name, 1)
        assert not utilities.is_unitary(other)
        other.operations
        assert not utilities.is_unitary(other)


def spread(channel, q):
    """A channel of PauliArrays as {(x1, z1, x2, z2): probability}."""
    made = {}
    for exponents, prob in zip(*channel):
        choices = [range(1, q) if e < 0 else [int(e)] for e in exponents]
        terms = list(itertools.product(*choices))
        for term in terms:
            made[term] = made.get(term, 0) + prob / len(terms)
    return made


@pytest.mark.parametrize("q", (2, 3, 5))
def test_pauli_arrays(q):
    dist = np.random.default_rng(q).random(q ** 4)
    dist /= dist.sum()
    circuit = Circuit(3, q)
    circuit.add_gate("X_INV", 1)
    circuit.add_gate("H", 1)
    circuit.add_gate("Z", [0, 2])
    circuit.add_gate("N1", [0, 1], prob=0.3)
    circuit.add_gate("N1", 2, prob=0.2, noise_channel="f")
    circuit.add_gate("N1", 2, prob=0.2, noise_channel="p")
    circuit.add_gate("N2", 0, 1, prob=0.1)
    circuit.add_gate("N2", 1, 2, prob_dist=dist)
    circuit.add_gate("N1", 0, pauli_probs={"X*": 0.1, "X*Z*": 0.2})
    circuit.add_gate("N2", 0, 2, pauli_probs={"X,I": 0.1, "Z,XZ": 0.05})
    got = utilities.pauli_arrays(circuit)
    assert got.gate_op.tolist() == [0, 2, 3]
    assert got.gate_qudit.tolist() == [1, 0, 2]
    assert got.gate_exponents.tolist() == [[q - 1, 0], [0, 1], [0, 1]]
    assert got.noise_op.tolist() == list(range(4, 12))
    assert got.noise_qudits.tolist() == [[0, -1], [1, -1], [2, -1], [2, -1], [0, 1], [1, 2], [0, -1], [0, 2]]
    assert got.noise_channel.tolist() == [0, 0, 1, 2, 3, 4, 5, 6]
    channels = [spread(c, q) for c in got.channels]
    paulis = list(itertools.product(range(q), repeat=2))[1:]
    assert channels[0] == pytest.approx({(x, z, 0, 0): 0.3 / (q * q - 1) for x, z in paulis})
    assert channels[1] == pytest.approx({(x, 0, 0, 0): 0.2 / (q - 1) for x in range(1, q)})
    assert channels[2] == pytest.approx({(0, z, 0, 0): 0.2 / (q - 1) for z in range(1, q)})
    assert channels[3] == pytest.approx({p: 0.1 / (q ** 4 - 1)
                                         for p in list(itertools.product(range(q), repeat=4))[1:]})
    assert channels[4] == pytest.approx(dict(zip(list(itertools.product(range(q), repeat=4))[1:], dist[1:])))
    assert sum(channels[5].values()) == pytest.approx(0.3)
    assert channels[6] == pytest.approx({(1, 0, 0, 0): 0.1, (0, 1, 1, 1): 0.05})


def test_large_q_noise_stays_small():
    circuit = Circuit(2, 1000003)
    circuit.add_gate("N1", 0)
    circuit.add_gate("N2", 0, 1)
    got = utilities.pauli_arrays(circuit)
    assert [len(probs) for _, probs in got.channels] == [3, 15]
    assert [probs.sum() for _, probs in got.channels] == pytest.approx([0.01, 0.01])


def test_a_qudit_outside_the_circuit_is_refused():
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 5)
    with pytest.raises(ValueError, match="qudit 5"):
        utilities.depth(circuit)


def random_loops(seed, q):
    """A circuit of nested loops over random parts, and the same written out by add_gate."""
    rng = np.random.default_rng(seed)

    def part():
        circuit = Circuit(7, q)
        for _ in range(int(rng.integers(1, 8))):
            a, b = (int(v) for v in rng.choice(7, 2, replace=False))
            kind = rng.integers(4)
            if kind == 0:
                circuit.add_gate("H", a)
            elif kind == 1:
                circuit.add_gate("CNOT", a, b)
            elif kind == 2:
                circuit.add_gate("N1", a)
            else:
                circuit.add_gate("M", [a, b])
        return circuit

    circuit = part() + part() * int(rng.integers(1, 40))
    inner = part() + part() * int(rng.integers(2, 6))
    circuit += inner * int(rng.integers(1, 30))
    circuit += part()
    return circuit


@pytest.mark.parametrize("noise", (False, True))
def test_depth_of_loops_against_the_written_out_circuit(noise):
    for seed in range(60):
        got = utilities.depth(random_loops(seed, 3), noise=noise)
        written = random_loops(seed, 3)
        written.operations
        assert got == len(reference_layers(written, noise)), seed


def test_depth_of_many_rounds():
    body = Circuit(3, 2)
    body.add_gate("H", 0)
    body.add_gate("CNOT", 0, 1)
    body.add_gate("H", 2)
    # More calls than a circuit that is joined as a list.
    for _ in range(100):
        body.add_gate("TICK")
    assert utilities.depth(body * 10 ** 12) == 2 * 10 ** 12


# Loops whose layers, taken from the largest, come back after 2, 3 and 6 rounds.  The qudits gain
# different amounts in one round, so the plain step of one round never settles.
_UNEVEN = {2: [(0, 2), (1, 5), (2, 3), (5, 6), (3, 4), (6, 7), (4, 1), (7, 0)],
           3: [(2, 4), (5, 6), (3, 2), (7, 3), (6, 1), (5, 0), (0, 4), (1, 7)],
           6: [(0, 2), (5, 4), (9, 1), (8, 1), (7, 13), (12, 10), (12, 11), (9, 5), (0, 13), (7, 3), (4, 10),
               (11, 2), (6, 3), (8, 6)]}


def _loop_of_pairs(pairs, times, extra=(), written_out=False):
    n = max(max(max(pair) for pair in pairs) + 1, 10)
    body = Circuit(n, 2)
    for pair in pairs:
        body.add_gate("CNOT", *pair)
    for name, *qudits in extra:
        body.add_gate(name, *qudits)
    start = Circuit(n, 2)
    start.add_gate("H", 0)
    if not written_out:
        return start + body * times
    for _ in range(times):
        for op in body.operations:
            start.add_gate(op.name, op.qudit_index, op.target_index)
    return start


def _state_period(pairs):
    front, seen = {qudit: 0 for pair in pairs for qudit in pair}, {}
    front[0] = 1
    for k in itertools.count():
        for a, b in pairs:
            front[a] = front[b] = max(front[a], front[b]) + 1
        relative = tuple(front[qudit] - max(front.values()) for qudit in sorted(front))
        if relative in seen:
            return k - seen[relative]
        seen[relative] = k


@pytest.mark.parametrize("period", sorted(_UNEVEN))
def test_depth_of_loops_with_uneven_rounds(period):
    pairs = _UNEVEN[period]
    assert _state_period(pairs) == period
    for times in (*range(1, 30), 97, 98, 99, 100, 101, 102):
        want = utilities.depth(_loop_of_pairs(pairs, times, written_out=True))
        assert utilities.depth(_loop_of_pairs(pairs, times)) == want
    big = 10 ** 9
    near = 600 + (big - 600) % period
    a, b = (utilities.depth(_loop_of_pairs(pairs, k, written_out=True)) for k in (near, near + period))
    # The TICKs keep the loop a loop without the extension too.
    looped = _loop_of_pairs(pairs, big, [("TICK",)] * 100)
    assert utilities.depth(looped) == a + (big - near) // period * (b - a)


def test_depth_of_parts_with_different_periods():
    """Qudits 8 and 9 are a part of their own, which the loop moves at its own rate."""
    for extra in ([("H", 8)], [("H", 8)] * 9 + [("CNOT", 8, 9)]):
        for times in (1, 2, 3, 7, 50, 51, 52, 53, 1000):
            want = utilities.depth(_loop_of_pairs(_UNEVEN[3], times, extra, written_out=True))
            assert utilities.depth(_loop_of_pairs(_UNEVEN[3], times, extra)) == want


def test_expand_keeps_tags_and_copies_tables():
    circuit = Circuit(2, 3)
    circuit.add_gate("CZ", 0, 1, tag="a")
    circuit.add_gate("SWAP", 0, 1)
    circuit.add_gate("H", 0, tag="b")
    table = np.zeros(81)
    table[0], table[1] = 0.75, 0.25
    circuit.add_gate("N2", 0, 1, prob_dist=table)
    made = utilities.expand_to_generators(circuit)
    tags = [op.params.get("tag") for op in made.operations]
    cz = sum(count for _, _, count in utilities._gate_word(utilities._CZ, {}, 3))
    swap = sum(count for _, _, count in utilities._gate_word(utilities._SWAP, {}, 3))
    assert tags == ["a"] * cz + [None] * swap + ["b", None]
    theirs, mine = made.operations[-1].params["prob_dist"], circuit.operations[-1].params["prob_dist"]
    assert np.array_equal(theirs, mine) and not np.shares_memory(theirs, mine)
