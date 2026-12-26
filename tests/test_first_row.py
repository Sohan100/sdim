"""The first row of a call for a dense circuit: the one that the relations give, whichever way makes it (sdim._streams.FRAMES)."""

import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _frame_forward, _streams
from sdim import _measurement_records as records

from .test_frame_draws import LARGE, random_circuit
from .test_measurement_records import ladder_circuit, seeded

NATIVE = _backend._native() is not None
PRIMES = (2, 3, 5, 7, 257, 32771, 65537, LARGE)


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_streams, "FRAMES", True)


def take(monkeypatch, way: str):
    """'plan' gives every circuit its relations, 'kept' and 'shot' refuse every one and make the first row in one of the two ways."""
    monkeypatch.setattr(records, "_tangled", lambda *args: False)
    monkeypatch.setattr(records, "is_tangled", lambda *args, **kwargs: False)
    monkeypatch.setattr(records, "most_terms", lambda *args: 1 << 40 if way == "plan" else 0)
    monkeypatch.setattr(records, "_MOST_KEPT_TERMS", 1 << 23 if way == "kept" else 0)


def rows_of(monkeypatch, way, circuits, shots=70, start=None, expect=True, seed=4, **options):
    take(monkeypatch, way)
    program = Program(circuits[0], start)
    for circuit in circuits[1:]:
        program.append_circuit(circuit)
    out = []
    for k in range(2):      # the second call finds what the first one has kept
        seeded(seed + k)
        out.append(program.sample_measurements(shots, **options))
    n, q = program._tableau_size()
    if expect:
        assert records.is_refused(program, program.circuits, n, q) is (way != "plan")
        assert (program.__dict__.get("_first_row") is not None) is (way == "kept" and NATIVE)
    return out


def dense_circuit(q, n, seed, noise=True):
    rng = random.Random(seed)
    circuit = Circuit(n, q)
    for _ in range(3):
        for a in range(n):
            circuit.add_gate("H" if rng.random() < .5 else "P", a)
        for _ in range(3 * n):
            circuit.add_gate(rng.choice(("CNOT", "CZ", "CNOT_INV")), *rng.sample(range(n), 2))
        for a in range(n):
            if noise:
                circuit.add_gate("N1", a, noise_channel="d", prob=.1)
            circuit.add_gate(rng.choice(("M", "M", "M_X", "RESET")), a)
    return circuit


@pytest.mark.parametrize("q", PRIMES)
def test_every_way_gives_the_row_of_the_relations(q, monkeypatch):
    for n, seed, noise in ((3, 1, True), (9, 2, True), (9, 3, False), (70, 4, True)):
        circuit = dense_circuit(q, n, seed, noise)
        wanted = rows_of(monkeypatch, "plan", [circuit], expect=noise)
        kept, shot = (rows_of(monkeypatch, way, [circuit], expect=noise) for way in ("kept", "shot"))
        for a, b, c in zip(wanted, kept, shot):
            assert np.array_equal(a[0], b[0])
            assert np.array_equal(b, c)
            assert n < 9 or not noise or not np.array_equal(a[1:], b[1:])      # the others are frames with fills


@pytest.mark.parametrize("q", (2, 3, 257, LARGE))
def test_the_first_row_does_not_depend_on_the_call(q, monkeypatch):
    circuit = dense_circuit(q, 20, 5)
    measured = np.array([op.gate_name != "RESET" for op in circuit.operations if op.gate_id in (14, 15, 16)])
    for way in ("kept", "shot"):
        whole = rows_of(monkeypatch, way, [circuit], 3000)[0]
        assert np.array_equal(rows_of(monkeypatch, way, [circuit], 1)[0], whole[:1])
        assert np.array_equal(rows_of(monkeypatch, way, [circuit], 3000, dtype="auto")[0], whole)
        assert np.array_equal(rows_of(monkeypatch, way, [circuit], 3000, chunk_size=100)[0], whole)
        assert np.array_equal(rows_of(monkeypatch, way, [circuit], 40, _reset_columns=False)[0], whole[:40, measured])
        seeded(4)
        assert np.array_equal(np.concatenate(list(Program(circuit).iter_measurements(3000, chunk_size=700))), whole)
        if q == 2:
            packed = rows_of(monkeypatch, way, [circuit], 3000, bit_packed=True)[0]
            assert np.array_equal(np.unpackbits(packed, axis=1, count=whole.shape[1], bitorder="little"), whole)
            packed = rows_of(monkeypatch, way, [circuit], 40, bit_packed=True, _reset_columns=False)[0]
            assert np.array_equal(np.unpackbits(packed, axis=1, count=int(measured.sum()), bitorder="little"), whole[:40, measured])


@pytest.mark.parametrize("q", (2, 3, 257))
def test_other_starts_and_several_circuits(q, monkeypatch):
    n = 6
    flip = Circuit(n, q)
    for a in range(0, n, 2):
        flip.add_gate("X", a)
    program = Program(flip)
    program.simulate(shots=1)
    start = program.stabilizer_tableau
    parts = [dense_circuit(q, n, seed) for seed in (1, 2)]
    for way in ("kept", "shot"):
        for circuits, begin in ((parts, None), (parts[:1], start), (parts, start)):
            wanted, found = (rows_of(monkeypatch, one, circuits, start=begin) for one in ("plan", way))
            assert all(np.array_equal(a[0], b[0]) for a, b in zip(wanted, found))


@pytest.mark.parametrize("q", (2, 3, 5, 65537))
def test_simulate_gives_the_first_row_without_noise(q, monkeypatch):
    """For the same seed, which one takes from `random` and the other from NumPy."""
    circuit = ladder_circuit(q, 70, 6, noise=0)
    seed = 1234567
    monkeypatch.setattr(_frame_forward, "_draw_seed", lambda: seed)
    program = Program(circuit)
    row = program.sample_measurements(1)[0]
    monkeypatch.setattr(random, "getrandbits", lambda bits: seed)
    # One result for each measurement, qudit by qudit
    shot = [one.measurement_value for one in Program(circuit).simulate(shots=1)]
    assert row.reshape(6, 70).T.ravel().tolist() == shot


def test_a_changed_circuit_takes_new_relations(monkeypatch):
    take(monkeypatch, "kept")
    circuit = dense_circuit(3, 12, 6)
    program = Program(circuit)
    program.sample_measurements(5)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gates("M", [0, 1])
    seeded(9)
    found = program.sample_measurements(5)
    seeded(9)
    assert np.array_equal(found, Program(circuit).sample_measurements(5))
    take(monkeypatch, "plan")
    seeded(9)
    assert np.array_equal(found[0], Program(circuit).sample_measurements(5)[0])


@pytest.mark.parametrize("q", (2, 3, 257))
def test_a_circuit_can_change_before_its_first_row_is_written(q, monkeypatch):
    """The rows are those of the circuit at the call."""
    for way in ("kept", "shot"):
        take(monkeypatch, way)
        seeded(6)
        wanted = Program(dense_circuit(q, 12, 6)).sample_measurements(200)
        circuit = dense_circuit(q, 12, 6)
        operations = circuit.operations
        program = Program(circuit)
        seeded(6)
        chunks = program.iter_measurements(200, chunk_size=64)
        i, j = (next(k for k, op in enumerate(operations) if op.name == name) for name in ("H", "CNOT"))
        operations[i], operations[j] = operations[j], operations[i]
        assert np.array_equal(np.concatenate(list(chunks)), wanted)


@pytest.mark.skipif(not NATIVE, reason="only the extension keeps relations")
@pytest.mark.parametrize("q", (2, 3, 65537))
def test_a_refused_circuit_gets_its_relations_after_some_calls(q, monkeypatch):
    """The probe refuses the ladder. The first rows stay the same when the relations take over from the tableau."""
    circuit = ladder_circuit(q, 300, 5)
    monkeypatch.setattr(_frame_forward, "_SHOTS_BEFORE_SEARCH", 100)
    never = Program(circuit)
    seeded(2)
    wanted = [never.sample_measurements(3) for _ in range(4)]
    assert never.__dict__["_first_row"] is None
    monkeypatch.setattr(_frame_forward, "_SHOTS_BEFORE_SEARCH", 1)
    soon = Program(ladder_circuit(q, 300, 5))
    seeded(2)
    assert np.array_equal(wanted[0], soon.sample_measurements(3))
    assert soon.__dict__["_first_row"] is not None
    monkeypatch.setattr(_frame_forward, "_quiet_shot", None)        # no shot from here on
    assert all(np.array_equal(one, soon.sample_measurements(3)) for one in wanted[1:])


# Where the reviewed release began to leave a circuit to the sampler with a reference shot, for each q.
@pytest.mark.parametrize("q, n", ((65537, 24), (LARGE, 20), (257, 100), (37, 100), (5, 200), (3, 400), (2, 300)))
def test_records_and_detectors_have_the_same_shots(q, n):
    rng = random.Random(1)
    circuit = Circuit(n, q)
    circuit.add_gates("H", list(range(0, n, 2)))
    for _ in range(5 * n):
        circuit.add_gate("CNOT", *rng.sample(range(n), 2))
    for _ in range(2):
        for a in range(n):
            circuit.add_gate("N1", a, noise_channel="d", prob=0.05)
        circuit.add_gates("M", list(range(n)))
    for a in range(n):
        circuit.add_gate("DETECTOR", expr=f"rec[{a - n}] - rec[{a - 2 * n}]")
    for shots in (1, 20):
        seeded(3)
        rows = Program(circuit).sample_measurements(shots)
        seeded(3)
        detectors, _ = Program(circuit).sample_detectors(shots)
        assert np.array_equal((rows[:, n:] - rows[:, :n]) % q, detectors)
        assert shots == 1 or detectors.any()


@pytest.mark.skipif(not NATIVE, reason="the extension keeps them")
@pytest.mark.parametrize("q", (2, 3, 5, 257, 65537))
def test_the_search_goes_on_behind_the_limit(q):
    """The choice stays that of the search that stops, and the relations are those of one without a limit."""
    native = _backend._native()
    circuit = ladder_circuit(q, 80, 5)
    gates, factors = records._read(native, [circuit], 80, q, True, False)[:2]
    whole = native.record_relations(80, q, gates, factors, 1 << 40, 1 << 40)
    terms = len(whole[1])
    for most in (0, 100, terms - 1, terms, terms + 1):
        found = native.record_relations(80, q, gates, factors, most, 1 << 40, keep_terms=1 << 23)
        assert len(found) == (5 if most < terms else 4)
        assert all(map(np.array_equal, found[:4], whole))
        assert (native.record_relations(80, q, gates, factors, most, 1 << 40) is None) is (most < terms)
    assert native.record_relations(80, q, gates, factors, 0, 1 << 40, keep_terms=terms - 1) is None


@pytest.mark.skipif(not NATIVE, reason="there is no such object without the extension")
def test_wrong_relations_are_refused():
    native = _backend._native()

    def of(ends, rows, coefs, q=5, count=4):
        return native._FirstRow(q, count, *(np.array(part, dtype=np.int64) for part in (ends, rows, coefs)))

    good = of([0, 2], [0, 2], [3, 1])
    row = np.array([1, 2, 3, 4])
    good.fill(7, row)
    for wrong in (([0, 2], [0, 4], [3, 1]), ([0, 2], [2, 0], [3, 1]), ([0, 2], [0, 2], [3, 2]), ([0, 2], [0, 2], [5, 1]),
                  ([0, 2], [-1, 2], [3, 1]), ([0, 3], [0, 2], [3, 1]), ([0, 0], [], []), ([0, 1, 2], [2, 1], [1, 1])):
        with pytest.raises(ValueError, match="not valid"):
            of(*wrong)
    for wrong in (np.array([1, 2, 3]), np.array([1, 2, 3, 5]), np.array([-1, 2, 3, 4])):
        with pytest.raises(ValueError, match="FirstRow.fill"):
            good.fill(7, wrong)
