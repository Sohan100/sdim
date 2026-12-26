"""The first row of a call for a dense circuit: the one that the relations give, whichever way makes it (sdim._streams.FRAMES)."""

import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _frame_forward, _streams
from sdim import _measurement_records as records
from sdim import _measurement_records_kernel as kernel
from sdim.circuit import operations_of
from sdim.program import _records_needed_cached
from sdim.tableau._draws import zero_outcomes
from sdim.tableau.tableau_runner import written_out

from .test_frame_draws import LARGE, random_circuit
from .test_measurement_records import ladder_circuit, seeded

NATIVE = _backend._native() is not None
PRIMES = (2, 3, 5, 7, 257, 32771, 65537, LARGE)


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_streams, "FRAMES", True)


def take(monkeypatch, way: str):
    """'plan' gives every circuit its relations, 'log' and 'shot' refuse every one and make the first row in one of the two ways."""
    monkeypatch.setattr(records, "_tangled", lambda *args: False)
    monkeypatch.setattr(records, "is_tangled", lambda *args, **kwargs: False)
    monkeypatch.setattr(records, "most_terms", lambda *args: 1 << 40 if way == "plan" else 0)
    # The same limits for the plan that the object of a circuit makes.
    limit = 1 << 30 if way == "plan" else 0
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ((1 << 31, limit),))
    monkeypatch.setattr(records, "_MOST_FOR_A_RECORD", limit)
    monkeypatch.setattr(records, "_FEWEST_QUDITS", 1 << 40)     # no probe
    monkeypatch.setattr(_frame_forward, "_MOST_LOG_BYTES", 1 << 26 if way == "log" else 0)


def rows_of(monkeypatch, way, circuits, shots=70, start=None, expect=True, seed=4, **options):
    take(monkeypatch, way)
    circuits = [one + Circuit(one.num_qudits, one.dimension) for one in circuits]     # programs of the same circuit share its plan
    program = Program(circuits[0], start)
    for circuit in circuits[1:]:
        program.append_circuit(circuit)
    out, asked = [], []
    own = _frame_forward._first_row
    monkeypatch.setattr(_frame_forward, "_first_row", lambda *args: asked.append(args[2]) or own(*args))
    for k in range(2):      # the second call finds what the first one has kept
        seeded(seed + k)
        out.append(program.sample_measurements(shots, **options))
    monkeypatch.setattr(_frame_forward, "_first_row", own)
    n, q = program._tableau_size()
    if expect:
        assert records.is_refused(program, program.circuits, n, q) is (way != "plan")
        if way != "plan":
            logged = way == "log" and NATIVE and q > 2 and len(circuits) == 1 and start is None
            assert any("_log" in plan.__dict__ for plan in asked) is logged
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
        log, shot = (rows_of(monkeypatch, way, [circuit], expect=noise) for way in ("log", "shot"))
        for a, b, c in zip(wanted, log, shot):
            assert np.array_equal(a[0], b[0])
            assert np.array_equal(b, c)
            assert n < 9 or not noise or not np.array_equal(a[1:], b[1:])      # the others are frames with fills


@pytest.mark.parametrize("q", (2, 3, 257, LARGE))
def test_the_first_row_does_not_depend_on_the_call(q, monkeypatch):
    circuit = dense_circuit(q, 20, 5)
    # Reading the operations makes a list of them, which has no log.
    measured = np.array([op.gate_name != "RESET" for op in dense_circuit(q, 20, 5).operations if op.gate_id in (14, 15, 16)])
    for way in ("log", "shot"):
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
    for way in ("log", "shot"):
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
    take(monkeypatch, "log")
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
    for way in ("log", "shot"):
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


def logged(circuit, n, q, isa, most=1 << 26):
    store = operations_of(circuit)
    assert written_out(store)
    return _backend._native().flat_store_log(store, store._derived, n, q, _records_needed_cached, isa, most)


@pytest.mark.skipif(not NATIVE, reason="the extension has the log")
@pytest.mark.parametrize("q", PRIMES[1:])
def test_a_replay_is_the_shot_on_the_tableau(q):
    """For any change of the records by noise, on circuits with more random records than a batch, at every instruction set."""
    for n, seed in ((3, 1), (12, 2), (40, 3), (150, 4)):
        circuit = dense_circuit(q, n, seed)
        plan = _frame_forward.plan_of([circuit], n, q, records=True)
        initial = Program(circuit)._shot_initial()
        zero, deterministic = _frame_forward._quiet_shot([circuit], plan, initial, zero_outcomes())
        change = np.random.default_rng(seed).integers(0, q, len(zero))
        wanted = _frame_forward._shot_with([circuit], plan, initial, 11, change, deterministic)
        for isa in _backend.native_supported_isas():
            values, flags, log = logged(circuit, n, q, isa)
            assert np.array_equal(values, zero) and np.array_equal(flags, deterministic)
            for _ in range(2):      # a replay leaves the log as it was
                row = (zero + change) % q
                log.fill(11, row)
                assert np.array_equal(row, wanted)


@pytest.mark.skipif(not NATIVE, reason="the extension has the log")
def test_the_limit_of_a_log_and_wrong_rows():
    circuit, isa = dense_circuit(5, 40, 1), _backend.native_isa()
    values, flags, log = logged(circuit, 40, 5, isa)
    assert log.bytes > 1000 and log.records == len(values)
    again = logged(circuit, 40, 5, isa, log.bytes)
    assert again[2].bytes == log.bytes
    cut = logged(circuit, 40, 5, isa, log.bytes // 2)
    assert cut[2] is None and np.array_equal(cut[0], values) and np.array_equal(cut[1], flags)
    for wrong in (values[1:].copy(), values - 5, values + 5):
        with pytest.raises(ValueError, match="record"):
            log.fill(7, wrong)
    with pytest.raises(ValueError, match="odd"):
        logged(dense_circuit(2, 40, 1), 40, 2, isa)


def moved_circuit(q, noise=False):
    """A circuit whose relations have 1,154 terms under a limit of 1,800, and which the search still refuses."""
    n, rng, circuit = 600, random.Random(1), Circuit(600, q)
    circuit.add_gates("H", [a for a in range(n) if rng.random() < 0.9])
    for layer in range(10):
        order = rng.sample(range(n), n)
        for a, b in zip(order[::2], order[1::2]):
            circuit.add_gate("CNOT", a, b)
        if layer == 5:
            circuit.add_gates("H", rng.sample(range(n), n // 8))
        if noise:
            circuit.add_gates("N1", order[:50], noise_channel="d", prob=0.05)
    circuit.add_gates("M", list(range(n)))
    return circuit


@pytest.mark.parametrize("q", (32771, LARGE))
def test_a_refused_circuit_under_the_limit(q):
    """The search guesses that its relations are too long. The rows of the frames satisfy them, and all calls have the same shots."""
    n, circuit = 600, moved_circuit(q)
    gates, factors = records._read(None, [circuit], n, q, False, False)[:2]
    limit = records.most_terms(q, len(gates) // 3, n, *records._MOST_TERMS)
    ends, members, weights = kernel.record_relations(n, q, gates, factors, 1 << 40, records._MOST_SOLVING[1])[:3]
    assert (len(members), limit, len(ends) - 1) == (1154, 1800, 51)
    for use_native in (True, False) if _backend._native() is not None else (False,):
        assert records.plan_of([circuit], n, q, use_native=use_native, tell=True) is records.STOPPED
    seeded(5)
    rows = Program(circuit).sample_measurements(100)
    assert len(np.unique(rows, axis=0)) == 100
    products = rows[:, members].astype(object) * weights
    for lo, hi in zip(ends[:-1], ends[1:]):
        assert not (products[:, lo:hi].sum(axis=1) % q).any()

    noisy = moved_circuit(q, noise=True)
    for lo, hi in zip(ends[:-1].tolist(), ends[1:].tolist()):
        noisy.add_gate("DETECTOR", expr=" + ".join(f"{w} * rec[{m - n}]" for m, w in zip(members[lo:hi].tolist(), weights[lo:hi].tolist())))
    seeded(6)
    rows = Program(noisy).sample_measurements(20)
    seeded(6)
    detectors, _ = Program(noisy).sample_detectors(20)
    seeded(6)
    simulated = np.asarray(Program(noisy).simulate(shots=21, raw_detector_output=True)[1][0]).T[-20:]
    products = rows[:, members].astype(object) * weights
    wanted = np.array([products[:, lo:hi].sum(axis=1) % q for lo, hi in zip(ends[:-1], ends[1:])]).T.astype(np.int64)
    assert detectors.any() and np.array_equal(detectors, wanted) and np.array_equal(simulated, wanted)
