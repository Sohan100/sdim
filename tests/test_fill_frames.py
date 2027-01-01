"""Records from frames that carry their own fills, on the reference shot whose random outcomes are all 0 (sdim._streams.FRAMES)."""

import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _frame_forward, _streams
from sdim import _measurement_records as records

from ._statevector import record_law
from .test_frame_draws import LARGE, random_circuit
from .test_measurement_records import assert_close, chi_squared, ladder_circuit, seeded, small_circuit

NATIVE = _backend._native() is not None
ISAS = _backend.native_supported_isas() if NATIVE else (None,)
PRIMES = (2, 3, 5, 7, 257, 32771, 65537, LARGE)


@pytest.fixture(autouse=True)
def frames(monkeypatch):
    """Every circuit takes the frames, however short its relations are."""
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_streams, "FRAMES", True)
    monkeypatch.setattr(records, "record_sampler", lambda *args, **kwargs: None)


def zero_records(circuits, n, q, initial=None):
    plan = _frame_forward.plan_of(circuits, n, q, records=True)
    return _frame_forward._zero_records(circuits, plan, _frame_forward.PendingIdentity(n, q) if initial is None else initial)[0]


@pytest.mark.parametrize("q", (2, 3, 5))
def test_whole_records_have_the_exact_law(q):
    shots, total, freedom = 100_000, 0.0, 0
    for seed in range(30):
        circuit, twin = small_circuit(q, seed)
        law = record_law(twin)
        seeded(2000 + seed)
        rows = Program(circuit).sample_measurements(shots)
        place = {record: i for i, record in enumerate(law)}
        found, counts = np.unique(rows, axis=0, return_counts=True)
        full = np.zeros(len(law))
        full[[place[tuple(row)] for row in found.tolist()]] = counts        # every record that comes up is possible
        one, own = chi_squared(full, shots * np.array(list(law.values())))
        assert_close(one, own, seed)
        total, freedom = total + one, freedom + own
    assert freedom > 200
    assert_close(total, freedom)


@pytest.mark.parametrize("q", PRIMES)
def test_random_outcomes_of_the_reference_are_zero(q):
    """The others are the constants that the relations give, and nothing is drawn from the generators."""
    fixed = 0
    for seed in range(12):
        n = 2 + seed % 5
        circuit = random_circuit(q, seed, n=n, length=60)
        state = random.getstate()
        values = zero_records([circuit], n, q)
        assert random.getstate() == state
        plan = records.plan_of([circuit], n, q)
        ends, rows, coefs, constants = plan.relations
        assert not values[plan.random].any()
        for j, constant in enumerate(constants.tolist()):
            at = slice(ends[j], ends[j + 1])
            total = sum(int(a) * int(values[r]) for a, r in zip(coefs[at], rows[at]))
            assert (total - constant) % q == 0
        fixed += len(constants)
        assert np.array_equal(zero_records([circuit], n, q), values)
    assert fixed > 20


@pytest.mark.parametrize("q", (2, 3, 257))
def test_the_reference_of_other_starts_and_several_circuits(q):
    n = 3
    circuits = [random_circuit(q, seed, n=n, length=25) for seed in (1, 2)]
    joined = random_circuit(q, 1, n=n, length=25) + random_circuit(q, 2, n=n, length=25)
    assert np.array_equal(zero_records(circuits, n, q), zero_records([joined], n, q))
    flip, start = Circuit(n, q), Circuit(n, q)
    flip.add_gate("X", 1)
    for circuit in (flip, start):
        for a in range(n):
            circuit.add_gate("M", a)
    assert zero_records([flip], n, q).tolist() == [0, 1, 0]
    flipped = Circuit(n, q)
    flipped.add_gate("X", 1)
    program = Program(flipped)
    program.simulate(shots=1)
    tableau = program.stabilizer_tableau
    assert zero_records([start], n, q, tableau).tolist() == [0, 1, 0]


def twin_rows(circuit, n, q, key, first, shots):
    """The rows of the numba kernel, with the reference added here."""
    plan = _frame_forward.plan_of([circuit], n, q, records=True, use_native=False)
    source = _frame_forward.ForwardShots(plan, 1, first + shots)
    source.key = key
    rows = np.empty((shots, plan.records), dtype=np.int64)
    source.fill((first, shots), (rows, rows[:, :0]), False)
    return (rows + zero_records([circuit], n, q)) % q


@pytest.mark.skipif(not NATIVE, reason="compares the extension with the numba twin")
@pytest.mark.parametrize("n, noise", ((5, True), (40, False), (700, True)))
@pytest.mark.parametrize("q", PRIMES)
def test_every_kernel_gives_the_rows_of_the_twin(q, n, noise, monkeypatch):
    """
    At n = 700 the frame takes fewer words of shots together than a tile has, so its fills come in parts. The first row stays
    that of the frames here, and tests/test_first_row.py has the other one.
    """
    monkeypatch.setattr(_frame_forward, "_first_row", lambda *args: None)
    if n == 5:
        circuit = random_circuit(q, 3, n=n, length=80)
    else:
        rng = random.Random(n)
        circuit = Circuit(n, q)
        for a in range(n):
            circuit.add_gate("H" if a % 2 else "P", a)
        for _ in range(3):
            order = rng.sample(range(n), n)
            for a, b in zip(order[::2], order[1::2]):
                circuit.add_gate(rng.choice(("CNOT", "CZ")), a, b)
        if noise:
            circuit.add_gate("N1", 0, prob=0.2)
        for a in range(n):
            circuit.add_gate(("M", "M_X", "RESET")[a % 3], a)
        for a in range(0, n, 2):
            circuit.add_gate("M", a)
    shots = 1300 if n < 700 else 700
    seeded(9)
    program = Program(circuit)
    source, compute, (width,) = program._event_records(shots)
    wanted = twin_rows(circuit, n, q, source.key, 0, shots)
    assert width == wanted.shape[1]
    types = [t for t in (np.uint8, np.uint16, np.uint32, np.int64) if q - 1 <= np.iinfo(t).max]
    for isa in ISAS:
        source.isa = isa
        for dtype in types:
            for first, count in ((0, shots), (0, 3), (64, 64), (130, 401), (shots - 1, 1)):
                got = np.empty((count, width), dtype=dtype)
                compute((first, count), (got,))
                assert np.array_equal(got, wanted[first:first + count]), (isa, dtype, first, count)
    if q == 2:
        source, compute, _ = program._event_records(shots, bit_packed=True)
        wanted = twin_rows(circuit, n, q, source.key, 0, shots)
        packed = np.empty((shots, (width + 7) // 8), dtype=np.uint8)
        compute((0, shots), (packed,))
        assert np.array_equal(np.unpackbits(packed, axis=1, count=width, bitorder="little"), wanted)


@pytest.mark.parametrize("q", (2, 3, 257))
def test_the_switch_decides_for_dense_circuits_only(q, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(_streams, "EVENTS", True)
    taken = []
    made = _frame_forward.frame_sampler
    monkeypatch.setattr(_frame_forward, "frame_sampler", lambda *args, **kwargs: taken.append(made(*args, **kwargs)) or taken[-1])
    dense, sparse = ladder_circuit(q, 300, 5), random_circuit(q, 1, n=4, length=30)
    refused = records.is_refused
    for on in (False, True):
        monkeypatch.setattr(_streams, "FRAMES", on)
        for circuit, wanted in ((sparse, 0), (dense, int(on))):
            taken.clear()
            program = Program(circuit)
            for _ in range(2):
                program.sample_measurements(5)
            assert refused(program, program.circuits, program.circuits[0].num_qudits, q) is (circuit is dense)
            assert len(taken) == 2 * wanted
            assert all(one is not None for one in taken)


@pytest.mark.skipif(not NATIVE, reason="checks an argument of the extension")
def test_a_wrong_reference_is_refused():
    circuit = random_circuit(5, 1, n=3, length=30)
    program = Program(circuit)
    source, _, (width,) = program._event_records(4)
    if not source.plan.of_core:
        pytest.skip("the plan has no object of a circuit")
    out = np.empty((4, width), dtype=np.int64)
    for wrong in (np.zeros(width + 1, dtype=np.int64), np.full(width, 5, np.int64), np.full(width, -1, np.int64)):
        with pytest.raises(ValueError, match="a value below q"):
            source.plan.native.sample_object(*source.key, 0, 4, out, None, False, 8, source.isa, wrong)


def quiet_tail_circuit(q, seed, loops):
    """Gates of every kind, then a tail in which nothing reads a Z part: no H and no M_X, but gates, noise, resets and loops."""
    rng = random.Random(seed)
    n = 6
    circuit = random_circuit(q, seed, n=n, length=40 if seed % 4 else 0)
    if seed % 3 == 0:       # the last H is in a loop
        body = Circuit(n, q)
        body.add_gate("CNOT", 0, 1)
        body.add_gate("H", 1)
        body.add_gate("M", 1)
        circuit = circuit + body * 3
    tail = Circuit(n, q)
    for _ in range(40):
        name = rng.choice(("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP", "P", "P_INV", "X", "Z", "M", "RESET", "N1", "MR"))
        a, b = rng.sample(range(n), 2)
        if name == "MR":
            tail.add_gate("M", a)
            tail.add_gate("RESET", a)
        elif name == "N1":
            tail.add_gate("N1", a, noise_channel="d", prob=.2)
        elif name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
            tail.add_gate(name, a, b)
        else:
            tail.add_gate(name, a)
    tail.add_gates("M", list(range(n)))
    for a in range(n):
        tail.add_gate("DETECTOR", expr=f"rec[{a - n}] + rec[{-1 - a}]")
    return circuit + (tail * 3 if loops else tail)


@pytest.mark.skipif(not NATIVE, reason="compares the extension with the numba twin")
@pytest.mark.parametrize("q", PRIMES)
def test_gates_after_the_last_read_of_a_z_part(q, monkeypatch):
    """The extension leaves the Z parts out there, and the numba twin does not."""
    from sdim import _circuit_core

    monkeypatch.setattr(_frame_forward, "_first_row", lambda *args: None)
    objects = set()
    for seed in range(8):
        for loops in (False, True):
            circuit, again = (quiet_tail_circuit(q, seed, loops) for _ in range(2))
            n = circuit.num_qudits
            for detectors in (False, True):
                made = _circuit_core.object_plan(circuit, n, detectors, True)
                twin = _frame_forward.plan_of([again], n, q, records=not detectors, use_native=False)
                if made is None:
                    continue
                objects.add((loops, detectors))
                plan = made[1]
                for isa in ISAS:
                    rows = []
                    for one in (plan, twin):
                        source = _frame_forward.ForwardShots(one, 11, 300, isa=isa if one is plan else None)
                        det, obs = (np.empty((300, width), dtype=np.int64) for width in one.widths)
                        source.fill((0, 300), (det, obs), False)
                        rows.append(det)
                    assert np.array_equal(*rows), (seed, loops, detectors, isa)
                    assert rows[0].any()
    assert len(objects) == 4
