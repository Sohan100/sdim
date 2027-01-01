"""Program.sample_measurements with sdim._streams.EVENTS: the law of whole records, the rows of the plain Python reference, and
what a call leaves behind."""

import copy
import math
import pickle
import random
import signal
import time
from itertools import product

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _form_shots, _frame_forward, _streams
from sdim import _measurement_records as records
from sdim._frame_forward import _NAMES
from sdim.tableau.tableau_prime import ExtendedTableau

from ._record_reference import Records, one_shot
from ._statevector import record_law
from ._timing import cpu_clock, time_budget
from .test_frame_draws import LARGE, random_circuit
from .test_frame_forward import surface_like

NATIVE = _backend._native() is not None
ISAS = _backend.native_supported_isas() if NATIVE else (None,)
PRIMES = (2, 3, 5, 7, 257, 65537, LARGE)


@pytest.fixture(autouse=True)
def record_fills(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)


def seeded(seed):
    """Seeds both generators and returns the number that a call draws from NumPy's."""
    np.random.seed(seed)
    random.seed(seed)
    number = int(np.random.randint(0, 2 ** 64, dtype=np.uint64))
    np.random.seed(seed)
    return number


def small_circuit(q, seed):
    """
    Few qudits with measurements and resets between the gates, for exact laws. Returns it with a twin that measures right
    before each reset, whose M and M_X outcomes are the columns of `sample_measurements`.
    """
    rng = random.Random(seed)
    n = 3 if q == 2 else 2
    pair = Circuit(n, q), Circuit(n, q)
    noise = [("N1", {"noise_channel": c, "prob": 0.3}) for c in "dfp"]
    measured = {2: 7, 3: 5, 5: 4}[q] - n
    left = {2: 3, 3: 2, 5: 1}[q]

    def add(gate, *qudits, **params):
        for circuit in pair:
            circuit.add_gate(gate, *qudits, **params)

    for a in range(n):
        if rng.random() < 0.7:
            add("H", a)
    for step in range(14):
        a, b = rng.sample(range(n), 2)
        kind = rng.random()
        if kind < 0.3:
            add(rng.choice(("H", "H_INV", "P", "P_INV", "X", "Z")), a)
        elif kind < 0.6:
            add(rng.choice(("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")), a, b)
        elif kind < 0.65 and q > 2:
            add("MUL", a, a=2)
        elif kind < 0.8 and left:
            left -= 1
            gate, params = rng.choice(noise)
            add(gate, a, **params)
        elif measured:
            measured -= 1
            gate = rng.choice(("M", "M_X", "RESET", "RESET"))
            if gate == "RESET":
                pair[1].add_gate("M", a)
            add(gate, a)
    for a in range(n):
        add("M", a)
    return pair


def chi_squared(counts, expected):
    """The chi squared of counts and its degrees of freedom, with rare cells joined."""
    order = np.argsort(expected)
    counts, expected = counts[order], expected[order]
    rare = int(np.searchsorted(np.cumsum(expected), 10))
    if rare:
        counts = np.append(counts[rare:], counts[:rare].sum())
        expected = np.append(expected[rare:], expected[:rare].sum())
    good = expected > 0
    return float(((counts[good] - expected[good]) ** 2 / expected[good]).sum()), int(good.sum()) - 1


def assert_close(total, freedom, where=""):
    """Within five standard deviations of a chi squared law, by the cube root of Wilson and Hilferty."""
    if freedom:
        s = 2 / (9 * freedom)
        assert ((total / freedom) ** (1 / 3) - 1 + s) / math.sqrt(s) < 5, (total, freedom, where)


@pytest.mark.parametrize("q", (2, 3, 5))
def test_whole_records_have_the_exact_law(q):
    shots, total, freedom = 100_000, 0.0, 0
    for seed in range(30):
        circuit, twin = small_circuit(q, seed)
        law = record_law(twin)
        seeded(1000 + seed)
        program = Program(circuit)
        rows = program.sample_measurements(shots)
        assert program._record_plan is not None
        place = {record: i for i, record in enumerate(law)}
        found, counts = np.unique(rows, axis=0, return_counts=True)
        # Every record that comes up is possible.
        at = [place[tuple(row)] for row in found.tolist()]
        full = np.zeros(len(law))
        full[at] = counts
        one, own = chi_squared(full, shots * np.array(list(law.values())))
        assert_close(one, own, seed)
        total, freedom = total + one, freedom + own
    assert freedom > 200
    assert_close(total, freedom)


@pytest.mark.parametrize("q", (2, 3, 5))
def test_records_have_the_law_of_the_other_sampler(q, monkeypatch):
    """Single records, all pairs, and the distances of whole rows, on circuits that are too large for the exact law."""
    shots = 40_000
    for circuit in (random_circuit(q, 1, n=5, length=60), surface_like(q, 5, 3, 0.03)):
        seeded(5)
        rows = Program(circuit).sample_measurements(shots)
        monkeypatch.setattr(_streams, "EVENTS", False)
        seeded(6)
        other = Program(circuit).sample_measurements(shots)
        monkeypatch.setattr(_streams, "EVENTS", True)
        n = rows.shape[1]

        def compare(a, b, where):
            a, b = (np.bincount(v, minlength=q * q).astype(float) for v in (a, b))
            both = a + b
            keep = both > 20
            assert_close(float(((a - b)[keep] ** 2 / both[keep]).sum()), max(int(keep.sum()) - 1, 1), where)

        for i in range(n):
            compare(rows[:, i], other[:, i], i)
            for j in range(i):
                compare(q * rows[:, i] + rows[:, j], q * other[:, i] + other[:, j], (i, j))
        # Two halves of the rows against each other, by the number of equal records.
        half = shots // 2
        same, twin = ((r[:half] == r[half:]).sum(axis=1) for r in (rows, other))
        a, b = (np.bincount(v, minlength=n + 1).astype(float) for v in (same, twin))
        keep = a + b > 20
        assert_close(float(((a - b)[keep] ** 2 / (a + b)[keep]).sum()), int(keep.sum()) - 1, "rows")


@pytest.mark.parametrize("q", PRIMES)
def test_rows_are_those_of_the_reference(q):
    for seed in range(8):
        circuit = random_circuit(q, seed)
        reference = Records(circuit)
        assert reference.deterministic == [r in reference.relations for r in range(reference.n)]
        number = seeded(seed)
        rows = Program(circuit).sample_measurements(200)
        assert rows.tolist() == reference.rows(number, 0, 200)


@pytest.mark.parametrize("q", (2, 3, 257, LARGE))
def test_rows_of_rounds_are_those_of_the_reference(q):
    circuit = surface_like(q, 6, 4)
    number = seeded(3)
    assert Program(circuit).sample_measurements(130).tolist() == Records(circuit).rows(number, 0, 130)


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("noisy", (True, False))
def test_every_kernel_type_and_size_gives_the_same_rows(q, noisy):
    circuit = surface_like(q, 7, 5) if noisy else quiet_circuit(q, 70, 150)
    plan = records.plan_of([circuit], circuit.num_qudits, q)
    assert plan.noisy == noisy
    key = (12345, 0x9E3779B97F4A7C15)
    expected = np.empty((2100, plan.records), dtype=np.int64)
    plan.fill(key, 0, expected, False)
    for use_native in (True, False) if NATIVE else (False,):
        own = records.plan_of([circuit], circuit.num_qudits, q, use_native=use_native)
        assert own.random.tolist() == plan.random.tolist()
        for isa, table in product(ISAS if use_native else (None,), (False, True)[:1 + noisy]):
            if table and not own.from_table:
                own.expect(2100)
                assert own.from_table
            for first, count in ((0, 1), (64, 1), (0, 2), (0, 3), (64, 5), (0, 7), (64, 8), (0, 9), (128, 64), (0, 65),
                                 (512, 512), (1024, 700), (0, 2100)):
                for dtype in (np.uint8, np.uint16, np.uint32, np.int64):
                    if np.iinfo(dtype).max < q - 1 or (dtype != np.int64 and count > 700):
                        continue
                    out = np.full((count, plan.records), 77 % q, dtype=dtype)
                    own.fill(key, first, out, False, count == 700, isa)
                    assert (out == expected[first:first + count]).all(), (use_native, isa, first, count, dtype)
                    if count in (65, 512):
                        # Around the caches, into rows that begin at any value.
                        room = np.full(out.size + 3, 77 % q, dtype=dtype)
                        own.fill(key, first, room[3:].reshape(out.shape), False, True, isa)
                        assert (room[3:].reshape(out.shape) == out).all(), (use_native, isa, first, count, dtype)
                        assert (room[:3] == 77 % q).all()
                if q == 2:
                    out = np.full((count, (plan.records + 7) // 8), 255, dtype=np.uint8)
                    own.fill(key, first, out, True, False, isa)
                    bits = expected[first:first + count].astype(np.uint8)
                    assert (out == np.packbits(bits, axis=1, bitorder="little")).all()


def quiet_circuit(q, n, gates, seed=4):
    rng = random.Random(seed)
    circuit = Circuit(n, q)
    circuit.add_gates("H", list(range(0, n, 2)))
    for _ in range(gates):
        a, b = rng.sample(range(n), 2)
        circuit.add_gate(rng.choice(("CNOT", "CZ")), a, b)
        circuit.add_gate(rng.choice(("H", "P", "X")), a)
        if rng.random() < 0.3:
            circuit.add_gate(rng.choice(("M", "M_X", "RESET")), b)
    for _ in range(2):
        circuit.add_gates("M", list(range(n)))
    return circuit


@pytest.mark.parametrize("q", (2, 3, LARGE))
def test_rows_do_not_depend_on_chunks_threads_or_earlier_calls(q, monkeypatch):
    from sdim import _lazy_jit

    circuit = surface_like(q, 9, 6)
    seeded(8)
    program = Program(circuit)
    whole = program.sample_measurements(5000)
    seeded(8)
    assert (program.sample_measurements(5000) == whole).all()
    for shots in (1, 63, 512, 513, 2048):
        for chunk in (None, 5000):
            seeded(8)
            assert (program.sample_measurements(shots, chunk_size=chunk) == whole[:shots]).all()
    for chunk in (1, 100, 777, 4096):
        seeded(8)
        assert (np.concatenate(list(program.iter_measurements(5000, chunk_size=chunk))) == whole).all()
    monkeypatch.setattr(records.frame, "_THREAD_NS", 1)
    for threads in (1, 2, 3, 7):
        monkeypatch.setattr(_lazy_jit, "thread_count", lambda threads=threads: threads)
        seeded(8)
        assert (program.sample_measurements(5000) == whole).all()


@pytest.mark.skipif(not NATIVE, reason="the search in C++ finds the constants")
@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("shots", (1, 100))
def test_the_table_of_the_noise_comes_after_a_few_calls(q, shots, monkeypatch):
    made = []
    make_table = _frame_forward.ForwardPlan.make_table
    monkeypatch.setattr(_frame_forward.ForwardPlan, "make_table", lambda self, *a: made.append(call) or make_table(self, *a))
    circuit = surface_like(q, 5, 3)
    program = Program(circuit)
    seeded(4)
    rows = []
    for call in range(1, 9):
        rows.append(program.sample_measurements(shots))
    assert made == [records._TABLE_CALLS]
    # The rows are those of new programs, which never get that far.
    seeded(4)
    for own in rows:
        np.testing.assert_array_equal(Program(circuit).sample_measurements(shots), own)
    assert made == [records._TABLE_CALLS]


@pytest.mark.parametrize("q", PRIMES)
def test_constants_are_those_of_the_tableau(q):
    """The constants that the search takes from phases, against a shot on the tableau, which also has the same random outcomes."""
    found, long = [], 0
    for seed in range(180):
        circuit = random_circuit(q, seed) if seed % 3 else quiet_circuit(q, 6 + seed % 40, 30 + seed, seed)
        plan = records.plan_of([circuit], circuit.num_qudits, q)
        ends, rows, factors, constants = plan.relations
        assert (constants == records._shot_constants([circuit], None, q, (ends, rows, factors))).all(), seed
        found += constants.tolist()
        long += int((np.diff(ends) > 3).sum())
    assert sum(map(bool, found)) > 200 and long > 100


@pytest.mark.skipif(not NATIVE, reason="the search in C++ finds the constants")
@pytest.mark.parametrize("q", (2, 3, 7))
def test_constants_of_many_small_blocks_are_those_of_the_tableau(q):
    """As in a code, each product reaches few of the qudits. The search keeps such products as lists at q = 2."""
    signs = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        # Or a few larger blocks and qudits without a gate, where one block has several relations that mix many sums.
        blocks, most, gates = (70, 5, 3000) if seed < 12 else (3, 14, 1500)
        starts = np.append(0, np.cumsum(rng.integers(most // 2, most + 1, blocks)))
        circuit = Circuit(int(starts[-1]) + 600 * (seed >= 12), q)
        for _ in range(gates):
            block = int(rng.integers(blocks))
            size = int(starts[block + 1] - starts[block])
            a = int(rng.integers(size))
            gate = ("H", "P", "X", "Z", "CNOT", "CZ", "CNOT", "M", "M_X", "RESET")[rng.integers(10)]
            two = [int(starts[block] + (a + rng.integers(1, size)) % size)] if gate in ("CNOT", "CZ") and size > 1 else []
            if two or gate not in ("CNOT", "CZ"):
                circuit.add_gate(gate, int(starts[block]) + a, *two)
        circuit.add_gates("M", list(range(circuit.num_qudits)))
        ends, rows, factors, constants = records.plan_of([circuit], circuit.num_qudits, q).relations
        assert (constants == records._shot_constants([circuit], None, q, (ends, rows, factors))).all(), seed
        signs += int((constants[np.diff(ends) > 2] > 0).sum())
    assert signs > 100


def forward():
    """A FrameForward with two gates on three qutrits that have been read, and two records."""
    circuit = Circuit(3, 3)
    circuit.add_gate("CNOT", 0, 2)
    circuit.add_gate("MUL", 1, a=2)
    circuit.add_gates("M", [1, 2])
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    made, kinds = records._read_store(_backend._native(), circuit, 3, 3)
    assert kinds is None
    return made


def columns(*parts):
    return [np.array(part, dtype=np.int64) for part in parts]


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
def test_the_forward_sampler_gives_its_gates_and_takes_relations():
    made = forward()
    assert made.gate_rows().tolist() == [9, 0, 2, 22, 1, 0, 14, 1, 0, 14, 2, 0]
    assert made.widths() == (1, 0)
    made.take_relations(*columns([0, 1, 3, 3], [1, 0, 1], [2, 1, 1]))
    assert made.widths() == (3, 0)
    made.take_relations(*columns([0], [], []))
    assert made.widths() == (0, 0)


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
@pytest.mark.parametrize("wrong", (
    ([], [], []),                       # no ends
    ([1, 2], [0, 1], [1, 1]),           # does not start at 0
    ([0, 2, 1, 2], [0, 1], [1, 1]),     # not in order
    ([0, 3], [0, 1], [1, 1]),           # past the rows
    ([0, 1], [0, 1], [1, 1]),           # rows left over
    ([0, 2], [0, 2], [1, 1]),           # no such record
    ([0, 2], [-1, 1], [1, 1]),
    ([0, 2], [0, 1], [1, 3]),           # a factor that is not reduced
    ([0, 2], [0, 1], [-1, 1]),
    ([0, 2], [0, 1], [1]),              # lengths that differ
))
def test_wrong_relations_are_refused(wrong):
    made = forward()
    with pytest.raises(ValueError, match="relations"):
        made.take_relations(*columns(*wrong))
    assert made.widths() == (1, 0)


def dense_circuit(q, n, *parts, seed=6):
    """For each part, 12 n random gates of its kinds with measurements between them, and then a measurement of every qudit."""
    rng = random.Random(seed)
    circuit = Circuit(n, q)
    for kinds, chance in parts:
        for _ in range(12 * n):
            a, b = rng.sample(range(n), 2)
            gate = rng.choice(kinds)
            circuit.add_gate(gate, a, *(b,) * (gate == "CNOT"))
            if rng.random() < chance:
                circuit.add_gate(rng.choice(("M", "M_X", "RESET")), b)
        circuit.add_gates("M", list(range(n)))
    return circuit


MIXING, ADDING = ("H", "P", "CNOT"), ("X", "CNOT")


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("gates, measured", ((MIXING, 0.0), (MIXING, 0.5), (ADDING, 0.02)))
def test_dense_circuits(q, gates, measured):
    """The sums of the search get long, and the one in C++ keeps them as rows."""
    n = 130
    circuit = dense_circuit(q, n, (MIXING, 0.0), (gates, measured))
    plan = records.plan_of([circuit], n, q)
    ends, rows, factors, constants = plan.relations
    # The tableau has the same random outcomes, and the same constants.
    assert (constants == records._shot_constants([circuit], None, q, (ends, rows, factors))).all()
    if "X" in gates:
        assert (np.diff(ends) > n // 3).sum() > n // 3 and constants.any()
    if NATIVE:
        twin = records.plan_of([circuit], n, q, use_native=False)
        made = [np.empty((200, plan.records), dtype=np.int64) for _ in range(2)]
        for own, out in zip((plan, twin), made):
            own.fill((12345, 0x9E3779B97F4A7C15), 0, out, False)
        assert (made[0] == made[1]).all()


def searches(circuit, q):
    """The relations of the numba search, and before them those of the one in C++ if there is one. None for a circuit left out."""
    plans = [records.plan_of([circuit], circuit.num_qudits, q, use_native=own) for own in ((True, False) if NATIVE else (False,))]
    return [plan and plan.relations for plan in plans]


@pytest.mark.skipif(not NATIVE, reason="there is one search only")
@pytest.mark.parametrize("q", PRIMES)
def test_both_searches_find_the_same_relations(q):
    circuits = [surface_like(q, 7, 30), surface_like(q, 5, 4)]
    circuits += [quiet_circuit(q, 6 + seed, 40 + 9 * seed, seed) for seed in range(25)]
    circuits += [random_circuit(q, seed) for seed in range(25)]
    for circuit in circuits:
        one, other = searches(circuit, q)
        for column, twin in zip(one, other):
            assert np.array_equal(column, twin)


def parity_circuit(n, q, helpers=False):
    """
    The last outcome of each of n qudits is a sum of the others' outcomes before. With helpers it is random instead, and only
    the search meets the long sums.
    """
    circuit = Circuit(2 * n + 1 if helpers else n + 1, q)
    if helpers:
        circuit.add_gates("M", list(range(n + 1, 2 * n + 1)))
    circuit.add_gates("M", list(range(n + 1)))
    for a in range(n):
        circuit.add_gate("CNOT", a, n)
    for a in range(n):
        circuit.add_gate("CNOT", n, a)
    for a in range(n if helpers else 0):
        circuit.add_gate("H", n + 1 + a)
        circuit.add_gate("CNOT", n + 1 + a, a)
    circuit.add_gates("M", list(range(n)))
    return circuit


@pytest.mark.parametrize("q", (2, 3, LARGE))
def test_the_limit_on_terms_is_exact(q, monkeypatch):
    """With and without the extension, a circuit is left out from the same number of terms on. Only relations count."""
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ((LARGE, None),))
    usual = records._MOST_TERMS
    long, helped = parity_circuit(90, q), parity_circuit(90, q, helpers=True)
    for circuit in (long, helped, quiet_circuit(q, 20, 200), surface_like(q, 7, 9)):
        terms = len(searches(circuit, q)[0][1])
        count = sum(14 <= operation.gate_id <= 16 for operation in circuit.operations)
        for each in (0, 1):
            for spare in (0, 1, -1):
                monkeypatch.setattr(records, "_MOST_TERMS", (terms - each * count + spare, each))
                if terms - each * count + spare >= 0:
                    assert [found is not None for found in searches(circuit, q)] == [spare >= 0] * (1 + NATIVE)
        monkeypatch.setattr(records, "_MOST_TERMS", usual)
    assert len(searches(long, q)[0][1]) > 90 ** 2 // 2 > len(searches(helped, q)[0][1])


def test_the_limit_on_terms_depends_on_the_dimension():
    """At most 2**16 terms and 8 a record at q = 2, and else 3 a record and some for each gate, which leaves out dense circuits."""
    limits = [records.most_terms(q, 1000, 100, *records._MOST_TERMS) for q in (2, 3, 5, 31, 37, 257, 263, 65537, LARGE)]
    assert limits == [(1 << 16) + 800] + [3300] * 3 + [1300] * 2 + [300] * 3


def spare_circuit(q, spare):
    """A noisy circuit with relations of 1,744 terms for 62 records, and `spare` gates or records of one more qudit."""
    circuit = Circuit(42, q)
    circuit.add_gates("H", list(range(0, 41, 2)))
    for part in parity_circuit(40, q).operations:
        circuit.add_gate(_NAMES[part.gate_id], part.qudit_index, part.target_index)
    circuit.add_gate("N1", 0, noise_channel="d", prob=0.2)
    circuit.add_gates("M" if q > 257 else "H", [41] * spare)
    circuit.add_gates("M", [0, 40])
    return circuit


# The fewest spare gates or records with which the circuit takes the relations. They are stored, since the rows for a seed
# depend on the way that a circuit takes. They may not change after a release.
BORDERS = {3: 315, 5: 315, 31: 315, 37: 1311, 257: 1311, 263: 1494, 65537: 1494, LARGE: 1494,
           4: 315, 6: 315, 36: 1311, 258: 1494, 32772: 1494, 2147483646: 1494}


@pytest.mark.parametrize("frames", (False, True))
@pytest.mark.parametrize("q", BORDERS)
def test_the_way_of_a_circuit_near_the_limit_is_stored(q, frames, monkeypatch):
    monkeypatch.setattr(_streams, "FRAMES", frames)
    taken, made = [], _frame_forward.frame_sampler
    monkeypatch.setattr(_frame_forward, "frame_sampler", lambda *args, **kwargs: taken.append(made(*args, **kwargs)) or taken[-1])
    for spare in (BORDERS[q] - 1, BORDERS[q]):
        circuit = spare_circuit(q, spare)
        for use_native in (True, False) if NATIVE else (False,):
            found = records.plan_of([circuit], 42, q, use_native=use_native, tell=True)
            assert (found is records.STOPPED) == (spare < BORDERS[q]), (spare, use_native)
        rows = []
        for events in (True, False):
            taken.clear()
            monkeypatch.setattr(_streams, "EVENTS", events)
            monkeypatch.setattr(_streams, "COMPOSITE", True)     # one fixed reference shot in both
            random.seed(5)
            np.random.seed(5)
            rows.append(Program(circuit).sample_measurements(40))
            if events and frames:
                assert len(taken) == (spare < BORDERS[q])
        # The rows are those of the sampler with a reference shot, or of the relations or the frames.
        assert np.array_equal(*rows) == (spare < BORDERS[q] and not frames)


@pytest.mark.parametrize("q", BORDERS)
@pytest.mark.parametrize("dense", (False, True))
@pytest.mark.parametrize("text", (None, "rec[0]) + (rec[-1]"))      # the second is a detector that only its function evaluates
def test_simulate_has_the_rows_of_the_array_calls_on_both_sides_of_the_limit(q, dense, text):
    circuit = spare_circuit(q, 0 if dense else BORDERS[q])
    if text:
        circuit.add_gate("DETECTOR", expr=text)
    for shots in (1, 30):
        seeded(5)
        rows = Program(circuit).sample_measurements(shots)
        seeded(5)
        found, seen = Program(circuit).simulate(shots=shots + 1)[0], [0] * 42
        columns = []
        for op in circuit.operations:
            if op.gate_name == "M":
                columns.append([shot.measurement_value for shot in found[op.qudit_index][seen[op.qudit_index]][1:]])
                seen[op.qudit_index] += 1
        assert np.array_equal(np.array(columns).T, rows)


@pytest.mark.parametrize("q, n", ((65538, 16), (65537, 24), (36, 100), (257, 100), (5, 200)))
def test_simulate_has_records_and_detectors_of_the_same_shots(q, n):
    """Also where the records keep the sampler with a reference shot, and `sample_detectors` draws other shots."""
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
    seeded(3)
    program = Program(circuit)
    rows = program.sample_measurements(20)
    assert records.is_refused(program, program.circuits, n, q)
    seeded(3)
    measured, (detectors, _) = Program(circuit).simulate(shots=21, raw_detector_output=True)
    own = np.array([[[shot.measurement_value for shot in one[1:]] for one in rounds] for rounds in measured])
    first, second = own[:, 0].T, own[:, 1].T
    assert np.array_equal(np.concatenate((first, second), axis=1), rows)
    assert np.any(detectors) and np.array_equal((second - first) % q, np.transpose(detectors))


@pytest.mark.parametrize("noisy", (True, False))
def test_dense_circuits_at_large_q_keep_the_default_sampler(noisy):
    """A random encoder over 100 qudits has about 1,900 terms, which q = 5 takes and a larger q leaves out. A code has few."""
    for q, dense in ((5, True), (31, True), (127, False), (257, False), (LARGE, False)):
        rng, circuit = np.random.default_rng(1), Circuit(100, q)
        circuit.add_gates("H", list(range(0, 100, 2)))
        for _ in range(10):
            order = rng.permutation(100).tolist()
            for a, b in zip(order[::2], order[1::2]):
                circuit.add_gate("CNOT", a, b)
            for a in range(100 if noisy else 0):
                circuit.add_gate("N1", a, noise_channel="d", prob=0.001)
        circuit.add_gates("M", list(range(100)))
        for use_native in (True, False) if NATIVE else (False,):
            assert (records.plan_of([circuit], 100, q, use_native=use_native) is not None) == dense, (q, use_native)
            assert records.plan_of([surface_like(q, 7, 9)], surface_like(q, 7, 9).num_qudits, q, use_native=use_native)


@pytest.mark.skipif(not NATIVE, reason="there is one search only")
@pytest.mark.parametrize("q", (2, 3, 5, LARGE))
def test_both_searches_leave_out_the_same_circuits(q, monkeypatch):
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ((LARGE, None),))
    left = []
    for seed in range(12):
        n = (20, 40, 80)[seed % 3]
        circuit = dense_circuit(q, n, (MIXING, 0.0), ((MIXING, ADDING)[seed % 2], (0.0, 0.02, 0.1, 0.5)[seed % 4]), seed=seed)
        for most in (100, 500, 1000, 2000, 4000, 8000):
            monkeypatch.setattr(records, "_MOST_TERMS", (most, 0))
            one, other = searches(circuit, q)
            assert (one is None) == (other is None), (seed, most)
            left.append(one is None)
    assert 10 < sum(left) < len(left) - 10


def layered_circuit(q, n, layers, start=2, seed=1):
    """H on every second qudit, or with start=10 on nine of ten and with 1 on all, layers of CNOT gates on random pairs and a measurement of all."""
    rng = random.Random(seed)
    circuit = Circuit(n, q)
    circuit.add_gates("H", [a for a in range(n) if (a % 10 if start == 10 else a % start == 0)])
    for _ in range(layers):
        order = rng.sample(range(n), n)
        for a, b in zip(order[::2], order[1::2]):
            circuit.add_gate("CNOT", a, b)
    circuit.add_gates("M", list(range(n)))
    return circuit


@pytest.mark.parametrize("q", (2, 3, 5, 257, 65537))
def test_a_full_last_step_is_left_out(q):
    """Only where the relations would be over the limit, and both searches choose the same."""
    from sdim import _measurement_records_kernel as kernel

    left_out = 0
    for n in (100, 128, 300):
        circuits = [layered_circuit(q, n, layers) for layers in (3, 5, 7, 10)]
        circuits += [layered_circuit(q, n, layers, start) for layers in (6, 10) for start in (10, 1)]
        for layers, circuit in enumerate(circuits):
            gates, factors = records._read(None, [circuit], n, q, False, False)[:2]
            terms = len(kernel.record_relations(n, q, gates, factors, 1 << 40, 1 << 40)[1])
            usual = records.most_terms(q, len(gates) // 3, n, *records._MOST_TERMS)
            for most in (usual, 9 * n):
                search = kernel._Search(n, q, 1 << 40)
                found = kernel._relations(search, gates, factors, most)
                left_out += search.full
                assert (found is None) is (terms > most), (n, layers, most, terms)
                if NATIVE:
                    native = _backend._native().record_relations(n, q, gates, factors, most, 1 << 40)
                    assert (native is None) is (found is None)
                    assert found is None or all(map(np.array_equal, native[:3], found))
    assert left_out >= (1 if q == 2 else 2)


def ladder_circuit(q, n, rounds, noise=0.01):
    """CNOTs down all qudits and a measurement of each, where a record depends on most of those before it."""
    circuit = Circuit(n, q)
    for _ in range(rounds):
        for a in range(n - 1):
            circuit.add_gate("CNOT", a, a + 1)
        for a in range(n if noise else 0):
            circuit.add_gate("N1", a, noise_channel="d", prob=noise)
        circuit.add_gates("H", list(range(0, n, 3)))
        circuit.add_gates("M", list(range(n)))
    return circuit


@pytest.mark.skipif(not NATIVE, reason="there is one search only")
@pytest.mark.parametrize("q", (2, 3, 5, 257, LARGE))
def test_long_sums_give_the_same_relations_and_the_same_stop(q, monkeypatch):
    """The sums of a ladder grow by a record for each measurement, and are finished many at a time."""
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ((LARGE, None),))
    circuit = ladder_circuit(q, 90, 4)
    one, other = searches(circuit, q)
    assert all(map(np.array_equal, one[:3], other[:3]))
    terms = len(one[1])
    assert terms > 4 * 360
    for most in (0, 1, 50, 1000, terms // 2, terms - 1, terms):
        monkeypatch.setattr(records, "_MOST_TERMS", (most, 0))
        assert [found is None for found in searches(circuit, q)] == [most < terms] * 2


def count_core_plans(monkeypatch, found: list) -> None:
    """Appends to `found` for each plan, or search that stops, from the object of a circuit or from its store."""
    for name in "_core_plan", "_store_plan":
        def counted(*args, plan=getattr(records, name)):
            made = plan(*args)
            if made is not None:
                found.append(1)
            return made
        monkeypatch.setattr(records, name, counted)


@pytest.mark.parametrize("q", (2, 3, 5, LARGE))
@pytest.mark.parametrize("kind", ("store", "table", "list", "start"))
def test_a_stopped_search_is_not_repeated(q, kind, monkeypatch):
    """A program keeps that the relations of its circuit are too long, until the circuit changes."""
    from sdim.pauli_channel import canonical_pauli_probs

    searched = []
    search = records._relations
    monkeypatch.setattr(records, "_relations", lambda *args: searched.append(1) or search(*args))
    count_core_plans(monkeypatch, searched)
    monkeypatch.setattr(records, "_MOST_TERMS", (100, 0))
    monkeypatch.setattr(_form_shots, "form_plan", lambda *args, **kwargs: None)

    def made():
        circuit = parity_circuit(20, q)
        if kind == "table":
            circuit.add_gate("N1", 0, pauli_probs=canonical_pauli_probs({"X": 0.1}, q, 1))
        else:
            for i in range(4):      # today's sampler asks for the params of each
                circuit.add_gate("N1", 0, noise_channel="d", prob=0.1 + 0.01 * i)
        circuit.add_gate("M", 0)
        if kind == "list":
            circuit.operations
        program = Program(circuit)
        return circuit, copy.deepcopy(program) if kind == "start" else program

    circuit, program = made()
    for shots in (1, 1, 3, 1, 300, 2):
        seeded(shots)
        rows = program.sample_measurements(shots)
        assert len(searched) == 1
        fresh = made()[1]
        seeded(shots)
        assert np.array_equal(rows, fresh.sample_measurements(shots))
        del searched[1:]
    # A circuit that has changed is searched again, once.
    circuit = program.circuits[0]
    circuit.add_gate("M", 1)
    for shots in (1, 1, 300):
        assert program.sample_measurements(shots).shape == (shots, 43)
        assert len(searched) == 2
    # With a limit that serves the circuit, the change gives it a plan.
    monkeypatch.setattr(records, "_MOST_TERMS", (1 << 22, 0))
    circuit.add_gate("M", 2)
    assert program.sample_measurements(5).shape == (5, 44)
    assert len(searched) == 3



@pytest.mark.parametrize("q", (2, 3, 5, 257))
@pytest.mark.parametrize("probe, noise", ((True, True), (True, False), (False, True)))
@pytest.mark.parametrize("frames", (False, True))
def test_a_circuit_with_long_relations_keeps_the_other_sampler(q, probe, noise, frames, tmp_path, monkeypatch):
    """
    Each call gives the rows of the frames, or without FRAMES of the sampler with a reference shot, whatever was called before
    and wherever the circuit is from. The probe says so from the last records, and without it the search does.
    """
    monkeypatch.setattr(_streams, "FRAMES", frames)
    from sdim.circuit_io import read_circuit, write_circuit

    n, count = 300, 1500
    circuit = ladder_circuit(q, n, 5, noise)
    if not probe:
        monkeypatch.setattr(records, "_FEWEST_QUDITS", n + 1)
    write_circuit(circuit, tmp_path / "ladder.chp")
    calls = {
        "one": lambda program: program.sample_measurements(1),
        "few": lambda program: program.sample_measurements(9),
        "many": lambda program: program.sample_measurements(300, dtype=np.uint16),
        "chunks": lambda program: np.concatenate(list(program.iter_measurements(200, chunk_size=64))),
        "simulated": lambda program: np.array([[[one.measurement_value for one in shots] for shots in rounds]
                                               for rounds in program.simulate(shots=4)[0]]),
    }

    def rows(name, program):
        seeded(7)
        return calls[name](program)

    with monkeypatch.context() as patch:
        if frames:
            patch.setattr(records, "record_sampler", lambda *args, **kwargs: None)
        else:
            patch.setattr(_streams, "EVENTS", False)
        wanted = {name: rows(name, Program(circuit)) for name in calls}
    assert wanted["few"].shape == (9, count)
    if frames:      # and a longer call starts with the rows of a shorter one
        assert np.array_equal(wanted["many"][:9], wanted["few"]) and np.array_equal(wanted["few"][:1], wanted["one"])
        assert np.array_equal(wanted["chunks"], wanted["many"][:200])
    ours, read = Program(circuit), Program(read_circuit(tmp_path / "ladder.chp"))
    for name in ("few", "one", "many", "simulated", "chunks", "one", "many"):
        for program in (Program(circuit), ours, read, copy.deepcopy(ours), pickle.loads(pickle.dumps(ours))):
            assert np.array_equal(rows(name, program), wanted[name]), name
    # A search that was broken off is made again.
    step = "_tangled" if probe else "_relations"
    program, search = Program(circuit), getattr(records, step)
    with monkeypatch.context() as patch:
        def interrupted(*args):
            raise KeyboardInterrupt
        patch.setattr(records, step, interrupted)
        with pytest.raises(KeyboardInterrupt):
            program.sample_measurements(1)
    assert getattr(records, step) is search
    assert np.array_equal(rows("one", program), wanted["one"])


@pytest.mark.parametrize("q", (2, 3, 7, LARGE))
def test_the_probe_is_the_same_in_both_kernels(q):
    from sdim._measurement_records_kernel import tangled_records

    probes = ([_backend._native().tangled_records] if NATIVE else []) + [tangled_records]
    answers = set()
    for n, circuit in ((70, ladder_circuit(q, 70, 4)), (70, dense_circuit(q, 70, (MIXING, 0.05), (ADDING, 0.05))),
                       (90, dense_circuit(q, 90, (ADDING, 0.0), (MIXING, 0.3), (ADDING, 0.0)))):
        gates, factors = records._read(None, [circuit], n, q, False, False)[:2]
        for most in (0, 30, 300, 1024):
            for each in (0, 1, 5):
                for last in (0, 1, n + 20, 10 ** 6):
                    said = {bool(probe(n, q, gates, factors, most, each, last)) for probe in probes}
                    assert len(said) == 1
                    answers |= said
    assert answers == {False, True}
    if NATIVE:
        for wrong in ((n, q, gates, factors, -1, 0, 5), (n, q, gates, factors, 0, 0, -1), (n, q, gates[:-1], factors, 0, 0, 5)):
            with pytest.raises(ValueError, match="tangled_records"):
                probes[0](*wrong)


@pytest.mark.parametrize("q", (2, 3, 5))
def test_the_probe_leaves_out_ladders_only(q):
    for noise in (True, False):
        for n in (100, 300, 1000):
            assert records.is_tangled([ladder_circuit(q, n, 3, noise)], n, q, NATIVE)
    # Its fills use up the sums that they reach, so few relations are left.
    n = 130
    for parts in (((MIXING, 0.0), (MIXING, 0.0)), ((MIXING, 0.5),)):
        assert not records.is_tangled([dense_circuit(q, n, *parts)], n, q, NATIVE)
    ghz = Circuit(n, q)
    for _ in range(3):
        ghz.add_gate("H", 0)
        for a in range(n - 1):
            ghz.add_gate("CNOT", a, a + 1)
        ghz.add_gates("M", list(range(n)))
        ghz.add_gates("RESET", list(range(n)))
    memory = surface_like(q, 9, 9)
    for circuit in (ghz, memory):
        assert not records.is_tangled([circuit], circuit.num_qudits, q, NATIVE)


@pytest.mark.skipif(not NATIVE, reason="the times are those of the extension")
@pytest.mark.parametrize("q, n", ((2, 1000), (2, 2000), (3, 1000), (3, 2000), (5, 1000)))
def test_the_search_of_a_ladder_costs_little(q, n, monkeypatch):
    """The search stops soon and only once. It would take 0.2 s to its end at 1,000 qudits and more than 1 s at 2,000."""
    circuit = ladder_circuit(q, n, 10)

    def times():
        best = np.full(4, np.inf)
        for _ in range(3):
            program, taken = Program(circuit.copy()), []
            for _ in range(4):
                start = cpu_clock()
                program.sample_measurements(1)
                taken.append(cpu_clock() - start)
            best = np.minimum(best, taken)
        return best

    ours = times()
    monkeypatch.setattr(_streams, "EVENTS", False)
    other = times()
    assert ours[0] < 4 * other[0] + time_budget(0.03)
    assert ours[1:].sum() < 2 * other[1:].sum() + time_budget(0.01)



@pytest.mark.skipif(not NATIVE, reason="sdim._native is not in use")
@pytest.mark.parametrize("q", (3, 5, 127, 131, 251, 257, 32771, 65521, 65537, 2147483629))
@pytest.mark.parametrize("leave_out", (False, True))
def test_long_rows_go_through_blocks(q, leave_out):
    """Relations that read near and far records, some of them without a column. The sums here are made one after the other."""
    rng = np.random.default_rng(q)
    dtype = np.dtype(np.uint8 if q <= 128 else np.uint16 if q <= 1 << 15 else np.uint32)
    size = 1024 // dtype.itemsize       # the columns of a block
    for count in (5 * size, 5 * size + 1, 6 * size - 1):
        fixed = rng.random(count) < 0.7
        fixed[:3] = False
        ends, rows, coefs = [0], [], []
        for r in np.flatnonzero(fixed):
            reads = np.unique(np.concatenate((rng.integers(max(0, r - 40), r, 2), rng.integers(0, r, int(rng.integers(0, 3))))))
            rows += [*reads.tolist(), int(r)]
            coefs += [*rng.choice([1, q - 1, int(rng.integers(1, q))], len(reads)).tolist(), 1]
            ends.append(len(rows))
        ends, rows, coefs = (np.array(part, dtype=np.int64) for part in (ends, rows, coefs))
        constants = rng.integers(0, q, len(ends) - 1)
        slots, columns = None, count
        if leave_out:
            read, hidden = np.zeros(count, dtype=bool), rng.random(count) < 0.3
            lead = np.zeros(len(rows), dtype=bool)
            lead[ends[1:] - 1] = True
            read[rows[~lead]] = True
            hidden &= read | ~fixed         # a fixed record that nothing reads would go with its relation
            slots, columns = np.empty(count, dtype=np.int64), int((~hidden).sum())
            slots[~hidden] = np.arange(columns)
            kept = hidden & read
            slots[hidden] = -1
            slots[kept] = columns + np.arange(kept.sum())
        made = _backend._native().RecordRows(q, count, 8, ends, rows, coefs, constants, slots, columns)
        detectors = rng.integers(0, q, (300, len(constants))).astype(dtype)
        few = np.empty((300, columns), dtype=np.int64)
        for first in range(0, 300, 64):     # the first shots of each group, without blocks
            made.sample(5, 7, first, 8, detectors[first:first + 8], few[first:first + 8], False, "scalar", False)
        shown = np.arange(count) if slots is None else np.flatnonzero((slots >= 0) & (slots < columns))
        for isa in {"scalar", _backend.native_isa()}:
            # The sum of two values needs `dtype`. The values alone can fit in a smaller type.
            for item in {np.min_scalar_type(q - 1), dtype, np.dtype(np.uint32), np.dtype(np.int64)}:
                for stream in (False, True):
                    many = np.full((300, columns), np.iinfo(item).max, dtype=item)
                    made.sample(5, 7, 0, 300, detectors, many, False, isa, stream)
                    for first in range(0, 300, 64):
                        assert np.array_equal(many[first:first + 8], few[first:first + 8])
        if slots is None:
            values = many.astype(object)
            for i in range(0, len(constants), 97):
                terms = slice(ends[i], ends[i + 1])
                assert ((values[:, shown[rows[terms]]] * coefs[terms]).sum(axis=1) % q
                        == (constants[i] + detectors[:, i].astype(object)) % q).all()


@pytest.mark.parametrize("q", (127, 131, 251, 257, 32749, 32771, 65521, 65537))
def test_large_samples_in_the_smallest_type(q):
    """Rows that are written past the caches, in the type of dtype="auto", against those of the default type."""
    circuit = Circuit(64, q)
    for _ in range(65):
        for gate in ("H", "M"):
            circuit.add_gate(gate, list(range(64)))
    dtype = np.min_scalar_type(q - 1)
    shots = (16 << 20) // (65 * 64 * dtype.itemsize) + 1
    assert not NATIVE or _backend.streams(65 * 64 * dtype.itemsize, shots * 65 * 64 * dtype.itemsize)
    seeded(3)
    expected = Program(circuit).sample_measurements(shots)
    seeded(3)
    found = Program(circuit).sample_measurements(shots, dtype="auto")
    assert found.dtype == dtype and np.array_equal(found, expected)


@pytest.mark.parametrize("q", (2, 3, 5, 257, 65537, LARGE))
def test_a_call_at_another_dimension_changes_no_rows(q, monkeypatch):
    """The extension keeps its arrays between calls. What another dimension leaves there can be no residue here."""
    def program(d):
        circuit = Circuit(40, d)
        for _ in range(3):
            for gate in ("H", "M", "N1", "M", "RESET"):
                circuit.add_gate(gate, list(range(40)), **({"prob": 0.1, "noise_channel": "d"} if gate == "N1" else {}))
        return Program(circuit)

    def rows():
        seeded(1)
        made = program(q)
        found = [made.sample_measurements(shots) for shots in (1, 5, 130, 1000)]
        assert type(made._record_plan) is tuple
        return found

    expected = None
    for other in (q, 2, 7, 251, 65521, LARGE):
        with monkeypatch.context() as patch:
            patch.setattr(_frame_forward, "_LONG", 0)       # raw records of the forward run, which draw all fills
            for shots in (1, 5, 130, 1000):
                program(other).sample_measurements(shots)
        found = rows()
        expected = expected or found
        for one, two in zip(expected, found, strict=True):
            np.testing.assert_array_equal(one, two)


def forms_only(native, n, q, gates, factors, most, kept=None):
    return _form_shots.relations_of_gates(n, q, gates, factors, most)


@pytest.mark.parametrize("q", (2, 3, 5, LARGE))
def test_forms_give_the_rows_of_the_search(q, monkeypatch):
    """A row depends on the noise and the fills, and not on the relations. So circuits with noise can take the forms."""
    monkeypatch.setattr(records, "_core_plan", lambda *args: None)      # whose search is in C++
    monkeypatch.setattr(records, "_store_plan", lambda *args: None)
    own = records._relations
    other = 0
    for seed in range(16):
        circuit = random_circuit(q, seed) if seed % 4 else surface_like(q, 5, 2 + seed)
        n = circuit.num_qudits
        for a in range(n - 1):
            circuit.add_gate("H", a)
            circuit.add_gate("CNOT", a, a + 1)
            if q > 2:
                circuit.add_gate("MUL", a + 1, a=2 + a % (q - 2))
            circuit.add_gate("CNOT", a, a + 1)
        circuit.add_gate("N1", list(range(n)), prob=0.1, noise_channel="d")
        circuit.add_gate("M", list(range(n)))
        found = []
        for relations in (own, forms_only):
            monkeypatch.setattr(records, "_relations", relations)
            program = Program(circuit)
            seeded(seed)
            rows = [program.sample_measurements(130), program.sample_measurements(1), program.sample_measurements(70, dtype="auto")]
            rows += [program.sample_measurements(70, bit_packed=True)] if q == 2 else []
            rows += program.sample_detectors(40)
            found.append((rows, program._record_plan[1].relations))
        for one, two in zip(found[0][0], found[1][0], strict=True):
            np.testing.assert_array_equal(np.asarray(one), np.asarray(two))
        other += len(found[0][1][1]) != len(found[1][1][1]) or not np.array_equal(found[0][1][1], found[1][1][1])
    assert other > 4


@pytest.mark.parametrize("q", (2, 3, 7, LARGE))
def test_the_limit_on_clearing_is_exact(q):
    """With and without the extension, the search stops from the same number of cleared entries on."""
    from sdim._measurement_records_kernel import record_relations

    both = ([_backend._native().record_relations] if NATIVE else []) + [record_relations]
    rng, cleared = np.random.default_rng(q), 0
    for n, per in ((3, 20), (12, 60), (40, 400), (90, 1800)):
        gates = []
        for _ in range(3):
            a, b = np.array([rng.choice(n, 2, replace=False) for _ in range(per)]).T
            code = rng.choice([5, 7, 9, 11, 13], per)
            gates.append(np.stack([code, a, np.where(code >= 9, b, 0)], axis=1))
            own = rng.permutation(n)[:n // 2 + 1]
            gates.append(np.stack([rng.choice([14, 15, 16], len(own)), own, 0 * own], axis=1))
        arguments = n, q, np.concatenate(gates).astype(np.int64).reshape(-1), np.zeros(0, np.int64), 1 << 40, 1 << 28
        low, high = -1, 1 << 30        # stops at low, not at high
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if both[-1](*arguments, middle) == () else (low, middle)
        cleared += high
        for search in both:
            if high:
                assert search(*arguments, high - 1) == ()
            assert len(search(*arguments, high)) >= 3
        # Of two limits, the same one ends both searches.
        for most in (0, 5, 40, 300):
            for limit in (0, high // 4, high // 2, high - 1, high):
                ends = [search(*arguments[:4], most, arguments[5], max(limit, 0)) for search in both]
                assert len({end if end is None else len(end) > 0 for end in ends}) == 1
    assert cleared > 1000


def test_a_costly_search_leaves_the_circuit_to_the_forms(monkeypatch):
    circuit = dense_circuit(2, 60, (MIXING, 0.05), (MIXING, 0.0))
    memory = surface_like(2, 7, 9)
    taken = []
    run = _form_shots.relations_of_gates

    def count(*arguments):
        found = run(*arguments)
        taken.append(found is not None)
        return found

    monkeypatch.setattr(_form_shots, "relations_of_gates", count)
    usual = [plan and plan[0].tolist() for plan in searches(circuit, 2)]
    assert not taken
    monkeypatch.setattr(records, "_MOST_CLEARING", (0, 1))      # a memory clears less than an entry for each gate
    searches(memory, 2)
    assert not taken
    monkeypatch.setattr(records, "_MOST_CLEARING", (0, 0))
    forms = searches(circuit, 2)
    assert taken == [True] * len(forms)
    for columns in forms[1:]:
        assert all(np.array_equal(x, y) for x, y in zip(columns, forms[0], strict=True))
    # Forms that would take too much room leave it to the search again, without a limit.
    monkeypatch.setattr(_form_shots, "MOST_WORK", 0)
    assert [plan[0].tolist() for plan in searches(circuit, 2)] == usual
    assert taken == [True] * len(forms) + [False] * len(forms)


@pytest.mark.skipif(not NATIVE or not hasattr(signal, "setitimer"), reason="needs the search in C++ and a timer")
def test_signals_are_handled_during_the_search():
    n = 1000
    circuit = dense_circuit(LARGE, n, (MIXING, 0.0), (MIXING, 0.0))
    calls = []

    def count(*_):
        calls.append(None)

    def stop(*_):
        raise KeyboardInterrupt

    program = Program(circuit)
    start = time.perf_counter()
    records.plan_of([circuit], n, LARGE)
    part = (time.perf_counter() - start) / 8
    before = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, part)
        with pytest.raises(KeyboardInterrupt):
            records.plan_of([circuit], n, LARGE)
        # Signals that wait for the end of the search would make one call.
        signal.signal(signal.SIGALRM, count)
        signal.setitimer(signal.ITIMER_REAL, part, part)
        plan = records.plan_of([circuit], n, LARGE)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    assert len(calls) > 1
    seeded(3)
    rows = program.sample_measurements(2)
    seeded(3)
    assert plan is not None and (Program(circuit).sample_measurements(2) == rows).all()


def test_relations_are_short_in_a_memory():
    """A check is compared with its last outcome, and the last round of data with the checks."""
    circuit = surface_like(2, 12, 40)
    ends, rows, _, _ = records.plan_of([circuit], circuit.num_qudits, 2).relations
    assert np.diff(ends).max() <= 13
    assert np.diff(ends).mean() < 2.2


@pytest.mark.parametrize("q", (2, 3, 7))
def test_a_call_leaves_a_shot_without_noise_and_one_draw_from_each_generator(q):
    circuit = random_circuit(q, 2)
    for shots in (0, 1, 2000):
        seeded(3)
        program = Program(circuit)
        program.sample_measurements(shots)
        after = random.getstate(), np.random.get_state()[1:3]
        seeded(3)
        np.random.randint(0, 2 ** 64, dtype=np.uint64)
        random.getrandbits(64)
        expected = random.getstate(), np.random.get_state()[1:3]
        assert after[0] == expected[0]
        assert (after[1][0] == expected[1][0]).all() and after[1][1] == expected[1][1]
    # The shot fulfils the relations, and the flags are those of the tableau.
    rounds = [iter(own) for own in program.measurement_results]
    found = [next(rounds[op.qudit_index])[0] for op in circuit.operations if op.gate_id in (14, 15, 16)]
    assert [shot.deterministic for shot in found] == one_shot(circuit)[1]
    for r, (made, constant) in Records(circuit).relations.items():
        assert sum(v * found[k].measurement_value for k, v in made.items()) % q == constant
    assert program.stabilizer_tableau.num_qudits == circuit.num_qudits


def test_a_changed_circuit_is_seen():
    circuit = Circuit(2, 2)
    circuit.add_gates("M", [0, 1])
    program = Program(circuit)
    assert not program.sample_measurements(5).any()
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    assert program.sample_measurements(5).tolist() == [[0, 0, 1]] * 5
    circuit.operations.insert(0, circuit.operations[2])
    assert program.sample_measurements(5).tolist() == [[1, 0, 0]] * 5
    circuit.operations.pop(0)
    assert program.sample_measurements(5).tolist() == [[0, 0, 1]] * 5
    for start in (0.0, 0.5):
        noisy = Circuit(1, 2)
        noisy.add_gate("N1", 0, pauli_probs={"X": start})
        noisy.add_gate("M", 0)
        program = Program(noisy)
        assert program.sample_measurements(100).any() == (start > 0)
        noisy.operations[0].params["pauli_probs"] = {"X": 1.0}
        assert program.sample_measurements(100).all()
        noisy.operations[0].params["pauli_probs"].clear()
        assert not program.sample_measurements(100).any()


@pytest.mark.parametrize("q", (2, 3))
def test_a_changed_table_is_seen(q):
    """A table that a circuit shares with its owner, while the circuit is still a store."""
    from sdim.pauli_channel import canonical_pauli_probs

    table = canonical_pauli_probs({"X": 0.25}, q, 1)
    circuit = Circuit(1, q)
    circuit.add_gate("N1", 0, pauli_probs=table)
    circuit.add_gate("M", 0)
    program = Program(circuit)
    x = next(iter(table))
    for p in (0.25, 1.0, 0.0):
        table[x] = p
        for shots in (1, 100, 3000):
            for _ in range(3):
                rows = program.sample_measurements(shots)
                if shots > 1 or p != 0.25:
                    assert (rows.any(), rows.all()) == ((True, False) if p == 0.25 else (p == 1, p == 1))
        plan = program._record_plan
        program.sample_measurements(1)
        assert program._record_plan is plan or not NATIVE
    if NATIVE:  # without it the operations are a plain list
        assert not circuit.__dict__["operations"].closed


def test_initial_tableaus_and_several_circuits():
    first, second = Circuit(3, 3), Circuit(3, 3)
    first.add_gate("H", 0)
    first.add_gate("CNOT", 0, 1)
    first.add_gate("M", -3)
    second.add_gates("M", [1, 2])
    tableau = ExtendedTableau(3, 3)
    tableau.phase_vector[2] = 1
    one = Program(first, copy.deepcopy(tableau))
    one.append_circuit(second)
    rows = one.sample_measurements(400)
    assert (rows[:, 0] == rows[:, 1]).all() and set(rows[:, 0]) == {0, 1, 2}
    other = Program(first, copy.deepcopy(tableau))
    other.append_circuit(second)
    other.simulate(force_tableau=True)
    assert (rows[:, 2] == other.measurement_results[2][0][0].measurement_value).all()
    # A start that is not a basis state keeps the tableau.
    prepared = Circuit(1, 3)
    prepared.add_gate("H", 0)
    start = Program(prepared)
    start.simulate()
    ready = Circuit(1, 3)
    ready.add_gate("H_INV", 0)
    ready.add_gate("M", 0)
    assert not Program(ready, start.stabilizer_tableau).sample_measurements(20).any()


def test_circuits_that_keep_the_other_sampler(monkeypatch):
    def rows(circuit):
        seeded(4)
        return Program(circuit).sample_measurements(50).tolist()

    circuit = random_circuit(6, 1)
    monkeypatch.setattr(_streams, "COMPOSITE", False)
    found = rows(circuit)
    monkeypatch.setattr(_streams, "EVENTS", False)
    assert found == rows(circuit)


@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("as_list", (False, True))
@pytest.mark.parametrize("expr", ("rec[-1]*rec[-2]", "1 + rec[-1]", "rec[-1] // 2"))
def test_the_records_do_not_depend_on_the_detectors(q, as_list, expr):
    plain, other = random_circuit(q, 1), random_circuit(q, 1)
    other.add_gate("DETECTOR", expr=expr)
    other.add_gate("LOGICAL_OBSERVABLE", expr=expr)
    if as_list:
        assert plain.operations and other.operations
    programs = Program(plain), Program(other)
    for shots in (1, 50, 2000, 1):
        rows = []
        for program in programs:
            seeded(4)
            rows.append(program.sample_measurements(shots))
        assert (rows[0] == rows[1]).all()
        assert "_record_plan" in programs[1].__dict__
    if not as_list and NATIVE:
        plan = programs[1].__dict__["_record_plan"][1]
        programs[1].sample_measurements(5)
        assert programs[1].__dict__["_record_plan"][1] is plan


@pytest.mark.parametrize("expr", ("rec[-90]", "rec[-1] +* 2", "nothing"))
def test_a_wrong_detector_raises_as_with_the_other_sampler(expr, monkeypatch):
    found = []
    for fills in (True, False):
        if not fills:
            monkeypatch.setattr(_streams, "EVENTS", False)
        circuit = random_circuit(3, 1)
        try:
            circuit.add_gate("DETECTOR", expr=expr)
            Program(circuit).sample_measurements(4)
        except Exception as error:
            found.append((type(error), str(error)))
        else:
            found.append(None)
    assert found[0] == found[1]


@pytest.mark.parametrize("switch", ("0", "1"))
def test_errors_are_those_of_the_other_sampler(switch, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", switch == "1")
    circuit = Circuit(1, 2)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    with pytest.raises(ValueError, match="rec"):
        Program(circuit).sample_measurements(3)
    plain = Program(random_circuit(3, 1))
    for wrong in ({"dtype": np.float64}, {"bit_packed": True}, {"chunk_size": 0}, {"shots": -1}):
        with pytest.raises(ValueError):
            plain.sample_measurements(**{"shots": 3, **wrong})
    with pytest.raises(TypeError):
        plain.sample_measurements(1.5)


def test_the_option_is_off_by_default(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", False)
    program = Program(random_circuit(2, 1))
    program.sample_measurements(3)
    assert "_record_plan" not in program.__dict__


def test_a_program_with_a_plan_can_be_copied():
    program = Program(random_circuit(3, 1))
    program.sample_measurements(3)
    for twin in (copy.deepcopy(program), pickle.loads(pickle.dumps(program))):
        assert "_record_plan" not in twin.__dict__
        seeded(2)
        rows = twin.sample_measurements(9)
        seeded(2)
        assert (program.sample_measurements(9) == rows).all()


def test_circuits_without_measurements():
    program = Program(Circuit(2, 2))
    assert program.sample_measurements(3).shape == (3, 0)
    assert program.sample_measurements(3, bit_packed=True).shape == (3, 0)


@pytest.fixture
def shared_arrays(monkeypatch):
    """Circuits of a few calls share their arrays when they are joined, too."""
    monkeypatch.setattr("sdim.circuit._SMALL_CALLS", -1)


def measured_flip(q):
    circuit = Circuit(2, q)
    circuit.add_gate("N1", 0, prob=1.0, noise_channel="f")
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("RESET", 0)
    return circuit


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("shots", (1, 9, 600))
@pytest.mark.parametrize("kept", (False, True))
def test_a_change_through_a_circuit_that_shares_its_calls_is_seen(q, shots, kept, shared_arrays):
    a = measured_flip(q) * 5
    b = a * 1
    program = Program(b)
    if kept:
        for _ in range(3):
            program.sample_measurements(shots)
    a.operations[0].params["prob"] = 0.0
    a.operations[1].qudit_index = 1
    rows = program.sample_measurements(shots)
    assert not rows[:, 0].any()             # this M has neither the noise nor the X now


@pytest.mark.parametrize("q", (2, 3))
def test_a_plan_sees_a_change_through_a_circuit_that_shares_its_calls(q, shared_arrays):
    """`plan_of` by itself, since `_kept_plan` has asked for the operations before it."""
    a = measured_flip(q) * 5
    b = a * 1
    a.operations[0].params["prob"] = 0.0
    assert records.plan_of([b], 2, q).noise.expected < records.plan_of([measured_flip(q) * 5], 2, q).noise.expected


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("shots", (1, 9, 600))
def test_a_repeated_circuit_is_seen(q, shots, shared_arrays):
    """`*=` and one more round change the count of a loop and no number of rows."""
    one = Circuit(1, q)
    one.add_gate("N1", 0, prob=0.3, noise_channel="f")
    one.add_gate("M", 0)
    whole = one * 2
    program, rounds = Program(whole), 2
    for _ in range(3):
        for _ in range(3):
            assert program.sample_measurements(shots).shape == (shots, rounds)
        whole *= 2
        assert program.sample_measurements(shots).shape == (shots, 2 * rounds)
        whole += one
        rounds = 2 * rounds + 1


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("asked", ("before", "between", "after"))
@pytest.mark.parametrize("shots", (1, 50, 1500))
def test_params_that_somebody_asked_for_are_seen(q, asked, shots):
    """The owner of a circuit can change a dict of params that its store has given out, at any time."""
    circuit = Circuit(2, q)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.3)
    circuit.add_gate("M", [0, 1])
    program = Program(circuit)

    def same():
        seeded(3)
        rows = program.sample_measurements(shots)
        seeded(3)
        assert (rows == Program(circuit).sample_measurements(shots)).all()
        return rows

    def ask():
        def params():
            store = circuit.__dict__["operations"]
            return next(block[4] for block in store.blocks if block[2] == 17) if _backend.is_store(store) else store[0].params
        return _backend.with_shared_fields(params)
    noise = ask() if asked == "before" else None
    same()
    if asked == "between":
        noise = ask()
    for _ in range(2):
        same()
    noise = noise or ask()
    for prob in (1.0, 0.0, 1.0):
        noise["prob"] = prob
        for _ in range(3):
            assert same()[:, 0].all() == (prob == 1.0)


@pytest.mark.parametrize("noise", (False, True))
@pytest.mark.parametrize("qudit", (7, 3, -4))
def test_an_identity_outside_the_qudits_is_refused(noise, qudit):
    circuit = Circuit(3, 3)
    if noise:
        circuit.add_gate("N1", 0, noise_channel="d", prob=0.1)
    circuit.add_gate("I", qudit)
    circuit.add_gate("M", 0)
    for shots in (1, 600):
        with pytest.raises(IndexError, match=f"I acts on qudit {qudit}, but the program has 3 qudits"):
            Program(circuit).sample_measurements(shots)


@pytest.mark.parametrize("shots", (1, 9, 600))
def test_a_factor_changed_in_place_is_seen(shots):
    factor = np.array(1)
    circuit = Circuit(1, 5)
    circuit.add_gate("X", 0)
    circuit.add_gate("MUL", 0, a=factor)
    circuit.add_gate("M", 0)
    program = Program(circuit)
    for _ in range(3):
        assert (program.sample_measurements(shots) == 1).all()
    factor[...] = 3
    for _ in range(2):
        assert (program.sample_measurements(shots) == 3).all()


@pytest.mark.parametrize("q", (2, 3, 257, LARGE))
def test_the_shots_drawn_at_once_change_no_row(q, monkeypatch):
    """With many detectors at q > 2 a piece has fewer shots. A repeated call of several pieces gives the rows of a first one."""
    circuit = surface_like(q, 60, 20)
    rows, pieces = [], []
    for most in (1 << 40, records._MOST_PIECE_BYTES, 1):
        monkeypatch.setattr(records, "_MOST_PIECE_BYTES", most)
        program = Program(circuit)
        for shots in (1, 256, 257, 700, 1024, 1500):
            for _ in range(2):
                seeded(shots)
                rows.append((most, shots, program.sample_measurements(shots)))
        pieces.append(program._record_plan[1].piece)
    assert pieces[0] >= pieces[1] >= pieces[2] and (pieces[2] == pieces[0] if q == 2 else pieces[2] < 1024)
    first = {shots: row for most, shots, row in reversed(rows)}
    assert all((row == first[shots]).all() for _, shots, row in rows)


@pytest.mark.parametrize("q", (2, 3))
def test_a_noisy_circuit_with_many_gates_has_one_plan(q, monkeypatch):
    """Making the plan does not ask for the params of a noise gate, so the next calls can trust the kept plan."""
    from sdim import _measurement_records

    circuit = Circuit(2, q)
    for k in range(4000):
        circuit.add_gate("N1", k % 2, noise_channel="f", prob=0.001)
        circuit.add_gate("CNOT", k % 2, 1 - k % 2)
    circuit.add_gate("M", [0, 1])
    made = []
    plan_of = _measurement_records.plan_of
    monkeypatch.setattr(_measurement_records, "plan_of", lambda *args, **options: made.append(1) or plan_of(*args, **options))
    count_core_plans(monkeypatch, made)
    program = Program(circuit)
    # A list without the extension.
    store = circuit.__dict__["operations"] if _backend._native() is not None else None
    before = None if store is None else len(store.params)
    for shots in (1, 100, 1, 700):
        program.sample_measurements(shots)
    assert len(made) == 1 and (store is None or len(store.params) == before)
    # A changed table is still seen.
    circuit.operations[0].params["prob"] = 1.0
    program.sample_measurements(1)
    assert len(made) == 2


@pytest.mark.skipif(_backend._native() is None, reason="the loops are those of the extension")
def test_ends_of_packed_rows():
    """Rows of every length up to nine bytes and around a cache line, and no byte after the last one."""
    from sdim import _measurement_records_kernel as twin
    from sdim._measurement_records import plan_of

    for records in (*range(1, 73), 503, 512, 513, 520, 577, 641):
        circuit = Circuit(2, 2)
        for k in range(records):
            circuit.add_gate("N1", 0, noise_channel="f", prob=0.4)
            if k % 3 == 0:
                circuit.add_gate("H", 0)
            circuit.add_gate("M", 0)
        plan = plan_of([circuit], 2, 2)
        width, rng = plan.packed_width, np.random.default_rng(records)
        for count in (5, 8, 9, 64, 70, 200):
            det = rng.integers(0, 256, (count, (plan.rows.detectors() + 7) // 8), np.uint8)
            if plan.rows.detectors() % 8:
                det[:, -1] &= (1 << plan.rows.detectors() % 8) - 1
            expected = np.empty((count, width), np.uint8)
            twin.record_rows(plan, (3, 5), 0, det, expected, True)
            for isa in _backend.native_supported_isas():
                out = np.full((count + 1, width), 0xA5, np.uint8)
                plan.rows.sample(3, 5, 0, count, det, out, True, isa, False)
                np.testing.assert_array_equal(out[:count], expected)
                assert (out[count] == 0xA5).all()


@pytest.mark.parametrize("q", (3, 5, 7, 11, 23, 127, 131, 251, 257, 32749, 32771, 65521, 65537, 2147483629))
def test_long_sums_with_any_factors(q):
    """The products of a long sum add up in a wider type and are reduced when another one might not fit, at q = 127, 32749 and
    2147483629 after four. Sums of 1 to 800 terms, where a factor of 2 is q - 2 on the other side, against integers of Python."""
    native = _backend._native()
    if native is None:
        pytest.skip("needs the extension")
    rng = np.random.default_rng(q)
    free, lengths = 800, [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 72, 73, 74, 300, 800, 0]
    records = free + 3 * len(lengths)
    ends, rows, factors, constants = [0], [], [], []
    for d in range(3 * len(lengths)):
        length = lengths[d % len(lengths)]
        rows += np.sort(rng.permutation(free + d)[:length]).tolist()
        factors += ([2] * length if d < len(lengths) else rng.choice([1, q - 1], length).tolist() if d < 2 * len(lengths)
                    else rng.integers(1, q, length).tolist())
        rows.append(free + d)
        factors.append(1)
        ends.append(len(rows))
        constants.append(int(rng.integers(0, q)))
    made = native.RecordRows(q, records, 8, *(np.array(x, dtype=np.int64) for x in (ends, rows, factors, constants)))
    small = np.uint8 if q <= 128 else np.uint16 if q <= 1 << 15 else np.uint32
    for count in (1, 5, 8, 9, 200, 700):
        det = np.full((count, len(constants)), q - 1, dtype=small)
        det[::2] = rng.integers(0, q, det[::2].shape)
        expected = None
        for isa in _backend.native_supported_isas():
            out = np.full((count, records), -1, dtype=np.int64)
            made.sample(3, 5, 0, count, det, out, False, isa, False)
            if expected is None:
                expected = out.astype(object)
                for d, constant in enumerate(constants):
                    part = slice(ends[d], ends[d + 1] - 1)
                    total = expected[:, rows[part]] @ np.array(factors[part], dtype=object) if ends[d + 1] - 1 > ends[d] else 0
                    expected[:, free + d] = (constant + det[:, d].astype(object) - total) % q
            assert (out == expected).all(), (count, isa)


@pytest.mark.parametrize("q", (2, 3, 5, 7, 11, 41, 127, 131, 257, 32749, 32771, 65537, 536870923, 2147483629))
def test_every_form_of_the_table_gives_the_same_relations(q):
    """The search holds a large table as lists of entries. A limit of 0 bytes makes it do so for these circuits, and rows that fill
    up get all of their columns, so both forms and the changes between them come up. The entries take one bit, two, 8, 16 or 32,
    with loops for each instruction set. The numba kernel has a dict for each row."""
    from sdim._measurement_records_kernel import record_relations

    native = _backend._native()
    if native is None:
        pytest.skip("needs the extension")
    rng = np.random.default_rng(q)
    longest = count = long = 0
    # Fills that reach most sums wait for each other at odd q. The last three circuits have such fills, and with few H gates
    # also many relations with long sums.
    for n, rounds, per, few in ((1, 3, 4, 0), (5, 4, 10, 0), (40, 6, 40, 0), (90, 4, 400, 0), (200, 3, 1200, 0), (300, 5, 300, 0),
                                (70, 5, 1400, 0), (50, 12, 700, .02), (110, 7, 2200, .05)):
        gates = []
        for _ in range(rounds):
            code = rng.integers(1, 14, per)
            if few:
                code = np.where(rng.random(per) < few, 5, rng.choice([7, 9, 9, 10, 11], per))
            a = rng.integers(0, n, per)
            b = (a + 1 + rng.integers(0, max(n - 1, 1), per)) % n
            two = (code >= 9) & (code <= 13)
            keep = ~two | (a != b)
            gates.append(np.stack([code, a, np.where(two, b, 0)], axis=1)[keep])
            own = rng.permutation(n)[:max(1, n // 2)]
            if few:         # some twice in a row
                own = np.concatenate([rng.permutation(n), own[:n // 8]])
            gates.append(np.stack([rng.choice([14, 15, 16], len(own), p=[.7, .15, .15]), own, 0 * own], axis=1))
        arguments = n, q, np.concatenate(gates).astype(np.int64).reshape(-1), np.zeros(0, np.int64), 1 << 40, 1 << 28
        small = native.record_relations(*arguments)
        for isa in _backend.native_supported_isas():
            for large in (0, 1 << 23):
                made = native.record_relations(*arguments, large=large, isa=isa)
                assert all(np.array_equal(x, y) for x, y in zip(small, made, strict=True)), (n, isa, large)
        assert all(np.array_equal(x, y) for x, y in zip(small[:3], record_relations(*arguments), strict=True))
        if few:
            circuit = Circuit(n, q)
            for gate, a, b in np.concatenate(gates).tolist():
                circuit.add_gate(_NAMES[gate], a, *([b] if 9 <= gate <= 13 else []))
            assert np.array_equal(small[3], records._shot_constants([circuit], None, q, small[:3]))
            long += np.count_nonzero(np.diff(small[0]) > 20)
        longest = max(longest, int(np.diff(small[0]).max(initial=0)))
        count += len(small[0]) - 1
    assert longest > 4 and count > 100 and long > 50
    with pytest.raises(ValueError, match="instruction set"):
        native.record_relations(*arguments, isa="mmx")


@pytest.mark.parametrize("q", [2, 3, 5, 65537])
def test_params_that_cannot_be_copied_are_read_again_at_every_call(q):
    """Nothing is kept for such a circuit, and its rows are those of the same circuit with plain numbers."""
    class Probability(float):
        def __deepcopy__(self, memo):
            raise TypeError("no copies")

    def program(prob):
        c = Circuit(3, q)
        c.add_gate("H", 0)
        c.add_gate("CNOT", 0, 1)
        c.add_gate("N1", [0, 1], prob=0.5, noise_channel="d")
        c.add_gate("M", [0, 1, 1])
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
        next(op for op in c.operations if op.name == "N1").params["prob"] = prob
        return Program(c)

    ours, plain = program(Probability(0.5)), program(0.5)
    for shots in (1, 3, 700, 700):
        for call in (lambda p: p.sample_measurements(shots), lambda p: p.sample_detectors(shots),
                     lambda p: p.simulate(shots=shots + 1), lambda p: list(p.iter_detectors(shots, chunk_size=300))):
            results = []
            for p in (ours, plain):
                random.seed(shots)
                np.random.seed(shots)
                results.append(call(p))
            assert str(results[0]) == str(results[1])


@pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
def test_the_columns_have_room_for_the_shots_of_a_call():
    """From 5 shots on the detectors come as columns of 1 word, 8 or a whole block. Any of them gives the first rows of a longer draw."""
    circuit = surface_like(2, 9, 12)
    n = circuit.num_qudits
    Program(circuit).sample_measurements(1)
    plan = records._kept_plan(Program(circuit), [circuit], n, 2, None, True)
    assert plan.rows is not None and plan.noisy
    key, most = records._seed_key(), 2100
    want = {}
    for packed in (False, True):
        out = np.empty((most, plan.packed_width if packed else plan.columns), dtype=np.uint8)
        plan.fill(key, 0, out, packed)
        want[packed] = out
    assert np.array_equal(np.packbits(want[False], axis=1, bitorder="little"), want[True])
    assert len(np.unique(want[True], axis=0)) > 100
    assert plan.noise.make_table()
    for from_table in (False, True):
        plan.from_table = from_table
        for isa in _backend.native_supported_isas():
            for count in (1, 4, 5, 63, 64, 65, 200, 511, 512, 513, 1024, 1025, most):
                for packed, rows in want.items():
                    out = np.full((count, rows.shape[1]), 255, dtype=np.uint8)
                    plan.fill(key, 0, out, packed, isa=isa)
                    assert np.array_equal(out, rows[:count]), (from_table, isa, count, packed)
