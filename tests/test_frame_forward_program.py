"""Program's frame samplers with sdim._streams.EVENTS: their rows, their draws, and the reference shot that waits."""

import contextlib
import copy
import itertools
import pickle
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from sympy import isprime

from ._frame_reference import Frame
from .test_frame_draws import DIMENSIONS, random_circuit
from .test_frame_forward import surface_like

from sdim import Circuit, Program, _backend, _circuit_core, _frame_forward, _streams
from sdim._frame_forward import ForwardShots, _runs_objects, plan_of
from sdim.circuit import _GATE_PARAMS, operations_of
from sdim.dem import DetectorErrorModel
from sdim.gatedata import GateData
from sdim.stim_io import from_stim
from sdim.tableau._draws import with_private_draws, zero_outcomes
from sdim.tableau.tableau_prime import ExtendedTableau


@pytest.fixture(autouse=True)
def frame_events(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)


def seeded(seed):
    """Seeds both generators and returns the numbers that a call draws from NumPy's and from `random`."""
    np.random.seed(seed)
    random.seed(seed)
    numbers = int(np.random.randint(0, 2 ** 64, dtype=np.uint64)), random.getrandbits(64)
    np.random.seed(seed)
    random.seed(seed)
    return numbers


@pytest.fixture
def every_dimension(monkeypatch):
    """The forward frames at composite q too, where Program keeps the frames of sdim 2.0."""
    monkeypatch.setattr("sdim._streams.events_at", lambda q: True)


@pytest.fixture
def records_of_frames(monkeypatch):
    """Records from the forward frames, which Program takes only for a circuit that the record sampler leaves out."""
    monkeypatch.setattr("sdim.program._record_fills", lambda program: None)


def outcomes(program):
    return [[(shot.measurement_value, shot.deterministic) for rounds in qudit for shot in rounds]
            for qudit in program.measurement_results]


@pytest.mark.parametrize("q", DIMENSIONS)
def test_detectors_are_those_of_the_reference(q, every_dimension):
    for seed in range(6):
        number, _ = seeded(seed)
        det, obs = Program(random_circuit(q, seed)).sample_detectors(70)
        _, rows = Frame(random_circuit(q, seed)).forward(number, 0, 70)
        assert np.concatenate((det, obs), axis=1).tolist() == rows


@pytest.mark.parametrize("frames", (False, True))
@pytest.mark.parametrize("q", (2, 3, 5, 6, 2147483629))
def test_records_are_the_reference_shot_plus_the_frame(q, frames, every_dimension, records_of_frames, monkeypatch):
    """With FRAMES at a prime q it is the shot whose random outcomes are 0, and tests/test_first_row.py has the first row."""
    monkeypatch.setattr(_streams, "FRAMES", frames)
    fixed = frames and q != 6
    monkeypatch.setattr(_streams, "COMPOSITE", False)      # else the program keeps a shot of its own at q = 6
    for seed in range(6):
        number, _ = seeded(seed)
        program = Program(random_circuit(q, seed))
        records = program.sample_measurements(70)
        shifts, _ = Frame(random_circuit(q, seed)).forward(number, 0, 70)
        if fixed:
            program = Program(random_circuit(q, seed))
            program._tableau_noise_enabled = False
            with_private_draws(zero_outcomes(), lambda: program.simulate(force_tableau=True))
        # The records in the order of the circuit, from the results of the program.
        rounds = [iter(own) for own in program.measurement_results]
        circuit = random_circuit(q, seed)
        reference = [next(rounds[op.qudit_index])[0].measurement_value for op in circuit.operations
                     if op.gate_id in (14, 15, 16)]
        assert ((np.array(shifts, dtype=np.int64) + reference) % q == records)[int(fixed):].all()
        if q == 2:
            seeded(seed)
            packed = Program(random_circuit(q, seed)).sample_measurements(70, bit_packed=True)
            assert (packed == np.packbits(records.astype(np.uint8), axis=1, bitorder="little")).all()


def test_a_call_takes_one_draw_from_each_generator():
    for call in ("sample_detectors", "sample_measurements"):
        for shots in (0, 1, 2000):
            seeded(3)
            getattr(Program(random_circuit(3, 1)), call)(shots)
            after = random.getstate(), np.random.get_state()[1:3]
            seeded(3)
            np.random.randint(0, 2 ** 64, dtype=np.uint64)
            random.getrandbits(64)
            expected = random.getstate(), np.random.get_state()[1:3]
            assert after[0] == expected[0]
            assert (after[1][0] == expected[1][0]).all() and after[1][1] == expected[1][1]


@pytest.mark.parametrize("q", (2, 3, 6))
def test_the_reference_shot_waits_and_is_that_of_the_call(q):
    def run():
        seeded(9)
        circuit = random_circuit(q, 2)
        program = Program(circuit)
        program.sample_detectors(5)
        return circuit, program

    _, at_once = run()
    expected = outcomes(at_once)
    tableau = at_once.stabilizer_tableau
    assert sum(map(len, expected)) == sum(op.gate_id in (14, 15, 16) for op in random_circuit(q, 2).operations)
    # The circuit grows, or its gates change, between the call and the read.
    circuit, program = run()
    circuit.add_gate("M", 0)
    assert outcomes(program) == expected
    circuit, program = run()
    for op in circuit.operations:
        if op.gate_id == 14:
            op.gate_id = 15
    assert outcomes(program) == expected
    # A call for records runs the shot at once, and gives the same one.
    seeded(9)
    records = Program(random_circuit(q, 2))
    records.sample_measurements(5)
    assert outcomes(records) == expected
    # Copies and pickles hold the shot itself. The generators do not move at a read.
    for make in (copy.deepcopy, lambda p: pickle.loads(pickle.dumps(p))):
        _, program = run()
        state = random.getstate()
        other = make(program)
        assert outcomes(other) == expected == outcomes(program)
        assert random.getstate() == state
        for name in ("x_block", "z_block", "phase_vector"):
            assert (getattr(other.stabilizer_tableau, name) == getattr(tableau, name)).all()


def test_threads_that_read_at_once_get_one_result():
    seeded(4)
    program = Program(surface_like(2, 20, 10))
    program.sample_detectors(1)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: program.measurement_results, range(16)))
        tableaus = list(pool.map(lambda _: program.stabilizer_tableau, range(16)))
    assert all(r is results[0] for r in results) and all(t is tableaus[0] for t in tableaus)


@pytest.mark.parametrize("q", (2, 3, 7))
def test_rows_do_not_depend_on_earlier_calls_or_on_chunks(q):
    seeded(6)
    fresh = np.concatenate(Program(surface_like(q, 12, 8)).sample_detectors(1500), axis=1)
    circuit = surface_like(q, 12, 8)
    program = Program(circuit)
    for shots in (1, 10_000, 3):
        program.sample_detectors(shots)
    program.sample_measurements(20)
    seeded(6)
    assert (np.concatenate(program.sample_detectors(1500), axis=1) == fresh).all()
    seeded(6)
    assert (np.concatenate(Program(circuit).sample_detectors(1, dtype=np.uint8), axis=1) == fresh[:1]).all()
    for chunk in (1, 7, 512, 1300):
        seeded(6)
        parts = [np.concatenate(part, axis=1) for part in program.iter_detectors(1500, chunk_size=chunk)]
        assert len(parts) == -(-1500 // chunk)
        assert (np.concatenate(parts) == fresh).all()
    # The plan that a program keeps does not outlive a change of the circuit.
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert program.sample_detectors(2)[0].shape[1] == fresh.shape[1]
    circuit.operations[0].params["prob"] = 1.0
    seeded(6)
    assert (program.sample_detectors(1500)[0][:, :-1] != fresh[:, :-1]).any()


def test_a_changed_table_is_seen():
    table = {(1, 0): 0.0625}
    circuit = Circuit(1, 2)
    circuit.add_gate("N1", 0, pauli_probs=table)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    program = Program(circuit)
    assert program.sample_detectors(4000)[0].mean() < 0.1
    table[1, 0] = 1.0
    assert program.sample_detectors(4000)[0].all()


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("shots", (10, 600))
@pytest.mark.parametrize("before", (0.0, 0.5))
def test_a_changed_table_with_one_row_is_seen(q, shots, before):
    """Also one that did nothing when the plan was made."""
    table = {(1, 0): 0.5}
    circuit = Circuit(1, q)
    circuit.add_gate("N1", 0, pauli_probs=table)
    table[1, 0] = before
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    program = Program(circuit)
    for _ in range(3):
        assert before or not program.sample_detectors(shots)[0].any()
    table[1, 0] = 1.0
    for _ in range(2):
        assert (program.sample_detectors(shots)[0] == 1).all()
    table[1, 0] = 0.0
    assert not program.sample_detectors(shots)[0].any()


@pytest.mark.parametrize("shots", (10, 600))
def test_a_changed_array_with_one_number_is_seen(shots):
    prob, factor = np.array(0.0), np.array(1)
    circuit = Circuit(1, 5)
    circuit.add_gate("N1", 0, noise_channel="f", prob=prob)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    program = Program(circuit)
    for _ in range(3):
        assert not program.sample_detectors(shots)[0].any()
    prob[...] = 1.0
    for _ in range(2):
        assert program.sample_detectors(shots)[0].all()
    # The other plan has nothing that can change but the factor.
    circuit = Circuit(2, 5)
    circuit.add_gate("N1", 0, noise_channel="f", prob=1.0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("MUL", 1, a=factor)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    program = Program(circuit)
    for _ in range(3):
        assert not program.sample_detectors(shots)[0].any()
    factor[...] = 2
    for _ in range(2):
        assert program.sample_detectors(shots)[0].all()


@pytest.mark.parametrize("zero, plain", (("rec[-0]", "rec[0]"), ("2*rec[-0] + rec[-1]", "2*rec[0] + rec[-1]"),
                                         ("rec[ - 00 ]", "rec[0]")))
@pytest.mark.parametrize("listed", (False, True))
def test_a_lookback_of_zero_is_record_0_every_time(zero, plain, listed):
    rows = []
    for expr in (zero, plain):
        circuit = Circuit(1, 3)
        for _ in range(3):
            circuit.add_gate("N1", 0, noise_channel="f", prob=0.4)
            circuit.add_gate("M", 0)
            circuit.add_gate("DETECTOR", expr=expr)
        if listed:
            circuit.operations
        seeded(2)
        rows.append(Program(circuit).sample_detectors(500)[0])
    assert (rows[0] == rows[1]).all()
@pytest.mark.parametrize("q", (2, 3, 7, 127, 65537, 2147483629))
@pytest.mark.parametrize("native", (True, False))
def test_functions_of_records_belong_to_the_linear_columns_of_their_shot(q, native):
    """Each expression, linear or not, is a function of the shifts of its records, whose own columns are in the same rows."""
    expressions = (("rec[-1] * rec[-2]", lambda a, b, c: a * b), ("rec[-3] ** 2 + rec[-1] + 1", lambda a, b, c: c * c + a + 1),
                   ("rec[0] * rec[1] * rec[2] - 1", lambda a, b, c: a * b * c - 1), ("2 * rec[-1] - rec[-2] + 5", lambda a, b, c: 2 * a - b + 5))
    records = (lambda a, b, c: a), (lambda a, b, c: b), (lambda a, b, c: c)
    circuit = Circuit(3, q)
    circuit.add_gates("H", [0, 1])
    circuit.add_gate("CNOT", 0, 2)
    circuit.add_gates("N1", [0, 1, 2], noise_channel="d", prob=0.4)
    circuit.add_gates("M", [0, 1, 2])
    want: tuple = [], []
    # Both kinds of columns in turn, so that packed rows have several bytes.
    for k in range(5):
        for expr, function in (*expressions, *zip(("rec[-1]", "rec[-2]", "rec[-3]"), records)):
            for observable in (False, True):
                if k < 3 or not observable:
                    circuit.add_gate("LOGICAL_OBSERVABLE" if observable else "DETECTOR", expr=expr)
                    want[observable].append(function)

    def columns(det, functions):
        shifts = [det[:, k].astype(object) for k in (4, 5, 6)]
        return np.stack([own(*shifts) % q for own in functions], axis=1).astype(np.int64)
    with contextlib.nullcontext() if native else _backend._without_native():
        for shots in (1, 40, 3000):
            seeded(6)
            det, obs = Program(circuit).sample_detectors(shots)
            assert (det == columns(det, want[0])).all() and (obs == columns(det, want[1])).all()
            assert shots < 3000 or len(np.unique(det[:, 4:7], axis=0)) >= min(q ** 3 // 2, 500)
            seeded(6)
            parts = list(Program(circuit).iter_detectors(shots, chunk_size=700))
            assert all((np.concatenate(own) == whole).all() for own, whole in zip(zip(*parts), (det, obs)))
            for dtype in (np.uint8, np.int32) if q < 256 else (np.int32,):
                seeded(6)
                assert all((a == b).all() and a.dtype == dtype for a, b in zip(Program(circuit).sample_detectors(shots, dtype=dtype), (det, obs)))
            if q == 2:
                seeded(6)
                packed = Program(circuit).sample_detectors(shots, bit_packed=True)
                assert all((a == np.packbits(b.astype(np.uint8), axis=1, bitorder="little")).all() for a, b in zip(packed, (det, obs)))


@pytest.mark.parametrize("expr", ("rec[0]) + (rec[1]",))
def test_other_detectors_are_those_of_the_records(expr):
    circuit = Circuit(2, 3)
    circuit.add_gates("N1", [0, 1], noise_channel="d", prob=0.4)
    circuit.add_gates("M", [0, 1])
    circuit.add_gate("DETECTOR", expr=expr)

    def rows():
        seeded(1)
        return np.concatenate(Program(circuit).sample_detectors(500), axis=1), random.getstate()

    detectors, state = rows()
    seeded(1)
    records = Program(circuit).sample_measurements(500)
    # The text is put into parentheses, so only its last term is reduced mod 3, as in the sampler of sdim 2.0.
    assert (detectors[:, 0] == records.sum(axis=1)).all() and detectors.any() and state == random.getstate()


@pytest.mark.parametrize("q", (4, 6, 9))
def test_composite_dimensions_keep_the_other_sampler(q, monkeypatch):
    """There the frames of sdim 2.0 are faster for records, and the detectors of a seed are those of its records."""
    def rows():
        seeded(4)
        program = Program(random_circuit(q, 2))
        found = [program.sample_detectors(n)[0].tolist() for n in (1, 40, 700)]
        found += [program.sample_measurements(n).tolist() for n in (1, 40, 700)]
        found += [part[0].tolist() for part in program.iter_detectors(300, chunk_size=128)]
        return found, random.getstate(), np.random.get_state()[1].tolist()

    monkeypatch.setattr(_streams, "COMPOSITE", False)
    on = rows()
    monkeypatch.setattr(_streams, "EVENTS", False)
    assert on == rows()


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("name", ("DETECTOR", "LOGICAL_OBSERVABLE"))
@pytest.mark.parametrize("expr, value", (("1 + rec[-1]", 1), ("rec[-1] + 1", 1), ("1", 1), ("-1 - rec[-1]", -1), ("1 + rec[-1] - 1", 0)))
@pytest.mark.parametrize("native", (True, False))
def test_a_constant_in_a_detector_is_kept(q, name, expr, value, native):
    circuit = Circuit(1, q)
    circuit.add_gate("M", 0)
    circuit.add_gate(name, expr=expr)
    with contextlib.nullcontext() if native else _backend._without_native():
        for shots in (1, 300):
            det, obs = Program(circuit).sample_detectors(shots)
            assert (np.concatenate((det, obs), axis=1) == value % q).all() and det.size + obs.size == shots


@pytest.mark.parametrize("q", (2, 3, 7, 127, 65537, 2147483629))
@pytest.mark.parametrize("native", (True, False))
def test_a_constant_is_added_to_the_rows(q, native):
    def circuit(constants):
        out = Circuit(3, q)
        for k, own in enumerate(constants):
            out.add_gates("N1", [0, 1, 2], noise_channel="d", prob=0.3)
            out.add_gates("M", [0, 1, 2])
            out.add_gate("LOGICAL_OBSERVABLE" if k % 5 == 4 else "DETECTOR", expr=f"rec[-1] - rec[-3] + {own}" if own else "rec[-1] - rec[-3]")
        return out
    # More than 8 columns of each kind, so that packed rows have several bytes.
    constants = [0, 1, q - 1, q + 1, -1, 0, q, q // 2, 3 * q + 2, 1] * 5
    is_observable = np.arange(len(constants)) % 5 == 4
    shifts = [np.array(constants, dtype=object)[own] % q for own in (~is_observable, is_observable)]
    types = [dtype for dtype in (np.int8, np.uint8, np.int16, np.int32, np.uint32, np.int64, np.uint64) if np.iinfo(dtype).max >= q - 1]

    def rows(constants, *args, **kwargs):
        seeded(4)
        program = Program(circuit(constants))
        parts = program.sample_detectors(*args, **kwargs)
        return parts, random.getstate()[1], program
    with contextlib.nullcontext() if native else _backend._without_native():
        for shots in (1, 300, 3000):
            plain, state, _ = rows([0] * len(constants), shots)
            want = [((own.astype(object) + shift) % q).astype(np.int64) for own, shift in zip(plain, shifts)]
            for dtype in types:
                parts, own_state, program = rows(constants, shots, dtype=dtype)
                assert own_state == state and all(own.dtype == dtype and (own == right).all() for own, right in zip(parts, want))
            # The kept plan, and chunks.
            for chunk in (None, 77):
                seeded(4)
                again = program.sample_detectors(shots, chunk_size=chunk)
                assert all((own == right).all() for own, right in zip(again, want))
            if q == 2:
                parts, _, _ = rows(constants, shots, bit_packed=True)
                assert all((own == np.packbits(right.astype(np.uint8), axis=1, bitorder="little")).all()
                           for own, right in zip(parts, want))
        # The outcomes have no constants.
        seeded(4)
        records = Program(circuit(constants)).sample_measurements(50)
        seeded(4)
        assert (records == Program(circuit([0] * len(constants))).sample_measurements(50)).all()


@pytest.mark.parametrize("q", (2, 3, 127, 131, 251, 256, 257, 32749, 65521, 65537, 2147483629))
def test_constants_are_added_by_rows_and_by_columns(q, monkeypatch):
    """Few constants are added column by column and many row by row, to all values up to q - 1 in every type."""
    rng = np.random.default_rng(q)
    for count in (1, 3, 40, 300):
        circuit = Circuit(1, q)
        circuit.add_gate("M", 0)
        constants = np.zeros(300, dtype=np.int64)
        constants[rng.permutation(300)[:count]] = rng.integers(1, q, count)
        constants[np.flatnonzero(constants)[0]] = q - 1
        for own in constants.tolist():
            circuit.add_gate("DETECTOR", expr=f"rec[-1] + {own}")
        plan = plan_of([circuit], 1, q)
        assert len(plan.constants) == count
        values = rng.integers(0, q, (700, 300))
        values[:3] = [[0], [q - 1], [q // 2]]
        want, empty = (values + constants) % q, np.zeros((700, 0), np.int64)
        for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64):
            if np.iinfo(dtype).max < q - 1:
                continue
            for size in (1, 1 << 20):       # one row at a time, and all of them
                monkeypatch.setattr("sdim._frame_forward._ROWS_BYTES", size)
                out = values.astype(dtype)
                plan.add_constants((out, empty.astype(dtype)), False)
                assert out.dtype == dtype and (out == want).all()
        if q == 2:
            out = np.packbits(values.astype(np.uint8), axis=1, bitorder="little")
            plan.add_constants((out, empty.astype(np.uint8)), True)
            assert (out == np.packbits(want.astype(np.uint8), axis=1, bitorder="little")).all()


@pytest.mark.parametrize("q", (2, 3, 131, 257, 2147483629))
def test_steps_of_rows_with_constants_do_not_matter(q, monkeypatch):
    monkeypatch.setattr("sdim._frame_forward._THREAD_NS", 1)        # so that a few shots use several threads
    circuit = Circuit(4, q)
    for _ in range(5):
        circuit.add_gates("N1", [0, 1, 2, 3], noise_channel="d", prob=0.2)
        circuit.add_gates("M", [0, 1, 2, 3])
    linear = copy.deepcopy(circuit)
    for k in range(40):
        name = "LOGICAL_OBSERVABLE" if k % 4 == 3 else "DETECTOR"
        circuit.add_gate(name, expr=f"rec[-{k % 20 + 1}] + {k}")
        linear.add_gate(name, expr=f"rec[-{k % 20 + 1}]")
    plan, without = plan_of([circuit], 4, q), plan_of([linear], 4, q)
    shifts = np.arange(40) % q
    shifts = shifts[np.arange(40) % 4 != 3], shifts[3::4]
    dtype = np.min_scalar_type(q - 1)
    for own in (dtype, np.dtype(np.int64)):
        for first, count in ((0, 9000), (700, 5000), (4095, 3)):
            def rows(plan, own=own, first=first, count=count):
                source = ForwardShots(plan, 5, 10000)
                outs = tuple(np.zeros((count, width), own) for width in (30, 10))
                source.fill((first, count), outs, False, 3)
                return outs
            want = [(part.astype(np.int64) + shift) % q for part, shift in zip(rows(without), shifts)]
            for step in (512, 4096):
                monkeypatch.setattr("sdim._frame_forward._CONSTANT_SHOTS", step)
                assert all((part == right).all() for part, right in zip(rows(plan), want))


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("native", (True, False))
@pytest.mark.parametrize("as_list", (False, True))
def test_a_plan_lists_the_detectors_that_are_not_linear(q, native, as_list):
    def circuit(product):
        out = Circuit(2, q)
        out.add_gates("N1", [0, 1], noise_channel="f", prob=0.5)
        out.add_gates("M", [0, 1])
        for name, expr in (("DETECTOR", "rec[-1]"), ("DETECTOR", product), ("LOGICAL_OBSERVABLE", "rec[-2] + 1"),
                           ("LOGICAL_OBSERVABLE", product), ("DETECTOR", "rec[-2]"), ("DETECTOR", product)):
            out.add_gate(name, expr=expr)
        if as_list:
            assert out.operations
        return out
    plan = plan_of([circuit("rec[-1] * rec[-2] + 1")], 2, q, use_native=native)
    assert plan.odd == [(False, 1), (True, 1), (False, 3)] and plan.widths == (4, 2)
    assert plan.extra == 2
    # The other columns are those of the circuit with an empty sum in the place of the product.
    other = plan_of([circuit("0")], 2, q, use_native=native)
    assert other.odd == [] and other.extra == 0
    rows = []
    for own in (plan, other):
        outs = np.zeros((900, 4), np.int64), np.zeros((900, 2), np.int64)
        source = ForwardShots(own, 3, 900)
        source.fill(source.next(900), outs, False)
        rows.append(np.concatenate(outs, axis=1))
    linear = [0, 2, 4]
    assert (rows[0][:, linear] == rows[1][:, linear]).all() and rows[0][:, linear].any(axis=0).all()
    product = (rows[0][:, 0] * rows[0][:, 2] + 1) % q
    assert all((rows[0][:, k] == product).all() for k in (1, 3, 5))
    # A record that does not exist is refused, also in a product.
    for expr in ("rec[-1] * rec[-3]", "rec[-3] + 1"):
        assert plan_of([circuit(expr)], 2, q, use_native=native) is None


def test_what_the_other_sampler_refuses_is_refused_the_same_way(monkeypatch):
    def outside():
        circuit = Circuit(2, 3)
        circuit.add_gate("H", 1)
        circuit.operations[0].qudit_index = 5
        return circuit

    def no_record():
        circuit = Circuit(2, 3)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        return circuit

    def magic():
        circuit = Circuit(2, 3)
        circuit.add_gate("T", 0)
        return circuit

    def bad_table():
        circuit = Circuit(1, 3)
        circuit.add_gate("N1", 0, pauli_probs={"X": 0.5})
        circuit.operations[0].params["pauli_probs"][1, 0] = 3.0
        return circuit

    for make in (outside, no_record, magic, bad_table):
        messages = []
        for on in ("1", "0"):
            monkeypatch.setattr(_streams, "EVENTS", on == "1")
            with pytest.raises((ValueError, IndexError)) as error:
                Program(make()).sample_detectors(3)
            messages.append((error.type, str(error.value)))
        assert messages[0] == messages[1]


def test_initial_tableaus():
    """A basis state takes the forward sampler and starts the reference shot. Other states are left to the tableau."""
    circuit = Circuit(2, 3)
    circuit.add_gate("X", 0)
    circuit.add_gates("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[0]")
    start = ExtendedTableau(2, 3)
    for name in ("x_block", "z_block"):
        assert getattr(start, name).shape[0] == 2
    first = Circuit(2, 3)
    first.add_gate("X", 1)
    before = Program(first)
    before.simulate()
    program = Program(circuit, before.stabilizer_tableau)
    program.sample_detectors(3)
    before.stabilizer_tableau.phase_vector[:] = 0      # the call has its own copy
    assert [v for own in outcomes(program) for v, _ in own] == [1, 1]
    plus = Circuit(2, 3)
    plus.add_gate("H", 0)
    before = Program(plus)
    before.simulate()
    program = Program(circuit, before.stabilizer_tableau)
    assert len(np.unique(program.sample_detectors(200)[0])) == 3


def test_several_circuits_and_negative_qudits():
    q = 3
    first, second = Circuit(3, q), Circuit(2, q)
    first.add_gate("N1", -1, noise_channel="f", prob=0.4)
    first.add_gate("M", -1)
    second.add_gate("CNOT", -1, 0)
    second.add_gate("M", 0)
    second.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    program = Program(first)
    program.append_circuit(second)
    joined = Circuit(3, q)
    joined.add_gate("N1", 2, noise_channel="f", prob=0.4)
    joined.add_gate("M", 2)
    joined.add_gate("CNOT", 2, 0)
    joined.add_gate("M", 0)
    joined.add_gate("DETECTOR", expr="rec[1] + rec[0]")
    seeded(2)
    got = program.sample_detectors(300)[0]
    seeded(2)
    assert (Program(joined).sample_detectors(300)[0] == got).all() and got.any()


def test_the_switch_is_read_at_each_call(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", False)
    from sdim.program import _frame_forward
    program = Program(random_circuit(3, 1))
    assert _frame_forward(program) is None
    monkeypatch.setattr(_streams, "EVENTS", True)
    assert _frame_forward(program) is not None


def test_a_call_for_a_few_shots_gives_what_a_long_way_gives(monkeypatch):
    """The arrays, the state of both generators and the reference shot."""
    from sdim import program as module

    for q in (2, 3, 7):
        for shots in (1, 5, 64, 200, 512):
            for options in ({}, dict(dtype="auto"), dict(dtype=np.uint16), dict(bit_packed=True))[:4 if q == 2 else 3]:
                found = []
                for few in (512, 0):
                    monkeypatch.setattr(module, "_FEW_SHOTS", few)
                    seeded(shots)
                    program = Program(random_circuit(q, 5))
                    program.sample_detectors(3)     # whose reference shot nobody reads
                    det, obs = program.sample_detectors(shots, **options)
                    after = int(np.random.randint(1 << 60, dtype=np.int64)), random.random()
                    found.append((det.dtype, obs.dtype, det.tolist(), obs.tolist(), after, outcomes(program)))
                assert found[0] == found[1]


@pytest.mark.parametrize("q", [2, 3, 4, 6, 7, 257, 65537])
def test_later_calls_around_the_limits_of_the_short_way_give_what_the_long_way_gives(monkeypatch, q):
    """Detectors and records of first and later calls: the arrays, the state of both generators and the reference shot."""
    from sdim import program as module

    calls = [(name, shots, options) for shots in (512, 513, 1000, 1024, 2048, 4096, 4097)
             for name in ("sample_detectors", "sample_measurements")
             for options in ({}, dict(dtype="auto"), dict(bit_packed=True))[:3 if q == 2 else 2]]
    for case in range(3):
        if q in (4, 6):
            circuit = Circuit(3, q)
            rng = random.Random(case)
            for _ in range(30):
                gate = rng.choice(["H", "P", "CNOT", "M", "N1"])
                circuit.add_gate(gate, *rng.sample(range(3), 2 if gate == "CNOT" else 1),
                                 **({"prob": 0.2, "noise_channel": "d"} if gate == "N1" else {}))
            names = ("sample_measurements",)
        else:
            circuit, names = random_circuit(q, case), ("sample_detectors", "sample_measurements")
        found = []
        for more in (4096, 0):
            monkeypatch.setattr(module, "_MORE_SHOTS", more)
            for first in (0, 3):                    # as the first call of a program, and as a later one
                rows = []
                for name, shots, options in calls:
                    if name not in names:
                        continue
                    seeded(shots)
                    program = Program(circuit)
                    if first:
                        getattr(program, name)(first)
                        seeded(shots)
                    arrays = getattr(program, name)(shots, **options)
                    arrays = arrays if type(arrays) is tuple else (arrays,)
                    after = int(np.random.randint(1 << 60, dtype=np.int64)), random.random()
                    rows.append(([(a.dtype, a.shape, a.tobytes()) for a in arrays], after, outcomes(program)))
                found.append(rows)
        assert found[0] == found[2] and found[1] == found[3]


def test_the_short_way_takes_more_shots_only_for_small_outputs(monkeypatch):
    from sdim import _frame_forward, _measurement_records

    if _frame_forward._small_calls() is None:
        pytest.skip("the short way needs the extension and NumPy 1.24")
    program = Program(from_stim("R 0 1\nREPEAT 9 {\nDEPOLARIZE1(0.1) 0 1\nCX 0 1\nMR 1\nDETECTOR rec[-1]\n}\n"))
    program.sample_detectors(3)
    program.sample_measurements(3)
    taken = []
    for module, name in ((_frame_forward, "few_detectors"), (_measurement_records, "few_records")):
        def told(*args, _made=getattr(module, name), **options):
            rows = _made(*args, **options)
            taken.append(rows is not None)
            return rows
        monkeypatch.setattr(module, name, told)
    for small in (1 << 20, 0):
        monkeypatch.setattr(_frame_forward, "_SMALL_BYTES", small)
        monkeypatch.setattr(_measurement_records, "_SMALL_BYTES", small)
        for shots in (512, 600, 4096, 4097):
            program.sample_detectors(shots, dtype="auto")
            monkeypatch.setattr("sdim.program._RECORD_CALLS", None)         # which answers calls of a few shots before that
            program.sample_measurements(shots, dtype="auto")
        assert taken == ([True, True] * 3 if small else [True, True] + [False, False] * 2)
        taken.clear()


@pytest.mark.skipif(not hasattr(np.random, "set_bit_generator"), reason="NumPy 1.24 brought it")
def test_the_seed_is_what_randint_draws_from_any_generator():
    from sdim._frame_forward import _draw_seed

    old = np.random.get_bit_generator()
    try:
        for generator in (np.random.MT19937(5), np.random.PCG64(5), np.random.Philox(5)):
            np.random.set_bit_generator(generator)
            state = generator.state
            np.random.random(3)
            expected = [int(np.random.randint(0, 2 ** 64, dtype=np.uint64)) for _ in range(4)]
            generator.state = state
            np.random.random(3)
            assert [_draw_seed() for _ in range(4)] == expected
    finally:
        np.random.set_bit_generator(old)


def test_the_seed_is_what_randint_draws():
    from sdim._frame_forward import _draw_seed

    for seed in range(20):
        np.random.seed(seed)
        np.random.random(seed)
        np.random.randint(5)
        state = np.random.get_state()
        expected = [int(np.random.randint(0, 2 ** 64, dtype=np.uint64)) for _ in range(4)]
        np.random.set_state(state)
        assert [_draw_seed() for _ in range(4)] == expected


@pytest.mark.parametrize("q", (2, 3, 5, 7))
@pytest.mark.parametrize("form", ("array", "list", "pauli_probs", "pauli_probs of N1"))
@pytest.mark.parametrize("active", (False, True))
@pytest.mark.parametrize("native", (True, False))
def test_a_table_that_starts_or_stops_to_fire_is_seen(q, form, active, native):
    if form.startswith("pauli_probs"):
        key = (1, 0) if form.endswith("N1") else (1, 0, 1, 0)
        table = {key: 1.0}      # the circuit keeps this dict, but not one with a 0
        circuit = Circuit(2, q)
        circuit.add_gate(*(("N1", 0) if len(key) == 2 else ("N2", 0, 1)), pauli_probs=table)

        def turn(on):
            table[key] = float(on)
    else:
        def values(on):
            out = np.zeros(q ** 4)
            out[-1 if on else 0] = 1.0
            return out

        table = values(active) if form == "array" else values(active).tolist()
        circuit = Circuit(2, q)
        circuit.add_gate("N2", 0, 1, prob_dist=table)

        def turn(on):
            table[:] = values(on) if form == "array" else values(on).tolist()
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    with contextlib.nullcontext() if native else _backend._without_native():
        program = Program(circuit)
        for on in (active, not active, active):
            turn(on)
            for shots in (3, 3, 300):
                assert (program.sample_detectors(shots)[0] != 0).all() if on else not program.sample_detectors(shots)[0].any()


@pytest.mark.parametrize("q", (3, 5))
@pytest.mark.parametrize("native", (True, False))
def test_a_number_in_an_array_that_changes_is_seen(q, native):
    prob, factor = np.array(0.0), np.array(1)
    circuit = Circuit(1, q)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.5)
    circuit.add_gate("MUL", 0, a=factor)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("RESET", 0)
    circuit.add_gate("N1", 0, noise_channel="f", prob=prob)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    with contextlib.nullcontext() if native else _backend._without_native():
        program = Program(circuit)
        for change in (lambda: None, lambda: prob.fill(1.0), lambda: factor.fill(2), lambda: prob.fill(0.0)):
            change()
            for _ in range(3):
                seeded(1)
                own = program.sample_detectors(200)[0]
                seeded(1)
                assert (own == Program(circuit).sample_detectors(200)[0]).all()
                assert own[:, 1].any() == bool(prob)


@pytest.mark.parametrize("q", (2, 3))
def test_a_change_of_a_circuit_that_is_a_list_or_has_a_table_is_seen(q):
    """The plan is kept between calls, and made again after any change."""
    def fresh():
        circuit = Circuit(2, q)
        circuit.add_gate("N1", 0, pauli_probs={"X": 1.0})
        circuit.add_gate("N1", 1, noise_channel="f", prob=0.0)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        circuit.add_gate("M", 1)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        return circuit

    for listed in (False, True):
        circuit = fresh()
        table = circuit.operations[0].params if listed else None
        program = Program(circuit)
        for _ in range(4):
            det, _ = program.sample_detectors(3)
            assert (det == [1, 0]).all()
        if listed:
            assert program.__dict__["_forward_plan"][1] is not None     # the third call took it
            table["pauli_probs"] = {"X": 0.0}
            for _ in range(3):
                assert not program.sample_detectors(3)[0].any()
            circuit.operations[2].qudit_index = 1
            circuit.operations[4].qudit_index = 0
            table["pauli_probs"] = {"X": 1.0}
            for _ in range(3):
                assert (program.sample_detectors(3)[0] == [0, 1]).all()
        circuit.add_gate("X", 0)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        for _ in range(3):
            assert program.sample_detectors(3)[0].shape == (3, 3)


@pytest.mark.parametrize("q", [2, 3, 257])
@pytest.mark.parametrize("sizes", [(1, 9), (5, 63), (64, 64), (65, 1), (130, 65), (0, 9), (9, 0)])
def test_rows_from_a_table_for_every_size_and_chunk(q, sizes):
    """Detectors and observables on both sides of a multiple of 64, and runs that start inside a tile of the stream."""
    # With gcc's AddressSanitizer and _GLIBCXX_SANITIZE_VECTOR this finds a read past the row buffer. A pointer in front of the
    # buffer that is only used with an offset is not reported by gcc's UndefinedBehaviorSanitizer.
    qudits = 3
    circuit = Circuit(qudits, q)
    for _ in range(12):
        for i in range(qudits):
            circuit.add_gate("N1", i, noise_channel="fpd"[i], prob=0.02)
        circuit.add_gate("N2", 0, 1, prob=0.03)
        for i in range(qudits):
            circuit.add_gate("M", i)
    for name, size in zip(("DETECTOR", "LOGICAL_OBSERVABLE"), sizes):
        for k in range(size):
            circuit.add_gate(name, expr=f"rec[{-1 - k % 36}] + {q - 1}*rec[{-1 - (7 * k + 3) % 36}]")
    shots = 700
    for options in (dict(), dict(dtype=np.uint16), dict(dtype=np.uint32), dict(dtype="auto"), dict(bit_packed=True))[:5 if q == 2 else 4]:
        seeded(3)
        whole = Program(circuit).sample_detectors(shots, **options)
        assert [len(part) for part in whole] == [shots, shots] and any(part.any() for part in whole)
        for chunk in (1, 3, 100):
            seeded(3)
            parts = list(Program(circuit).iter_detectors(shots, chunk_size=chunk, **options))
            for k in range(2):
                assert (np.concatenate([part[k] for part in parts]) == whole[k]).all()


# Each way to write the parameters of a gate, the plainest first. The ways of one list mean the same.
WAYS = {
    "N1": [[dict(noise_channel="d", prob=0.01), {}, dict(prob=0.01), dict(channel="d"), dict(pauli_probs=None)],
           [dict(noise_channel="f", prob=0.3), dict(channel="f", prob=0.3)],
           [dict(noise_channel="p", prob=0.3), dict(channel="p", prob=0.3)],
           [dict(pauli_probs={(1, 0): 0.2, (0, 1): 0.3}), dict(pauli_probs={"X": 0.2, "Z": 0.3})]],
    "N2": [[dict(prob=0.01), {}, dict(prob_dist=None), dict(pauli_probs=None)],
           [dict(prob_dist=[0.5, *[0] * 26, 0.5, *[0] * 53])],
           [dict(pauli_probs={(1, 0, 0, 1): 0.4}), dict(pauli_probs={"X,Z": 0.4})]],
    "MUL": [[dict(a=2), dict(scalar=2), dict(a=2, scalar=1), dict(a="2"), dict(scalar=np.int64(-1)), dict(scalar=5)]],
    "DETECTOR": [[dict(expr="rec[-1] - rec[-2]")], [dict(expr="0"), {}]],
    "LOGICAL_OBSERVABLE": [[dict(expr="rec[-1] - rec[-2]")], [dict(expr="0"), {}]],
}


def one_gate(name, params, arg_count, as_list, noise=True):
    """A circuit at q = 3 with the gate among gates that let its action and its noise through to the records."""
    circuit = Circuit(2, 3)
    for k in (0, 1):
        circuit.add_gate("X", k)
        circuit.add_gate("M", k)
        if noise:
            circuit.add_gate("N1", k, noise_channel="d", prob=0.2)
    circuit.add_gate(name, *range(arg_count), **params)
    for name_ in ("M", "M_X"):
        for k in (0, 1):
            circuit.add_gate(name_, k)
            circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
    if as_list:
        assert circuit.operations       # which turns the arrays of the circuit into a list
    return circuit


def samples(circuit):
    seeded(5)
    det, obs = Program(circuit).sample_detectors(300)
    seeded(5)
    return det.tolist(), obs.tolist(), Program(circuit).sample_measurements(300).tolist()


@pytest.mark.parametrize("as_list", (False, True))
def test_every_name_of_a_gate_and_of_a_parameter(as_list, monkeypatch):
    gates = GateData(3)
    read = {name: gate for name, gate in gates.gateMap.items() if gate.gate_id <= 22}
    assert set(WAYS) == set(read) & (set(_GATE_PARAMS) | {name for name, gate in read.items() if gate.defaults})
    for name in set(WAYS) & set(_GATE_PARAMS):
        assert {key for ways in WAYS[name] for way in ways for key in way} >= _GATE_PARAMS[name]
    for name, gate in read.items():
        names = [name, *(alias for alias, primary in gates.aliasMap.items() if primary == name)]
        for ways in WAYS.get(name, [[{}]]):
            expected = None
            for written, way in [(name, way) for way in ways] + [(alias, ways[0]) for alias in names[1:]]:
                assert plan_of([one_gate(written, way, gate.arg_count, as_list)], 2, 3) is not None, (written, way)
                found = samples(one_gate(written, way, gate.arg_count, as_list))
                expected = expected or found
                assert found == expected, (written, way)
        if name not in ("N1", "N2"):
            # Without noise the detectors have no random part, and the default sampler gives the same.
            quiet = [one_gate(written, way, gate.arg_count, as_list, False) for written in names for way in WAYS.get(name, [[{}]])[0]]
            with monkeypatch.context() as patch:
                rows = [Program(circuit).sample_measurements(5)[:, :2].tolist() for circuit in quiet]
                patch.setattr(_streams, "EVENTS", False)
                assert rows == [Program(circuit).sample_measurements(5)[:, :2].tolist() for circuit in quiet]


@pytest.mark.parametrize("params", (None, {}, {"a": None}, {"a": 3}, {"a": "x"}, {"a": float("inf")}, {"a": None, "scalar": 2}))
def test_a_scalar_changed_by_hand_gets_the_message_of_the_default_sampler(params, monkeypatch):
    messages = []
    for switch in ("1", "0"):
        monkeypatch.setattr(_streams, "EVENTS", switch == "1")
        circuit = one_gate("MUL", dict(a=2), 1, True)
        circuit.operations[6].params = params
        with pytest.raises((ValueError, OverflowError)) as error:
            Program(circuit).sample_measurements(4)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("channel", ("2", "x", "", "dd", None, 2))
@pytest.mark.parametrize("name", ("N1", "N2"))
def test_a_channel_changed_by_hand_is_treated_as_by_the_default_sampler(name, channel, monkeypatch):
    answers = []
    for switch in ("1", "0"):
        monkeypatch.setattr(_streams, "EVENTS", switch == "1")
        circuit = one_gate(name, dict(prob=0.5), 1 if name == "N1" else 2, True)
        circuit.operations[6].params["noise_channel"] = channel
        try:
            answers.append(Program(circuit).sample_measurements(4).shape)
        except ValueError as error:
            answers.append(str(error))
    assert answers[0] == answers[1] and (type(answers[0]) is str) == (name == "N1")


def changing_circuit(q):
    circuit = Circuit(2, q)
    circuit.add_gate("X", [0, 1])
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.3)
    circuit.add_gate("MUL", 1, a=1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    return circuit


def assert_as_new(program, circuit, method):
    seeded(3)
    got = getattr(program, method)(50)
    seeded(3)
    expected = getattr(Program(circuit), method)(50)
    assert all((a == b).all() for a, b in zip(got, expected, strict=True))


@pytest.mark.skipif(_backend._native() is None, reason="Programs keep circuits as stores with the extension")
@pytest.mark.parametrize("method", ("sample_detectors", "sample_measurements"))
@pytest.mark.parametrize("asked", ("before", "between", "after"))
def test_params_of_an_open_circuit_changed_in_place(method, asked):
    """A dict of params that was asked for before, between or after the calls belongs to its owner, who can change it."""
    circuit = changing_circuit(5)
    store = operations_of(circuit)
    program = Program(circuit)

    def ask():
        return [block[4] for block in store.blocks if block[2] in (17, 22)]
    found = ask() if asked == "before" else None
    assert_as_new(program, circuit, method)
    if asked == "between":
        found = ask()
        assert_as_new(program, circuit, method)
    assert_as_new(program, circuit, method)
    noise, scalar = found or ask()
    for prob, a in ((1.0, 1), (0.0, 1), (0.5, 2), (0.5, 3)):
        noise["prob"], scalar["a"] = prob, a
        for _ in range(3):
            assert_as_new(program, circuit, method)
    assert operations_of(circuit) is store and not store.closed


@pytest.mark.skipif(_backend._native() is None, reason="Programs keep circuits as stores with the extension")
def test_calls_keep_the_plan_of_an_open_circuit(monkeypatch):
    made = []

    def count(*args, **kwargs):
        made.append(1)
        return plan_of(*args, **kwargs)
    monkeypatch.setattr("sdim._frame_forward.plan_of", count)
    for order in ((1, 50, 1, 3000), (3000, 1, 50)):
        program = Program(changing_circuit(3))
        program.sample_detectors(order[0])
        # A small first call makes its plan in the extension, if NumPy has get_bit_generator. The others make it with plan_of.
        first, made[:] = made[:], []
        assert len(first) == (order[0] == 3000 or not hasattr(np.random, "get_bit_generator"))
        plan = program.__dict__["_forward_plan"][1]
        for shots in order[1:]:
            program.sample_detectors(shots)
            assert program.__dict__["_forward_plan"][1] is plan and not made
    # A constant is read in the first two calls.
    circuit = changing_circuit(3)
    circuit.add_gate("DETECTOR", expr="rec[-1] + 1")
    program = Program(circuit)
    program.sample_detectors(1)
    program.sample_detectors(1)
    made.clear()
    for shots in (1, 50, 1, 3000):
        program.sample_detectors(shots)
    assert not made


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("native", (True, False))
@pytest.mark.parametrize("as_list", (False, True))
@pytest.mark.parametrize("shots", (1, 700))
@pytest.mark.parametrize("other", ("rec[-1]) + (rec[-1]", "rec[-1]) * (rec[-1]"))
def test_a_refusal_is_kept(q, native, as_list, shots, other, monkeypatch):
    """A circuit that is left to the other sampler is read in the first calls only, and again after any change."""
    read = []

    def left(plan):
        return plan is None

    def count(*args, **kwargs):
        read.append(plan_of(*args, **kwargs))
        return read[-1]
    monkeypatch.setattr("sdim._frame_forward.plan_of", count)
    with contextlib.nullcontext() if native else _backend._without_native():
        for table in (False, True):
            circuit = Circuit(2, q)
            circuit.add_gate("N1", 0, **({"pauli_probs": {"X": 1.0}} if table else {"noise_channel": "f", "prob": 1.0}))
            circuit.add_gate("M", 0)
            circuit.add_gate("DETECTOR", expr=other)
            if as_list:
                assert circuit.operations
            program = Program(circuit)

            def rows(program=program):
                seeded(5)
                return program.sample_detectors(shots)[0]
            before = [rows() for _ in range(3)]
            seeded(5)
            record = Program(circuit).sample_measurements(shots)
            want = record * record % q if "*" in other else record + record     # only the last term is reduced
            assert all((own == want).all() for own in before)
            assert read and left(read[-1])
            read.clear()
            assert (rows() == before[0]).all() and not read
            # Changed in place, the circuit can be read now, and then again not.
            params = circuit.operations[2].params
            for expr, refused in (("rec[-1]", False), (other, True), ("rec[-1]", False)):
                params["expr"] = expr
                read.clear()
                for _ in range(4):
                    assert (rows() == rows(Program(circuit))).all()
                assert all(left(plan) == refused for plan in read)
            if table:
                assert rows().all()
                circuit.operations[0].params["pauli_probs"] = {"X": 0.0}
                assert not rows().any()
            # A gate added to a refused circuit.
            params["expr"] = other
            assert (rows() == rows(Program(circuit))).all()
            circuit.add_gate("DETECTOR", expr="rec[-1]")
            for _ in range(3):
                assert rows().shape == (shots, 2)


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("native", (True, False))
@pytest.mark.parametrize("as_list", (False, True))
def test_identity_outside_the_qudits(q, native, as_list):
    def circuit(qudit):
        out = Circuit(3, q)
        out.add_gate("I", qudit)
        out.add_gate("M", 0)
        out.add_gate("DETECTOR", expr="rec[-1]")
        if as_list:
            assert out.operations
        return out
    with contextlib.nullcontext() if native else _backend._without_native():
        for qudit in (7, 3, -4):
            for method in ("sample_detectors", "sample_measurements"):
                program = Program(circuit(qudit))
                for shots in (2, 700):
                    with pytest.raises(IndexError, match=f"I acts on qudit {qudit}, but the program has 3 qudits"):
                        getattr(program, method)(shots)
        for qudit in (0, 2, -1, -3):
            assert plan_of([circuit(qudit)], 3, q, use_native=native) is not None
            assert not Program(circuit(qudit)).sample_detectors(2)[0].any()


@pytest.mark.parametrize("method", ("sample_detectors", "sample_measurements"))
@pytest.mark.parametrize("as_list", (False, True))
@pytest.mark.parametrize("after", (False, True))
def test_a_gate_added_while_the_plan_is_made(method, as_list, after, monkeypatch, records_of_frames):
    """The next call has the gate that came just before or just after the circuit was read."""
    circuit = changing_circuit(3)
    if as_list:
        assert circuit.operations
    program = Program(circuit)

    def add():
        circuit.add_gate("X", 0)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")

    reads = []
    shots = 3000 if method == "sample_detectors" else 50        # small calls for detectors have another way to a plan

    # Records of a circuit that is a store come from its object, whose plan is that of the circuit it was read from.
    of_object = method == "sample_measurements" and not as_list and _runs_objects()
    name = "sdim._circuit_core.held_core" if of_object else "sdim._frame_forward.plan_of"
    make = _circuit_core.held_core if of_object else plan_of

    def read(*args, **kwargs):
        reads.append(1)
        monkeypatch.setattr(name, make)
        if not after:
            add()
        made = make(*args, **kwargs)
        if after:
            add()
        return made
    for _ in range(2):
        getattr(program, method)(shots)
    circuit.add_gate("X", 1)
    monkeypatch.setattr(name, read)
    rows = getattr(program, method)(shots)
    if method == "sample_measurements":
        assert rows.shape == (shots, 2 if after else 3)
    assert reads
    for _ in range(3):
        assert_as_new(program, circuit, method)


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("way", ("events", "without the extension", "simulate"))
def test_the_law_of_products_that_are_random_without_noise(q, way, monkeypatch):
    """
    The joint counts of two products and a linear detector against their exact probabilities. Outcomes 0 and 1 are uniform,
    outcome 2 is outcome 0 plus the shifts that the noise puts on qudits 0 and 2.
    """
    prob, shots = 0.3, 60000
    circuit = Circuit(3, q)
    circuit.add_gates("H", [0, 1])
    circuit.add_gate("CNOT", 0, 2)
    circuit.add_gates("N1", [0, 1, 2], noise_channel="d", prob=prob)
    circuit.add_gates("M", [0, 1, 2])
    for expr in ("rec[-1] * rec[-2]", "rec[-3] ** 2 + rec[-2]", "rec[-1] - rec[-3]"):
        circuit.add_gate("DETECTOR", expr=expr)
    # q of the q^2 - 1 errors have a given shift other than 0.
    one = np.full(q, prob * q / (q * q - 1))
    one[0] = 1 - one[1:].sum()
    law = np.zeros((q, q, q))
    for first, second, x0, x2 in itertools.product(range(q), repeat=4):
        third = (first + x2) % q
        noisy = (first + x0) % q
        law[third * second % q, (noisy * noisy + second) % q, (third - noisy) % q] += one[x0] * one[x2] / q ** 2
    monkeypatch.setattr(_streams, "EVENTS", way != "simulate")
    with _backend._without_native() if way == "without the extension" else contextlib.nullcontext():
        seeded(12)
        if way == "simulate":
            _, (det, _) = Program(circuit).simulate(shots=shots + 1, raw_detector_output=True)
            det = np.asarray(det).T
        else:
            det, _ = Program(circuit).sample_detectors(shots)
    assert det.shape == (shots, 3)
    counts = np.bincount(det @ [q * q, q, 1], minlength=q ** 3).reshape(law.shape)
    assert not counts[law == 0].any()
    want = law[law > 0] * len(det)
    assert want.min() > 5
    chi = ((counts[law > 0] - want) ** 2 / want).sum()
    free = want.size - 1
    assert abs(chi - free) < 5 * np.sqrt(2 * free) + 5


def hand_made(q):
    """Circuits whose records are fixed, have a sign, or are tied by an offset, with products of them."""
    def make(gates, *expressions):
        circuit = Circuit(2, q)
        for name, *qudits in gates:
            circuit.add_gate(name, *qudits)
        circuit.add_gates("M", [0, 1])
        for expr in expressions:
            circuit.add_gate("DETECTOR", expr=expr)
        return circuit
    products = "rec[-1] * rec[-2]", "rec[-1] ** 2", "rec[-2] ** 2 + rec[-1]"
    return [make([("X", 0), ("H", 1)], *products),
            make([("H", 0), ("Z", 0), ("H", 0), ("H", 1)], *products),
            make([("H", 0), ("CNOT", 0, 1), ("X", 1)], *products),
            make([("H", 0), ("CNOT", 0, 1), ("X_INV", 1), ("X_INV", 0)], *products)]


def random_products(q, seed):
    """A circuit of test_frame_draws with X and Z gates between its gates, and with products and powers of its records."""
    rng = random.Random(seed)
    plain = random_circuit(q, seed, n=3, length=14, detectors=0)
    circuit = Circuit(3, q)
    records = 0
    for gate in plain.operations:
        records += gate.name in ("M", "M_X")
        circuit.add_gate(gate.name, gate.qudit_index, *(() if gate.target_index is None else (gate.target_index,)), **(gate.params or {}))
        if rng.random() < 0.5:
            circuit.add_gate(rng.choice(("X", "Z", "X_INV", "Z_INV")), rng.randrange(3))
    a, b, c = (rng.randrange(records) for _ in range(3))
    for expr in (f"rec[{a}] * rec[{b}]", f"rec[{b}] ** 2 + rec[{c}] + 1", f"rec[{a}] - 2 * rec[{c}]"):
        circuit.add_gate("DETECTOR", expr=expr)
    return circuit


@pytest.mark.parametrize("q", (2, 3, 5, 2147483629))
def test_products_have_the_joint_law_of_the_other_samplers(q, monkeypatch):
    """The joint counts of all columns against those of simulate and of the default sample_detectors."""
    shots = 20000

    def cells(det):
        # Every value at a small q, else 0 and the two halves of the rest.
        parts = det if q <= 5 else (det > 0).astype(np.int64) + (det > q // 2)
        return parts @ [25, 5, 1]
    seen = 0
    for number, circuit in enumerate((*hand_made(q), *(random_products(q, seed) for seed in range(30)))):
        monkeypatch.setattr(_streams, "EVENTS", True)
        plan = plan_of([circuit], circuit.num_qudits, q)
        seen += plan is not None and bool(plan.odd)
        seeded(100 + number)
        counts = [np.bincount(cells(Program(circuit).sample_detectors(shots)[0]), minlength=125)]
        monkeypatch.setattr(_streams, "EVENTS", False)
        seeded(200 + number)
        counts.append(np.bincount(cells(Program(circuit).sample_detectors(shots)[0]), minlength=125))
        seeded(300 + number)
        _, (det, _) = Program(circuit).simulate(shots=shots + 1, raw_detector_output=True)
        counts.append(np.bincount(cells(np.asarray(det).T), minlength=125))
        for other in counts[1:]:
            total = counts[0] + other
            kept = total >= 20
            a, b = (np.append(own[kept], own[~kept].sum()) for own in (counts[0], other))
            total = np.maximum(a + b, 1)
            chi, free = ((a - b) ** 2 / total).sum(), len(a) - 1
            assert abs(chi - free) < 6 * np.sqrt(2 * free + 1) + 6 or chi < free, (number, chi, free)
    assert seen >= 30


@pytest.mark.parametrize("q", (3, 5, 65537))
@pytest.mark.parametrize("dtype", (np.int64, np.int32))
@pytest.mark.parametrize("shots", (1, 5000))
def test_other_functions_beside_many_constants(q, dtype, shots):
    """A column with a floor division, whose value is taken mod q at the end, next to columns that get a constant."""
    circuit = Circuit(2, q)
    circuit.add_gates("H", [0, 1])
    circuit.add_gates("M", [0, 1])
    for k in range(60):
        circuit.add_gate("DETECTOR", expr=f"rec[-1] + {k % q}")
        circuit.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-2] + {k % q}")
    circuit.add_gate("DETECTOR", expr="rec[-1] // 2 + 9 * rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] // 2 - 4")
    seeded(8)
    det, obs = Program(circuit).sample_detectors(shots, dtype=dtype)
    a, b = det[:, 0].astype(np.int64), obs[:, 0].astype(np.int64)
    constants = np.arange(60) % q
    assert (det[:, :60] == (a[:, None] + constants) % q).all() and (obs[:, :60] == (b[:, None] + constants) % q).all()
    assert (det[:, 60] == (a // 2 + 9 * b) % q).all() and (obs[:, 60] == (a // 2 - 4) % q).all()


@pytest.mark.parametrize("q", (2, 3, 7))
def test_equal_tables_share_their_kind_and_a_changed_one_is_read_again(q, monkeypatch):
    """The kind of a table is kept by its contents, with the types of its entries."""
    made = []
    new = _frame_forward._new_table

    def count(*args):
        made.append(args)
        return new(*args)
    monkeypatch.setattr(_frame_forward, "_new_table", count)
    _frame_forward._known_table.cache_clear()

    def circuit(p):
        c = Circuit(1, q)
        for _ in range(20):
            c.add_gate("N1", 0, pauli_probs={"X": p, "Z": 0.25})
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
        return c
    changed = circuit(0.125)
    Program(changed).sample_detectors(3)
    assert len(made) == 1
    for op in changed.operations[:20]:
        op.params["pauli_probs"][1, 0] = 0.5
    seeded(1)
    got = Program(changed).sample_detectors(300)[0]
    seeded(1)
    assert (got == Program(circuit(0.5)).sample_detectors(300)[0]).all() and len(made) == 2
    # 1 and True are equal keys and equal values of a dict, but what the table check says of them can differ.
    answers = []
    for one in (1, True):
        for cleared in (False, True):
            if cleared:
                _frame_forward._known_table.cache_clear()
            table = {(one, 0): 0.5}
            try:
                answers.append(_frame_forward.kind_of({"pauli_probs": table}, False, q))
            except ValueError as error:
                answers.append(str(error))
    assert answers[0] == answers[1] and answers[2] == answers[3]


def _repeated_terms(q, records, rng):
    """The terms of a detector that names records several times: at random, twice, three times, q times, or with sum 0."""
    kind, terms = rng.integers(5), []
    for r in rng.choice(records, size=rng.integers(1, 3), replace=False).tolist():
        if kind == 0:
            terms += [(r, int(c)) for c in rng.integers(1, q, size=rng.integers(1, 5))]
        elif kind < 4:
            terms += [(r, int(rng.integers(1, q)))] * [2, 3, min(q, 40)][kind - 1]
        else:
            c = int(rng.integers(1, q))
            terms += [(r, c), (r, q - c)]
    return [terms[i] for i in rng.permutation(len(terms))]


@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 131, 257, 32749, 65537, 2147483629])
@pytest.mark.parametrize("columns, idle", [(1, 0), (8, 1000), (40, 0), (40, 1000)])       # idle gates make the table pay
def test_columns_that_name_a_record_more_than_once(q, columns, idle, monkeypatch):
    """The detectors and observables are the sums of the records of the same shots, and those of the circuit with its terms added up."""
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    monkeypatch.setattr("sdim._streams.COMPOSITE", True)
    n = 4
    for seed in range(4):
        rng = np.random.default_rng([q, columns, idle, seed])
        one = _repeated_terms(q, n, rng)
        lists = [one if seed % 2 else _repeated_terms(q, n, rng) for _ in range(columns + 1)]     # one text for all, or each its own
        circuits = []
        for joined in (False, True):
            c = Circuit(n + 1, q)
            for a in range(n):
                c.add_gate("N1", a, prob=0.6, noise_channel="d")
            c.add_gate("CNOT", 0, 1)
            c.add_gate("N2", 1, 2, prob=0.5)
            for a in range(n):
                c.add_gate("M", a)
            for _ in range(idle):
                c.add_gate("H", n)
            for k, terms in enumerate(lists):
                if joined:
                    sums = {}
                    for r, v in terms:
                        sums[r] = (sums.get(r, 0) + v) % q
                    terms = [(r, v) for r, v in sums.items() if v] or [(0, 0)]
                c.add_gate("DETECTOR" if k < columns else "LOGICAL_OBSERVABLE", expr=" + ".join(f"{v}*rec[{r - n}]" for r, v in terms))
            circuits.append(c)
        for shots in (10, 2000):
            found = []
            for call in (lambda: Program(circuits[0]).sample_measurements(shots), lambda: Program(circuits[0]).sample_detectors(shots),
                         lambda: Program(circuits[1]).sample_detectors(shots)):
                np.random.seed(seed)
                random.seed(seed)
                found.append(call())
            records = found[0].astype(object)
            want = np.stack([sum((v * records[:, r] for r, v in terms), 0 * records[:, 0]) % q for terms in lists], axis=1).astype(np.int64)
            for detectors, observables in found[1:]:
                assert np.array_equal(np.concatenate([detectors, observables], axis=1), want)
        if isprime(q):
            models = [DetectorErrorModel.from_circuit(c) for c in circuits]
            samples = [np.concatenate(m.compile_sampler(seed=seed).sample(500)[:2], axis=1) for m in models]
            assert str(models[0]) == str(models[1]) and np.array_equal(*samples)


@pytest.mark.parametrize("q", (3, 5, 257, 65537, 2147483629))
def test_long_rows_have_the_values_of_short_ones(q):
    """Rows of 4096 bytes or more go through rows of small values, for all shots of a run and for a part of one."""
    n, rng, made = 600, random.Random(q), []
    circuit = Circuit(n, q)
    circuit.add_gates("H", list(range(0, n, 2)))
    for _ in range(4):
        order = rng.sample(range(n), n)
        for a, b in zip(order[::2], order[1::2]):
            circuit.add_gate("CNOT", a, b)
        circuit.add_gates("N1", list(range(n)), noise_channel="d", prob=0.02)
        circuit.add_gates("M", list(range(n)))
    for a in range(n):
        circuit.add_gate("DETECTOR", expr=f"rec[{a - n}] - rec[{a - 2 * n}]")
    for native in (True, False) if _backend._native() is not None else (False,):
        with contextlib.nullcontext() if native else _backend._without_native():
            for dtype in (np.int64, np.int32, np.uint32, np.uint8 if q < 256 else np.uint64):
                seeded(5)
                made.append(Program(circuit).sample_detectors(150, dtype=dtype)[0])
                assert made[-1].dtype == dtype
    assert made[0].any()
    assert all(np.array_equal(made[0], rows) for rows in made[1:])
