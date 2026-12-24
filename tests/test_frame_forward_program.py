"""Program's frame samplers with SDIM_FRAME_EVENTS=1: their rows, their draws, and the reference shot that waits."""

import copy
import pickle
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from ._frame_reference import Frame
from .test_frame_draws import DIMENSIONS, random_circuit
from .test_frame_forward import surface_like

from sdim import Circuit, Program
from sdim.tableau.tableau_prime import ExtendedTableau


@pytest.fixture(autouse=True)
def frame_events(monkeypatch):
    monkeypatch.setenv("SDIM_FRAME_EVENTS", "1")
    monkeypatch.delenv("SDIM_FRAME_CHAIN", raising=False)


def seeded(seed):
    """Seeds both generators and returns the numbers that a call draws from NumPy's and from `random`."""
    np.random.seed(seed)
    random.seed(seed)
    numbers = int(np.random.randint(0, 2 ** 64, dtype=np.uint64)), random.getrandbits(64)
    np.random.seed(seed)
    random.seed(seed)
    return numbers


def outcomes(program):
    return [[(shot.measurement_value, shot.deterministic) for rounds in qudit for shot in rounds]
            for qudit in program.measurement_results]


@pytest.mark.parametrize("q", DIMENSIONS)
def test_detectors_are_those_of_the_reference(q):
    for seed in range(6):
        number, _ = seeded(seed)
        det, obs = Program(random_circuit(q, seed)).sample_detectors(70)
        _, rows = Frame(random_circuit(q, seed)).forward(number, 0, 70)
        assert np.concatenate((det, obs), axis=1).tolist() == rows


@pytest.mark.parametrize("q", (2, 3, 5, 6, 2147483629))
def test_records_are_the_reference_shot_plus_the_frame(q):
    for seed in range(6):
        number, _ = seeded(seed)
        program = Program(random_circuit(q, seed))
        records = program.sample_measurements(70)
        shifts, _ = Frame(random_circuit(q, seed)).forward(number, 0, 70)
        # The records in the order of the circuit, from the results of the program.
        rounds = [iter(own) for own in program.measurement_results]
        circuit = random_circuit(q, seed)
        reference = [next(rounds[op.qudit_index])[0].measurement_value for op in circuit.operations
                     if op.gate_id in (14, 15, 16)]
        assert ((np.array(shifts) + reference) % q == records).all()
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


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("expr", ("1 + rec[-1]", "rec[-1] + 1", "rec[-1] - rec[-2] - 1", "1"))
def test_a_detector_with_a_constant_keeps_the_other_sampler(q, expr, monkeypatch):
    circuit = Circuit(2, q)
    circuit.add_gates("N1", [0, 1], noise_channel="d", prob=0.4)
    circuit.add_gates("M", [0, 1])
    circuit.add_gate("DETECTOR", expr=expr)

    def rows(shots):
        seeded(1)
        return Program(circuit).sample_detectors(shots)[0], random.getstate()

    on = [rows(shots) for shots in (10, 600)]
    monkeypatch.delenv("SDIM_FRAME_EVENTS")
    for (det, state), (other, after) in zip(on, [rows(shots) for shots in (10, 600)]):
        assert (det == other).all() and state == after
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


@pytest.mark.parametrize("expr", ("rec[0] * rec[1]", "rec[0] ** 2 + rec[-1]"))
def test_other_detectors_keep_the_other_sampler(expr, monkeypatch):
    circuit = Circuit(2, 3)
    circuit.add_gates("N1", [0, 1], noise_channel="d", prob=0.4)
    circuit.add_gates("M", [0, 1])
    circuit.add_gate("DETECTOR", expr=expr)

    def rows():
        seeded(1)
        return np.concatenate(Program(circuit).sample_detectors(500), axis=1), random.getstate()

    on = rows()
    monkeypatch.delenv("SDIM_FRAME_EVENTS")
    off = rows()
    assert (on[0] == off[0]).all() and on[1] == off[1]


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
            monkeypatch.setenv("SDIM_FRAME_EVENTS", on)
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


def test_the_option_is_off_by_default(monkeypatch):
    monkeypatch.delenv("SDIM_FRAME_EVENTS")
    from sdim.program import _frame_forward
    assert _frame_forward() is None
    monkeypatch.setenv("SDIM_FRAME_EVENTS", "0")
    assert _frame_forward() is None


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
