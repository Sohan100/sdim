"""Program.sample_measurements without a column for each RESET: every other column is as it is with them."""

import copy
import pickle
import random
import threading

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _streams, frame_chain
from sdim import _measurement_records as records
from sdim._circuit_object import held_core
from sdim import _sweep, gatedata
from sdim._feedback_rewrite import FeedbackProgram
from sdim.stim_io import from_stim
from sdim.tableau.tableau_prime import ExtendedTableau

from .test_frame_draws import LARGE, random_circuit
from .test_frame_forward import surface_like

NATIVE = _backend._native() is not None


@pytest.fixture(params=("default", "events", "frames", "chain"))
def switch(request, monkeypatch):
    """The streams. With "frames" the records of the events come from the frames, as for circuits with long relations."""
    monkeypatch.setattr(_streams, "EVENTS", request.param in ("events", "frames"))
    monkeypatch.setattr(frame_chain, "ENABLED", request.param == "chain")
    if request.param == "frames":
        for name in ("few_records", "record_sampler"):
            monkeypatch.setattr(records, name, lambda *args, **options: None)
    return request.param


def mixed_circuit(q, n, gates, seed, resets=0.12):
    """Random gates and noise with M, M_X and RESET between them, some resets right after a measurement."""
    rng = random.Random(seed)
    circuit = Circuit(n, q)
    for _ in range(gates):
        a, b = rng.sample(range(n), 2)
        kind = rng.random()
        if kind < resets:
            circuit.add_gate("RESET", a)
        elif kind < 0.2:
            circuit.add_gate(rng.choice(("M", "M_X")), a)
            if rng.random() < 0.5:
                circuit.add_gate("RESET", a)
        elif kind < 0.3:
            circuit.add_gate("N1", a, noise_channel=rng.choice("dfp"), prob=0.1)
        elif kind < 0.6:
            circuit.add_gate(rng.choice(("H", "P", "X", "Z")), a)
        else:
            circuit.add_gate(rng.choice(("CNOT", "CZ", "SWAP")), a, b)
    if seed % 3:
        circuit.add_gates("M", list(range(n)))
    return circuit


def measured(circuits):
    """The places of the M and M_X columns among all."""
    kinds = [op.gate_id for circuit in circuits for op in circuit.operations if op.gate_id in (14, 15, 16)]
    return [i for i, kind in enumerate(kinds) if kind != 16]


def call(program, seed, shots, sampler="sample_measurements", **options):
    random.seed(seed)
    np.random.seed(seed)
    out = getattr(program, sampler)(shots, **options)
    if sampler == "iter_measurements":
        out = list(out)
        out = np.concatenate(out) if out else None
    return out, random.getstate(), np.random.get_state()[1:3]


def check(circuits, shots=(0, 1, 2, 64, 100, 700, 3000), start=None, **options):
    """Several calls of two programs, which must agree in the columns, in what they draw and in the shot they leave."""
    circuits = circuits if isinstance(circuits, list) else [circuits]
    places = measured(circuits)
    whole, short = (Program(circuits[0], start() if start else None) for _ in range(2))
    for program in (whole, short):
        for circuit in circuits[1:]:
            program.append_circuit(circuit)
    for seed, count in enumerate(shots):
        expected, *states = call(whole, seed, count, **options)
        found, *own = call(short, seed, count, _reset_columns=False, **options)
        if options.get("bit_packed"):
            total = sum(op.gate_id in (14, 15, 16) for circuit in circuits for op in circuit.operations)
            bits = np.unpackbits(expected, axis=1, count=total, bitorder="little")[:, places]
            expected = np.packbits(bits, axis=1, bitorder="little")
        else:
            expected = expected[:, places]
        assert found.dtype == expected.dtype and found.shape == expected.shape and found.flags.c_contiguous
        assert (found == expected).all(), (count, options)
        assert states[0] == own[0] and all(np.array_equal(a, b) for a, b in zip(states[1], own[1]))
        if count:
            assert short.measurement_results == whole.measurement_results
    return whole, short


@pytest.mark.parametrize("q", (2, 3, 4, 5, 6, 257, 65537, LARGE))
def test_the_other_columns_are_the_same(q, switch):
    for seed in range(4):
        circuit = mixed_circuit(q, 5, 90, seed)
        check(circuit)
        check(circuit, (1, 100), dtype="auto")
        check(circuit, (1, 200), chunk_size=70)


@pytest.mark.parametrize("dtype", (np.uint8, np.uint16, np.int32, np.uint64, "auto"))
@pytest.mark.parametrize("q", (2, 3))
def test_types(q, dtype, switch):
    check(mixed_circuit(q, 9, 300, 1), dtype=dtype)


@pytest.mark.parametrize("resets", (0.0, 0.05, 0.12))
def test_bit_packed(resets, switch):
    for seed in range(4):
        check(mixed_circuit(2, 11, 260, seed, resets), bit_packed=True)


@pytest.mark.parametrize("q", (2, 3, 7, LARGE))
def test_a_memory(q, switch):
    circuit = surface_like(q, 5, 4)
    assert len(measured([circuit])) < sum(op.gate_id in (14, 15, 16) for op in circuit.operations)
    check(circuit, (1, 64, 1000))
    if q == 2:
        check(circuit, (1, 64, 1000), bit_packed=True)


@pytest.mark.parametrize("q", (2, 3, 5, 6, 9, LARGE))
def test_the_tableau_method(q):
    for seed in range(3):
        check(mixed_circuit(q, 4, 60, seed), (0, 1, 1, 3), method="tableau")
    check(mixed_circuit(q, 4, 60, 1), (1, 3), method="tableau", dtype="auto")
    if q == 2:
        check(mixed_circuit(q, 4, 60, 1), (0, 1, 3), method="tableau", bit_packed=True)


@pytest.mark.parametrize("q", (3, 5, 9, LARGE))
def test_phase_space(q):
    for seed in range(3):
        circuit = mixed_circuit(q, 5, 90, seed)
        check(circuit, (0, 1, 256, 257, 512, 513, 1300), method="phase_space")
        check(circuit, (1, 300), reference="phase_space")


@pytest.mark.parametrize("q", (2, 3, 5))
def test_chunks(q, switch):
    circuit = mixed_circuit(q, 6, 120, 2)
    for size in (1, 50, 64, 999):
        check(circuit, (1, 130, 1500), sampler="iter_measurements", chunk_size=size)


@pytest.mark.parametrize("q", (2, 3))
def test_circuits_with_nothing_to_leave_out_or_nothing_left(q, switch):
    check(mixed_circuit(q, 4, 0, 1))                    # no reset
    only = Circuit(3, q)
    for a in range(3):
        only.add_gate("H", a)
        only.add_gate("RESET", a)
    check(only)
    check(Circuit(2, q))


@pytest.mark.parametrize("q", (2, 5))
def test_several_circuits_and_another_start(q, switch):
    pair = [mixed_circuit(q, 4, 40, seed) for seed in (1, 2)]
    check(pair, (1, 90))

    def start():
        tableau = ExtendedTableau(4, q)
        tableau.hadamard(1)
        return tableau
    check(pair, (1, 5), start)


@pytest.mark.parametrize("q", (2, 3))
def test_calls_of_both_kinds_on_one_program(q, switch):
    circuit = mixed_circuit(q, 5, 90, 1)
    places, program = measured([circuit]), Program(circuit)
    for seed, short in enumerate((False, True, True, False, True, False, False)):
        for shots in (1, 40):
            fresh, *_ = call(Program(circuit), seed, shots)
            found, *_ = call(program, seed, shots, _reset_columns=not short)
            assert (found == (fresh[:, places] if short else fresh)).all()


TURNS = ("H 0\nR 1 0\nREPEAT 30 {\nX_ERROR(0.1) 0\nCX 0 1\nMR 1\nH 2\nMXX 0 2\nMPP X0*X1 Z1*Z2\nR 2\n}\nM 0 1 2\nR 1 2\n",
         "R 0 1 2\nDEPOLARIZE1(0.1) 0 1 2\nMR 0 1\nR 0\n", "R 0 1 2\n", "H 0\nX_ERROR(0.2) 1\n")


@pytest.mark.parametrize("q", (2, 3, 6, LARGE, 2147483646))
@pytest.mark.parametrize("text", TURNS)
def test_turns_on_one_program_with_edits_between(q, text, switch):
    """Calls with both layouts on one program give the rows of fresh programs, also once the circuit has been edited."""
    if q > 2:       # the text has H 0, X_ERROR and DEPOLARIZE1 for any q, and MXX and MPP for qubits
        text = text.replace("MXX 0 2\nMPP X0*X1 Z1*Z2\n", "M 0\nMX 2\n")
    if q in (6, 2147483646):        # the reader takes prime dimensions
        circuit = Circuit(3, q)
        for gate in from_stim(text, 3).operations:
            circuit.add_gate(gate.name, gate.qudit_index, gate.target_index, **(gate.params or {}))
    else:
        circuit = from_stim(text, q)
    program = Program(circuit)
    seed = 0
    for edit in (None, "M", "RESET", "N1"):
        if edit == "N1":
            circuit.add_gate("N1", 0, noise_channel="f", prob=0.3)
            circuit.add_gate("M", 0)
        elif edit:
            circuit.add_gate(edit, 1)
        places = measured([circuit])
        for shots, packed, on in ((1, False, True), (1, False, False), (70, False, True), (5, False, False), (600, False, False),
                                  (600, False, True), (1, True, False), (70, True, True)):
            if packed and q != 2:
                continue
            seed += 1
            fresh, *drawn = call(Program(circuit), seed, shots)
            found, *own = call(program, seed, shots, _reset_columns=on, bit_packed=packed)
            expected = fresh if on else fresh[:, places]
            if packed:
                expected = np.packbits(expected.astype(np.uint8), axis=1, bitorder="little")
            assert found.shape == expected.shape and (found == expected).all(), (edit, shots, packed, on)
            assert drawn[0] == own[0] and all(np.array_equal(a, b) for a, b in zip(drawn[1], own[1]))


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
@pytest.mark.parametrize("q", (2, 3, LARGE))
def test_both_plans_are_kept(q, monkeypatch):
    """A program searches the relations once for both layouts, and keeps a plan for each until the circuit changes."""
    circuit, columns = surface_like(q, 3, 3), len(measured([surface_like(q, 3, 3)]))    # reading the operations would close the store
    program, made, way = Program(circuit), [], records._core_plan

    def core_plan(circuit, n, dimension, reset_columns, known, *rest):
        made.append((reset_columns, known is not None))
        return way(circuit, n, dimension, reset_columns, known, *rest)

    monkeypatch.setattr(records, "_core_plan", core_plan)
    plans = set()
    for on in (True, False, True, False, False, True):
        program.sample_measurements(3, _reset_columns=on)
        plan = program._record_plan[1]
        assert plan.reset_columns is on and plan.columns == (plan.records if on else columns)
        plans.add(id(plan))
    assert made == [(True, False), (False, True)] and len(plans) == 2
    circuit.add_gate("M", 0)
    program.sample_measurements(3, _reset_columns=False)
    assert made[2:] == [(False, False)] and len(program._record_plan) == 2


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
@pytest.mark.parametrize("q", (2, 3, 257, LARGE))
def test_a_plan_from_the_object_is_that_of_the_arrays(q):
    for seed in range(8):
        circuit = mixed_circuit(q, 7, 200, seed, resets=0.3)
        for other in (False, True):
            of_store = [records._store_plan(circuit, 7, q, on) for on in (other, not other)]
            held_core(circuit)
            first = records._core_plan(circuit, 7, q, other)
            for plan in (first[1], records._core_plan(circuit, 7, q, not other, first)[1],
                         *of_store, records._store_plan(circuit, 7, q, not other, first)):
                twin = records.plan_of([circuit], 7, q, reset_columns=plan.reset_columns)
                assert (plan.columns, plan.records) == (twin.columns, twin.records)
                assert (plan.slots is None) is plan.reset_columns and (plan.slots is None or (plan.slots == twin.slots).all())
                assert all(np.array_equal(a, b) for a, b in zip(plan.relations, twin.relations))
                assert np.array_equal(plan.radix, twin.radix)
    small = Circuit(1, q)
    small.add_gate("M", 0)
    small.add_gate("M", 0)
    with pytest.raises(ValueError, match="another circuit"):
        native, one = _backend._native(), first[1].made
        ways = frame_ways(q)
        native.planned_records(held_core(small)[0], ways, (1 << 16, 0, 8, 1 << 22, 1 << 22, 64, 1024, 64, 192, 16),
                               print, False, one)


def frame_ways(q):
    from sdim import _frame_forward as frame
    return frame._plain_rate, frame._slow_count, *frame._digits(q), frame.rules.MAX_BLOCK_WORK


@pytest.mark.parametrize("q", (2, 3, 6))
def test_two_threads_with_both_layouts(q):
    circuit = mixed_circuit(q, 6, 150, 1)
    program, places, errors = Program(circuit), measured([circuit]), []
    total = program.sample_measurements(1).shape[1]

    def run(on):
        try:
            for shots in (1, 64, 300) * 15:
                rows = program.sample_measurements(shots, _reset_columns=on)
                assert rows.shape == (shots, total if on else len(places)) and rows.min() >= 0 and rows.max() < q
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=run, args=(on,)) for on in (True, False, True, False)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors


@pytest.mark.parametrize("q", (2, 3, 6))
def test_copies_of_a_program_between_both_layouts(q):
    circuit = mixed_circuit(q, 5, 90, 1)
    program, places = Program(circuit), measured([circuit])
    program.sample_measurements(2)
    program.sample_measurements(2, _reset_columns=False)
    for twin in (copy.copy(program), copy.deepcopy(program), pickle.loads(pickle.dumps(program))):
        for seed, on in enumerate((False, True, False)):
            found, expected = (call(p, seed, 9, _reset_columns=value)[0] for p, value in ((twin, on), (Program(circuit), True)))
            assert (found == (expected if on else expected[:, places])).all()


TEXTS = ("H 0\nCX 0 1\nMR 1\nM 0 1\nR 0\n", "R 0 1 2\nH 0\nREPEAT 9 {\nCX 0 1\nMR 1 2\nMX 0\nR 1\n}\nMRX 0\nM 0 1 2\n", "R 0 1\n", "M 0\nM 0\n")


@pytest.mark.parametrize("text", TEXTS)
def test_the_first_row_of_a_text(text):
    for dtype, packed in ((np.int64, False), ("auto", False), (np.int64, True)):
        for seed in range(6):
            whole, *states = call(Program(from_stim(text)), seed, 1, dtype=dtype)
            program = Program(from_stim(text))
            found, *own = call(program, seed, 1, dtype=dtype, bit_packed=packed, _reset_columns=False)
            expected = whole[:, measured([from_stim(text)])]
            if packed:
                expected = np.packbits(expected.astype(np.uint8), axis=1, bitorder="little")
            assert found.dtype == expected.dtype and found.shape == expected.shape and (found == expected).all()
            assert states[0] == own[0] and all(np.array_equal(a, b) for a, b in zip(states[1], own[1]))
            assert program.measurement_results == (lambda p: (call(p, seed, 1), p.measurement_results))(Program(from_stim(text)))[1]


@pytest.mark.skipif(not NATIVE, reason="compares the extension with numba")
@pytest.mark.parametrize("q", (2, 3, 5, 257, LARGE))
def test_plans_without_the_extension_give_the_same_rows(q):
    for seed in range(6):
        circuit = mixed_circuit(q, 7, 200, seed)
        rows = []
        for native in (True, False):
            plan = records.plan_of([circuit], 7, q, use_native=native, reset_columns=False)
            out = np.empty((700, plan.columns), dtype=np.int64)
            for call_number in range(2):
                plan.expect(700)
                plan.fill((11, 13), 0, out, False)
                rows.append(out.copy())
        assert all((row == rows[0]).all() for row in rows)
        whole = records.plan_of([circuit], 7, q)
        out = np.empty((700, whole.records), dtype=np.int64)
        whole.fill((11, 13), 0, out, False)
        assert (out[:, measured([circuit])] == rows[0]).all()


@pytest.mark.parametrize("q", (2, 3))
def test_a_memory_needs_no_relation_for_its_resets(q):
    circuit = surface_like(q, 5, 4)
    whole, short = (records.plan_of([circuit], circuit.num_qudits, q, reset_columns=value) for value in (True, False))
    assert len(short.relations[3]) < len(whole.relations[3])
    assert short.columns == len(measured([circuit])) and len(short.random) == len(whole.random)


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
def test_slots_are_checked():
    rows = _backend._native().RecordRows
    ends, lead, ones, zero = (np.array(v, dtype=np.int64) for v in ([0, 2], [0, 1], [1, 1], [0]))
    good = np.array([1, 0], dtype=np.int64)
    rows(2, 2, 1, ends, lead, ones, zero, good, 1)
    for slots, columns in (([1, 1], 1), ([1, 0], 2), ([-1, 0], 1), ([0, -2], 1), ([0], 1), ([0, 5], 1), ([0, -3], 1), ([1, 0], 5)):
        with pytest.raises(ValueError):
            rows(2, 2, 1, ends, lead, ones, zero, np.array(slots, dtype=np.int64), columns)


@pytest.mark.parametrize("q", (2, 3, 5))
def test_a_loop(q, switch):
    text = "H 0\nR 1\nREPEAT 40 {\nX_ERROR(0.1) 0\nCX 0 1\nMR 1\nH 2\nM 2\nR 2\n}\nCX 0 1\nM 0 1 2\n"
    circuit = from_stim(text, q)
    check(circuit, (1, 70, 900))
    check(circuit, (1, 2), method="tableau")


@pytest.mark.parametrize("q", (2, 3))
def test_feedback(q, switch):
    circuit = Circuit(3, q)
    for _ in range(3):
        circuit.add_gate("H", 0)
        circuit.add_gate("N1", 1, noise_channel="d", prob=0.2)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("M", 1)
        circuit.add_gate("RESET", 1)
        circuit.add_gate("FEEDBACK", 2, rec=-1, pauli="X")
        circuit.add_gate("M", 2)
    places = measured([circuit])
    whole, short = FeedbackProgram(circuit), FeedbackProgram(circuit)
    for shots in (1, 90, 800):
        for sampler in ("sample_measurements", "iter_measurements"):
            expected, found = (call(p, 7, shots, sampler, _reset_columns=on)[0] for p, on in ((whole, True), (short, False)))
            assert (expected[:, places] == found).all()
            if q == 2:
                assert (call(short, 7, shots, sampler, _reset_columns=False, bit_packed=True)[0]
                        == np.packbits(found.astype(np.uint8), axis=1, bitorder="little")).all()


@pytest.mark.parametrize("q", (2, 3))
def test_sweep_values_and_observable_parts(q, switch, monkeypatch):
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)
    monkeypatch.setattr(gatedata, "_OBSERVABLE_PARTS", True)
    circuit = mixed_circuit(q, 4, 50, 1)
    circuit.add_gate("SWEEP", 1, index=0, pauli="X")
    circuit.add_gate("RESET", 1)
    circuit.add_gate("M", 1)
    circuit.add_gate("SWEEP", 1, index=1, pauli="X")
    circuit.add_gate("M", 1)
    places = measured([circuit])
    table = np.arange(80).reshape(40, 2) % q
    rows = []
    for options in ({}, {"_reset_columns": False}):
        random.seed(3)
        np.random.seed(3)
        rows.append(_sweep.sample_measurements(circuit, table, **options))
    assert (rows[0][:, places] == rows[1]).all()
    parts = mixed_circuit(q, 4, 50, 2)
    parts.add_gate(gatedata.OBSERVABLE_PART, index=0, pauli="Z0")
    check(parts, (1, 50, 300))


@pytest.mark.parametrize("read", (False, True))
@pytest.mark.parametrize("q", (2, 3, 6))
def test_qudits_with_the_numbers_of_gates(q, read, switch, monkeypatch):
    """M, M_X and RESET are gates 14 to 16. Each call has new circuits, whose operations were made or not."""
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)

    def circuit(seed, extra=None):
        made = Circuit(20, q)
        rng = random.Random(seed)
        for gate in ("M", "M_X", "RESET"):
            for a in (14, 15, 16):
                made.add_gate("H", a)
                made.add_gate(gate, a)
        for _ in range(60):
            a, b = rng.sample(range(12, 19), 2)
            gate = rng.choice(("H", "X", "CNOT", "M", "M_X", "RESET"))
            made.add_gate(gate, a, *([b] if gate == "CNOT" else []))
            if extra == "feedback" and gate == "M":
                made.add_gate("FEEDBACK", b, rec=-1, pauli="X")
            if extra == "sweep" and gate == "X":
                made.add_gate("SWEEP", b, index=rng.randrange(2), pauli="X")
        if read:
            assert made.operations
        return made

    def rows(kind, seed, shots, method, on):
        random.seed(seed)
        np.random.seed(seed)
        if kind == "sweep":
            table = np.arange(2 * shots).reshape(shots, 2) % q
            return _sweep.sample_measurements(circuit(seed, kind), table, _reset_columns=on)
        if kind == "feedback":
            made = FeedbackProgram(circuit(seed, kind))
        else:
            made = Program(circuit(seed))
            for more in range(1, kind):
                made.append_circuit(circuit(seed + 100 * more))
        return made.sample_measurements(shots, method=method, _reset_columns=on)

    for seed in range(5):
        for kind in (1, 2, 3) + (("feedback", "sweep") if q != 6 else ()):
            circuits = [circuit(seed + 100 * k) for k in range(kind)] if type(kind) is int else [circuit(seed, kind)]
            places = measured(circuits)
            for method in ("frame", "tableau") if kind != "sweep" else ("frame",):
                for shots in (1, 3):
                    whole, short = (rows(kind, seed, shots, method, on) for on in (True, False))
                    assert short.shape == (shots, len(places)) and (whole[:, places] == short).all(), (kind, method, shots)
