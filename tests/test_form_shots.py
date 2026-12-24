"""sdim._form_shots: the records of a program from forms, their law, and the choice between forms and relations."""
import copy
import functools
import itertools
import pickle
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _form_shots, _streams
from sdim import _measurement_records as records
from sdim._form_shots import FormPlan, first_plan, form_plan
from sdim._symbol_run import SymbolRun, circuit_arrays, stream_key
from tests import _statevector
from tests.test_fixed_records import random_circuit
from tests.test_reset_columns import check, measured
from tests.test_symbol_run import random_circuit as mixed_circuit
from tests.test_symbol_run import values


@pytest.fixture(autouse=True)
def switch(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    # Forms come first for circuits of any size.
    monkeypatch.setattr(_form_shots, "_SMALL", (0, 0))


def without_switch(program, shots):
    """Shots of the default sampler."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_streams, "EVENTS", False)
        return program.sample_measurements(shots)


def plan_for(program):
    n, q = program._tableau_size()
    return form_plan(program.circuits, n, q)


def rows_of(plan, shots, seed, *, packed=False):
    dtype = np.uint8 if packed else np.dtype(np.uint8 if plan.q < 128 else np.uint32)
    out = np.empty((shots, plan.packed_width if packed else plan.records), dtype=dtype)
    plan.fill(stream_key(seed), 0, out, packed)
    return out


def clifford(rng, n, size):
    circuit = Circuit(n, 2)
    for op in random_circuit(rng, n, 2, size).operations:
        if op.name != "FEEDBACK":
            targets = [] if op.target_index is None else [op.target_index]
            circuit.add_gate(op.name, op.qudit_index, *targets, **(op.params or {}))
    return circuit


def test_the_law_is_that_of_the_frame_sampler():
    rng = np.random.default_rng(1)
    random.seed(1)
    np.random.seed(1)
    for _ in range(40):
        circuit = clifford(rng, 3, 12)
        run = SymbolRun(circuit)
        theirs = without_switch(Program(circuit), 4000)
        program = Program(circuit)
        ours = program.sample_measurements(4000)
        assert type(program._record_plan[1]) is FormPlan
        assert ours.dtype == theirs.dtype and ours.shape == theirs.shape
        if not ours.shape[1] or ours.shape[1] > 12:
            continue
        weights = 1 << np.arange(ours.shape[1])
        size = 1 << ours.shape[1]
        a, b = (np.bincount(values @ weights, minlength=size) for values in (ours, theirs))
        # The outcomes are uniform on an affine space, so both find all of a small one.
        if run.num_symbols <= 5:
            assert np.array_equal(a > 0, b > 0)
            expected = 4000 / 2 ** run.num_symbols
            assert abs(a[a > 0] - expected).max() < 6 * np.sqrt(expected)


def test_a_program_keeps_its_forms():
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    program = Program(circuit)
    shots = program.sample_measurements(200)
    assert shots.dtype == np.int64 and (shots[:, 0] == shots[:, 1]).all() and 0 < shots[:, 0].sum() < 200
    plan = program._record_plan[1]
    assert type(plan) is FormPlan
    program.sample_measurements(200)
    program.sample_measurements(2000)
    assert program._record_plan[1] is plan
    # A change of the circuit, also in place, makes new forms.
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    shots = program.sample_measurements(200, dtype="auto")
    assert shots.dtype == np.uint8 and shots.shape == (200, 3) and (shots[:, 2] == 1 - shots[:, 0]).all()
    assert program._record_plan[1] is not plan
    assert program.sample_measurements(9, bit_packed=True).shape == (9, 1)


def test_the_shot_that_a_call_leaves():
    # The gates of a FormPlan run the shot that the results and the tableau of the program come from.
    for q in (2, 5):
        rng = np.random.default_rng(q)
        for case in range(6):
            circuit = without_feedback(mixed_circuit(q, 4, 60, rng))[0]
            if case % 2:
                circuit.operations          # a list from now on
            circuit.add_gate("M", [0, 3])
            found = []
            for forms in (True, False):
                with pytest.MonkeyPatch.context() as patch:
                    if not forms:
                        patch.setattr(_form_shots, "first_plan", lambda circuits, n, q, *_, **__: records.plan_of(circuits, n, q))
                    program = Program(circuit)
                    random.seed(case)
                    np.random.seed(case)
                    rows = program.sample_measurements(3)
                    assert (type(program._record_plan[1]) is FormPlan) == forms
                    state = program.stabilizer_tableau
                    found.append((rows.tolist(), str(program.measurement_results), state.x_block.tolist(),
                                  state.z_block.tolist(), state.phase_vector.tolist()))
            assert found[0] == found[1]


def test_a_program_of_several_circuits():
    rng = np.random.default_rng(4)
    parts = [clifford(rng, 3, 15) for _ in range(3)]
    joined = parts[0] + parts[1] + parts[2]
    program = Program(parts[0])
    for part in parts[1:]:
        program.append_circuit(part)
    ours, theirs = plan_for(program), plan_for(Program(joined))
    assert all(map(np.array_equal, ours.relations, theirs.relations))
    assert np.array_equal(rows_of(ours, 100, 1), rows_of(records.plan_of([joined], 3, 2), 100, 1))


def test_programs_that_the_forms_do_not_serve():
    for name, q, params in (("N1", 2, {"prob": 0.1}), ("N1", 3, {"prob": 0.1}), ("H", 4, {})):
        circuit = Circuit(1, q)
        circuit.add_gate(name, 0, **params)
        circuit.add_gate("M", 0)
        assert plan_for(Program(circuit)) is None
        assert Program(circuit).sample_measurements(5).shape == (5, 1)
    circuit = Circuit(1, 2)
    circuit.add_gate("X", 0)
    first = Program(circuit)
    first.simulate()
    measured = Circuit(1, 2)
    measured.add_gate("M", 0)
    assert (Program(measured, tableau=first.stabilizer_tableau).sample_measurements(5) == 1).all()
    assert (Program(measured).sample_measurements(5) == 0).all()


def test_a_detector_of_a_record_that_is_not_there():
    for gate in ("DETECTOR", "LOGICAL_OBSERVABLE"):
        circuit = Circuit(1, 2)
        circuit.add_gate("M", 0)
        circuit.add_gate(gate, 0, expr="rec[-2]")
        with pytest.raises(ValueError) as ours:
            Program(circuit).sample_measurements(3)
        with pytest.raises(ValueError) as theirs:
            without_switch(Program(circuit), 3)
        assert str(ours.value) == str(theirs.value)


def without_feedback(circuit):
    """(the circuit without FEEDBACK, the same with each RESET as an M and a FEEDBACK of its record)."""
    plain, written = (Circuit(circuit.num_qudits, circuit.dimension) for _ in range(2))
    for op in circuit.operations:
        if op.gate_name == "FEEDBACK":
            continue
        qudits = (op.qudit_index,) if op.target_index is None else (op.qudit_index, op.target_index)
        plain.add_gate(op.gate_name, *qudits, **(op.params or {}))
        if op.gate_name == "RESET":
            written.add_gate("M", *qudits)
            written.add_gate("FEEDBACK", *qudits, rec=-1, pauli="X_INV")
        else:
            written.add_gate(op.gate_name, *qudits, **(op.params or {}))
    return plain, written


@pytest.mark.parametrize("q,circuits,records", [(2, 120, 6), (3, 60, 4), (5, 40, 3)])
def test_the_exact_law_and_that_of_the_frame_sampler(q, circuits, records):
    rng = np.random.default_rng(q)
    random.seed(q)
    np.random.seed(q)
    kinds = np.zeros(3, dtype=int)
    for _ in range(circuits):
        plain, written = without_feedback(
            mixed_circuit(q, int(rng.integers(1, 4 if q < 5 else 3)), int(rng.integers(8, 40)), rng, records))
        program, run = Program(plain), SymbolRun(plain)
        law = {tuple(k): p for k, p in _statevector.record_law(written).items() if p > 1e-9}
        symbols = np.array(list(itertools.product(range(q), repeat=run.num_symbols)), dtype=np.int64)
        rows = values(run, symbols.reshape(q ** run.num_symbols, run.num_symbols))
        assert sorted(map(tuple, rows.tolist())) == sorted(law)
        assert np.allclose(list(law.values()), float(q) ** -run.num_symbols)
        if run.num_records == 0:
            continue
        # Shots of both samplers lie in the law, and find all of it when it is small.
        for shots in (program.sample_measurements(600), without_switch(Program(plain), 600)):
            seen = set(map(tuple, shots.tolist()))
            assert seen <= set(law)
            if len(law) <= 25:
                assert len(seen) == len(law)
        gates = np.array([op.gate_id for op in plain.operations])
        gates = gates[(gates >= 14) & (gates <= 16)]
        kinds += np.bincount(gates - 14, minlength=3)
    assert (kinds > 20).all()


@pytest.mark.parametrize("q", (2, 3, 5, 65537))
def test_rows_depend_on_the_seed_and_their_number_only(q, monkeypatch):
    circuit = without_feedback(mixed_circuit(q, 12, 400, np.random.default_rng(q)))[0]
    plan = plan_for(Program(circuit))
    whole = rows_of(plan, 2000, 5)
    assert np.array_equal(whole, SymbolRun(circuit).sample(2000, 5))
    assert not np.array_equal(rows_of(plan, 2000, 6), whole)
    # Parts drawn at the same time, by several threads from one plan.

    def part(first):
        out = np.empty((min(192, 2000 - first), plan.records), dtype=whole.dtype)
        plan.fill(stream_key(5), first, out, False)
        return out
    with ThreadPoolExecutor(4) as pool:
        assert np.array_equal(np.concatenate(list(pool.map(part, range(0, 2000, 192)))), whole)
    if _backend._native() is not None:
        for isa in _backend.native_supported_isas():
            monkeypatch.setattr(_backend, "_default_isa", isa)
            assert np.array_equal(rows_of(plan_for(Program(circuit)), 2000, 5), whole)


def test_a_new_scalar_makes_new_forms():
    circuit = Circuit(1, 5)
    circuit.add_gate("X", 0)
    circuit.add_gate("MUL", 0, a=2)
    circuit.add_gate("M", 0)
    program = Program(circuit)
    assert (program.sample_measurements(3) == 2).all()
    circuit.operations[1].params["a"] = 3
    assert (program.sample_measurements(3) == 3).all()


def parity(q, rounds):
    """Record 2 t + 1 is a sum of t + 1 random digits, so the terms of the forms grow with the square of the rounds."""
    circuit = Circuit(2, q)
    for _ in range(rounds):
        circuit.add_gate("H", 0)
        circuit.add_gate("M", 0)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("M", 1)
    return circuit


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("native", (True, False))
def test_the_choice_between_forms_and_relations(q, native, monkeypatch):
    circuit = parity(q, 40)
    if not native:
        monkeypatch.setattr(_backend, "_choose", lambda name: None)
        monkeypatch.setattr(_backend, "_native", lambda: None)
    terms = len(SymbolRun(circuit).symbol)
    assert terms == 40 + 40 * 41 // 2
    whole = rows_of(form_plan([circuit], 2, q), 300, 4)

    def takes_forms():
        found = first_plan([circuit], 2, q)
        assert np.array_equal(rows_of(found, 300, 4), whole)
        return type(found) is FormPlan
    # Short forms are kept, up to 4 terms for each of the 80 records and 1024 more.
    assert takes_forms()
    monkeypatch.setattr(_form_shots, "LONG", (terms - 1024) / 80)
    assert takes_forms()
    monkeypatch.setattr(_form_shots, "LONG", (terms - 1025) / 80)
    assert not takes_forms()
    # Forms do not serve a run that could take too much memory.
    monkeypatch.setattr(_form_shots, "LONG", 4)
    size = 2 * 80 // 8 * (1 if q == 2 else 2)
    for work in (size, size - 1):
        with monkeypatch.context() as patch:
            patch.setattr(_form_shots, "MOST_WORK", work)
            assert takes_forms() == (work == size)
    # Long forms serve a circuit if its relations are over the limit, and the default sampler if both are.  An
    # operation adds the second number to the limit.
    monkeypatch.setattr(_form_shots, "LONG", -100)
    usual = records.plan_of
    for most in ((terms, 0), (terms - 160, 1), (terms - 1, 0), (terms - 161, 1)):
        with monkeypatch.context() as patch:
            patch.setattr(records, "plan_of", lambda *args, **kwargs: None)
            patch.setattr(_form_shots, "_MOST_TERMS", most)
            if most[0] + 160 * most[1] >= terms:
                assert takes_forms()
            else:
                assert first_plan([circuit], 2, q) is None
                assert Program(circuit).sample_measurements(5).shape == (5, 80)
    assert records.plan_of is usual


def test_small_circuits_look_for_relations_first(monkeypatch):
    monkeypatch.undo()
    few = parity(2, 10)
    many = clifford(np.random.default_rng(8), 6, 6000)
    assert type(first_plan([few], 2, 2)) is records.RecordPlan
    assert type(first_plan([many], 6, 2)) is FormPlan
    assert type(first_plan([few], 300, 2)) is FormPlan
    # Long forms of a large circuit stop early.
    assert type(first_plan([parity(2, 1100)], 2, 2)) is records.RecordPlan


@pytest.mark.parametrize("small", (0, 1 << 20))
def test_a_scalar_that_is_changed_in_place_is_seen(small, monkeypatch):
    # From forms and from relations.
    monkeypatch.setattr(_form_shots, "_SMALL", (small, small))
    scalar = np.array(2)
    circuit = Circuit(1, 5)
    circuit.add_gate("X", 0)
    circuit.add_gate("MUL", 0, a=scalar)
    circuit.add_gate("M", 0)
    program = Program(circuit)
    for value in (2, 3, 4):
        scalar[...] = value
        assert (program.sample_measurements(3) == value).all()
        assert (program.sample_measurements(3) == value).all()
    assert (type(program._record_plan[1]) is FormPlan) == (small == 0)


def layers(q, n, depth, rng, *, noise=0.0, rounds=1, measured=None, scalars=True):
    """Random gates on random pairs of qudits, with measurements and resets after each round."""
    circuit = Circuit(n, q)
    for _ in range(rounds):
        for _ in range(depth):
            for a, b in rng.permutation(n)[:n // 2 * 2].reshape(-1, 2).tolist():
                circuit.add_gate(("CNOT", "CZ", "CNOT_INV", "SWAP")[rng.integers(4)], a, b)
                circuit.add_gate(("H", "P", "H_INV", "P_INV", "X", "Z")[rng.integers(6)], a)
                if scalars and q > 2 and rng.random() < 0.2:
                    circuit.add_gate("MUL", b, a=int(rng.integers(1, q)))
                if noise:
                    circuit.add_gate("N1", a, prob=noise)
        for a in rng.permutation(n)[:measured or n].tolist():
            circuit.add_gate(("M", "M_X", "RESET")[rng.integers(3)], a)
    return circuit


def calls(program, shots, seed):
    """The rows of calls for these numbers of shots, and what they leave of the generators and the program."""
    np.random.seed(seed)
    random.seed(seed)
    out = []
    for count in shots:
        rows = program.sample_measurements(count)
        out.append((rows.dtype, rows.shape, rows.flags.c_contiguous, rows.tobytes(), random.random(), np.random.random()))
    return out, str(program.measurement_results)


@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
def test_a_first_shot_of_the_tableau_is_the_row_of_the_plan(q, monkeypatch):
    rng = np.random.default_rng(q)
    ran = []
    first_row = _form_shots.first_row
    monkeypatch.setattr(_form_shots, "first_row", lambda *args: ran.append(first_row(*args)) or ran[-1])
    for case in range(8):
        n = int(rng.integers(64, 90))
        circuit = layers(q, n, int(rng.integers(1, 6)), rng, rounds=int(rng.integers(1, 4)), measured=int(rng.integers(1, n)),
                         scalars=case == 7)
        if case % 2:
            circuit = circuit * 3
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        with monkeypatch.context() as patch:
            patch.setattr(_form_shots, "first_row", lambda *args: None)
            plans = calls(Program(circuit), (1, 1, 64), case), calls(Program(circuit), (1,), case)
        ran.clear()
        program = Program(circuit)
        found = calls(program, (1, 1, 64), case), calls(Program(circuit), (1,), case)
        assert found == plans
        # The shot in C++ leaves MUL to the plan.
        if q > 2 and _backend._native() is not None and case < 7:
            assert [row is not None for row in ran] == [True, False, True]
        else:
            assert all(row is None for row in ran)
        # The same key gives this row first in a call of 66 shots.
        whole = rows_of(program._record_plan[1], 66, case)
        if ran[0] is not None:
            with monkeypatch.context() as patch:
                patch.setattr(records, "_seed_key", lambda: stream_key(case))
                assert np.array_equal(Program(circuit).sample_measurements(1), whole[:1])


@pytest.mark.parametrize("native", (True, False))
@pytest.mark.parametrize("q", (2, 3, 65537))
def test_forms_without_the_columns_of_resets(q, native, monkeypatch):
    if native and _backend._native() is None:
        pytest.skip("needs the extension")
    if not native:
        monkeypatch.setenv("SDIM_NO_NATIVE", "1")
    monkeypatch.setattr(_form_shots, "LONG", 1 << 20)       # forms for every circuit
    rng = np.random.default_rng(q)
    for case in range(6):
        n = int(rng.integers(2, 12)) if case % 2 else 64
        circuit = layers(q, n, 3, rng, rounds=3, scalars=case == 4)
        circuit.add_gate("RESET", 0)
        for shots in ((1, 1, 2, 64, 700), (70, 1)):
            whole, short = check(circuit, shots)
            plans = whole._record_plan[1], short._record_plan[1]
            assert type(plans[0]) is type(plans[1]) is FormPlan
            assert plans[1].columns == len(measured([circuit])) < plans[0].columns == plans[1].records
            check(circuit, shots, dtype="auto", chunk_size=66)
            if q == 2:
                check(circuit, shots, bit_packed=True)
        # Another start than |0>, with relations and with forms.
        moved = Circuit(n, q)
        for qudit in range(0, n, 2):
            moved.add_gate("X", qudit)
        moved = Program(moved)
        moved.simulate()
        with monkeypatch.context() as patch:
            for _ in range(2):
                check(circuit, (1, 65), start=lambda: copy.deepcopy(moved.stabilizer_tableau))
                patch.setattr(records, "plan_of", lambda *args, **kwargs: None)


def test_what_the_first_shot_leaves_to_a_plan():
    rng = np.random.default_rng(2)

    def takes(circuit, q=3):
        n = circuit.num_qudits
        return _form_shots.first_row(Program(circuit), circuit, n, q) is not None
    native = _backend._native() is not None
    layers = functools.partial(globals()["layers"], scalars=False)
    assert takes(layers(3, 64, 2, rng)) == native
    for circuit in (layers(3, 31, 2, rng), layers(3, 64, 2, rng, noise=0.1), Circuit(64, 3)):
        assert not takes(circuit)
    # At most 4,096 records.
    for more in (0, 1):
        circuit = layers(3, 64, 1, rng, rounds=64)
        for _ in range(more):
            circuit.add_gate("M", 0)
        assert takes(circuit) == (native and not more)
    # A list of instructions is left out, and a circuit that has changed is new.
    circuit = layers(3, 64, 2, rng)
    program = Program(circuit)
    first = _form_shots.first_row(program, circuit, 64, 3)
    assert (first is not None) == native
    assert _form_shots.first_row(program, circuit, 64, 3) is None
    circuit.add_gate("M", 0)
    assert (_form_shots.first_row(program, circuit, 64, 3) is not None) == native
    circuit.operations
    assert _form_shots.first_row(Program(circuit), circuit, 64, 3) is None
    # A wrong detector raises what the default sampler raises.
    circuit = layers(3, 64, 1, rng)
    circuit.add_gate("DETECTOR", expr="rec[-65]")
    with pytest.raises(ValueError) as ours:
        Program(circuit).sample_measurements(1)
    with pytest.raises(ValueError) as theirs:
        without_switch(Program(circuit), 1)
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("q", (3, 5, 2147483629))
def test_dense_circuits_with_noise_keep_the_default_sampler(q, monkeypatch):
    rng = np.random.default_rng(q)
    for noise in (0.0, 0.01):
        for depth in (1, 10):
            circuit = layers(q, 128, depth, rng, noise=noise)
            dense = bool(noise) and depth == 10
            assert _form_shots.is_dense([circuit], 128, q) == dense
            assert (first_plan([circuit], 128, q) is None) == dense
            if dense:
                results = []
                for one in (Program(circuit), Program(circuit)):
                    np.random.seed(1)
                    random.seed(1)
                    results.append(one.sample_measurements(20) if not results else without_switch(one, 20))
                assert np.array_equal(*results)
    # The rule starts at 128 qudits and q = 3.
    assert first_plan([layers(q, 127, 10, rng, noise=0.01)], 127, q) is not None
    assert first_plan([layers(2, 128, 10, rng, noise=0.01)], 128, 2) is not None


@pytest.mark.parametrize("q", (3, 5, 2147483629))
def test_a_copy_of_a_program_makes_the_same_choice(q):
    # A copy has its start state as a tableau.
    rng = np.random.default_rng(q)
    for noise in (0.0, 0.01):
        for depth in (1, 10):
            circuit = layers(q, 128, depth, rng, noise=noise)

            def rows(program, shots):
                np.random.seed(shots)
                random.seed(shots)
                return program.sample_measurements(shots)

            for shots in (1, 2, 50):
                wanted = rows(Program(circuit), shots)
                program = Program(circuit)
                for made in (copy.deepcopy(program), pickle.loads(pickle.dumps(program))):
                    assert np.array_equal(rows(made, shots), wanted)
                    # It keeps the answer for its next call.
                    again = Program(circuit)
                    rows(again, shots)
                    assert np.array_equal(rows(made, 3), rows(again, 3))


@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
def test_a_copy_takes_forms_where_relations_are_refused(q, monkeypatch):
    # As for circuits of thousands of qudits whose relations are too long.
    refused = []
    monkeypatch.setattr(records, "plan_of", lambda *args, **kwargs: refused.append(1))
    # The short forms are tried before the relations, so they are left out too.
    monkeypatch.setattr(_form_shots, "_SMALL", (1 << 30, 1 << 30))
    rng = np.random.default_rng(q)

    def rows(program, shots):
        np.random.seed(shots)
        random.seed(shots)
        return program.sample_measurements(shots)

    for depth in (1, 2, 4):
        for shots in (1, 2, 50):
            circuit = layers(q, 6, depth, rng, rounds=3)
            wanted = rows(Program(circuit), shots)
            program = Program(circuit)
            for made in (copy.deepcopy(program), pickle.loads(pickle.dumps(program))):
                assert np.array_equal(rows(made, shots), wanted)
            # A start in another basis state is that of a circuit with X gates in front.
            first = Circuit(6, q)
            for qudit, power in enumerate(rng.integers(0, min(q, 5), 6).tolist()):
                for _ in range(power):
                    first.add_gate("X", qudit)
            moved = Program(first)
            moved.simulate()
            whole = first.copy()
            whole += circuit
            started = Program(circuit, copy.deepcopy(moved.stabilizer_tableau))
            assert np.array_equal(rows(started, shots), rows(Program(whole), shots))
    assert refused


@pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")
@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
def test_both_kernels_count_the_same_spread(q, monkeypatch):
    rng = np.random.default_rng(q)
    seen = set()
    for _ in range(30):
        n = int(rng.integers(2, 60))
        circuit = layers(q, n, int(rng.integers(0, 6)), rng, noise=0.1, rounds=int(rng.integers(1, 4)))
        arrays = circuit_arrays(circuit, noise=False)
        found = _form_shots.spread(n, q, arrays)
        with monkeypatch.context() as patch:
            patch.setattr(_backend, "_native", lambda: None)
            assert _form_shots.spread(n, q, arrays) == found
        seen.add(found)
    assert len(seen) > 10


def test_a_program_keeps_that_its_circuit_is_dense(monkeypatch):
    asked = []
    is_dense = _form_shots.is_dense
    monkeypatch.setattr(_form_shots, "is_dense", lambda *args: asked.append(1) or is_dense(*args))
    rng = np.random.default_rng(4)
    circuit = layers(3, 128, 10, rng, noise=0.01)
    program = Program(circuit)
    for shots in (1, 1, 5, 300):
        np.random.seed(shots)
        random.seed(shots)
        rows = program.sample_measurements(shots)
        np.random.seed(shots)
        random.seed(shots)
        assert np.array_equal(rows, without_switch(Program(circuit), shots))
    assert len(asked) == 1
    # A circuit that has grown, or that is a list, is looked at again.
    circuit.add_gate("M", 0)
    program.sample_measurements(1)
    program.sample_measurements(1)
    assert len(asked) == 2
    # A list can be edited in place.
    operations = circuit.operations
    program.sample_measurements(1)
    program.sample_measurements(1)
    assert len(asked) <= 3
    before = len(asked)
    del operations[-1]
    program.sample_measurements(1)
    program.sample_measurements(1)
    assert len(asked) == before + 1
    # Scalars that can change in place are read again.
    scalar = np.array(2)
    circuit = layers(3, 128, 10, rng, noise=0.01)
    circuit.add_gate("MUL", 0, a=scalar)
    circuit.add_gate("M", 0)
    program = Program(circuit)
    program.sample_measurements(1)
    before = len(asked)
    scalar[...] = 1
    program.sample_measurements(1)
    assert len(asked) > before


def test_only_noise_turns_a_circuit_away_before_the_forms():
    from sdim.gatedata import GateData

    for q in (2, 3):
        gates = GateData(q).gateMap
        assert (gates["N1"].gate_id, gates["N2"].gate_id) == (records._N1, records._N2)
        circuit = parity(q, 600 if q == 3 else 2100)        # too many gates to look for relations first
        circuit.add_gate("RESET", [0, 1])
        circuit.add_gate("M", [0, 1])
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
        assert not records.has_noise(circuit)
        for name, qudits in ("N1", [0]), ("N2", [0, 1]):
            noisy = circuit.copy()
            noisy.add_gate(name, *qudits, prob=0.01)
            stored = _backend.is_store(noisy.__dict__["operations"])     # the gates of a list are read later
            assert records.has_noise(noisy) == stored and (stored or _backend._native() is None), name


@pytest.mark.parametrize("q", (2, 3))
def test_detectors_leave_a_program_its_forms(q):
    circuit = Circuit(300, q)       # too many qudits to look for relations first
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    program = Program(circuit)
    assert not program.sample_detectors(5)[0].any()
    program.sample_measurements(5)
    assert type(program._record_plan[1]) is FormPlan
