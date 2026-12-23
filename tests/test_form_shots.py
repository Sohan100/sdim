"""sdim._form_shots against Program.sample_measurements: the same records, fixed and random alike, and the same law."""
import itertools
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _form_shots
from sdim._form_shots import forms_for, program_forms, sample_measurements, sample_records
from sdim._symbol_run import SymbolRun
from tests import _statevector
from tests.test_fixed_records import random_circuit
from tests.test_symbol_run import random_circuit as mixed_circuit
from tests.test_symbol_run import values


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
        run = forms_for(circuit)
        theirs = Program(circuit).sample_measurements(4000)
        ours = sample_records(run, 4000, 7)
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


def test_forms_chunks_and_refusals():
    rng = np.random.default_rng(2)
    circuit = clifford(rng, 5, 60)
    run = forms_for(circuit)
    whole = sample_records(run, 1500, 3, dtype="auto")
    parts = [sample_records(run, k, 3, first=f, dtype="auto") for f, k in ((0, 700), (700, 800))]
    assert whole.dtype == np.uint8 and np.array_equal(whole, np.concatenate(parts))
    packed = sample_records(run, 1500, 3, bit_packed=True)
    assert np.array_equal(packed, np.packbits(whole, axis=1, bitorder="little"))
    assert isinstance(run, SymbolRun)
    for name, q, params in (("N1", 2, {"prob": 0.1}), ("T", 2, {}), ("H", 4, {})):
        other = Circuit(1, q)
        other.add_gate(name, 0, **params)
        assert forms_for(other) is None


def test_a_program_keeps_its_forms():
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    program = Program(circuit)
    shots = sample_measurements(program, 200)
    assert shots.dtype == np.int64 and (shots[:, 0] == shots[:, 1]).all() and 0 < shots[:, 0].sum() < 200
    run = program_forms(program)
    assert program_forms(program) is run
    # A change of the circuit, also in place, makes new forms.
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    shots = sample_measurements(program, 200, "auto")
    assert shots.dtype == np.uint8 and shots.shape == (200, 3) and (shots[:, 2] == 1 - shots[:, 0]).all()
    assert program_forms(program) is not run
    packed = sample_measurements(program, 9, bit_packed=True)
    assert packed.shape == (9, 1)
    for seeds in ((1, 2), (2, 1), (1, 1)):
        random.seed(seeds[0])
        np.random.seed(seeds[1])
        first = sample_measurements(program, 100)
        random.seed(seeds[0])
        np.random.seed(seeds[1])
        assert np.array_equal(first, sample_measurements(program, 100))


def test_a_program_of_several_circuits():
    rng = np.random.default_rng(4)
    parts = [clifford(rng, 3, 15) for _ in range(3)]
    joined = parts[0] + parts[1] + parts[2]
    program = Program(parts[0])
    for part in parts[1:]:
        program.append_circuit(part)
    ours, theirs = program_forms(program), SymbolRun(joined)
    for name in ("constant", "start", "symbol", "coef", "random"):
        assert np.array_equal(getattr(ours, name), getattr(theirs, name))


def test_programs_that_the_forms_do_not_serve():
    for name, q, params in (("N1", 2, {"prob": 0.1}), ("N1", 3, {"prob": 0.1}), ("H", 4, {})):
        circuit = Circuit(1, q)
        circuit.add_gate(name, 0, **params)
        circuit.add_gate("M", 0)
        assert sample_measurements(Program(circuit), 5) is None
    circuit = Circuit(1, 2)
    circuit.add_gate("X", 0)
    first = Program(circuit)
    first.simulate()
    measured = Circuit(1, 2)
    measured.add_gate("M", 0)
    assert sample_measurements(Program(measured, tableau=first.stabilizer_tableau), 5) is None
    assert (sample_measurements(Program(measured), 5) == 0).all()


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
        program = Program(plain)
        run = program_forms(program)
        law = {tuple(k): p for k, p in _statevector.record_law(written).items() if p > 1e-9}
        symbols = np.array(list(itertools.product(range(q), repeat=run.num_symbols)), dtype=np.int64)
        rows = values(run, symbols.reshape(q ** run.num_symbols, run.num_symbols))
        assert sorted(map(tuple, rows.tolist())) == sorted(law)
        assert np.allclose(list(law.values()), float(q) ** -run.num_symbols)
        if run.num_records == 0:
            continue
        # Shots of both samplers lie in the law, and find all of it when it is small.
        for shots in (sample_measurements(program, 600), program.sample_measurements(600)):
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
    program = Program(circuit)
    whole = sample_measurements(program, 2000, seed=5)
    for split in ((1, 999, 1000), (511, 1, 2, 1486), (2000,)):
        first, parts = 0, []
        for shots in split:
            parts.append(sample_measurements(program, shots, seed=5, first=first))
            first += shots
        assert np.array_equal(np.concatenate(parts), whole)
    assert np.array_equal(sample_measurements(Program(circuit), 2000, "auto", seed=5), whole)
    assert not np.array_equal(sample_measurements(program, 2000, seed=6), whole)
    if _backend._native() is not None:
        for isa in _backend.native_supported_isas():
            monkeypatch.setattr(_backend, "_default_isa", isa)
            assert np.array_equal(sample_measurements(Program(circuit), 2000, seed=5), whole)
    # Parts drawn at the same time, by several threads from one program.
    with ThreadPoolExecutor(4) as pool:
        parts = pool.map(lambda first: sample_measurements(program, 125, seed=5, first=first), range(0, 2000, 125))
        assert np.array_equal(np.concatenate(list(parts)), whole)
    run = SymbolRun(circuit, backend="numba")
    assert np.array_equal(sample_records(run, 2000, 5), whole)


def test_a_new_scalar_makes_new_forms():
    circuit = Circuit(1, 5)
    circuit.add_gate("X", 0)
    circuit.add_gate("MUL", 0, a=2)
    circuit.add_gate("M", 0)
    program = Program(circuit)
    assert (sample_measurements(program, 3) == 2).all()
    circuit.operations[1].params["a"] = 3
    assert sample_measurements(program, 3).tolist() == program.sample_measurements(3).tolist()


@pytest.mark.parametrize("q", (2, 3))
def test_large_forms_are_refused_once(q, monkeypatch):
    # Record 2 t + 1 is a sum of t + 1 random digits, so the terms grow with the square of the rounds.
    circuit = Circuit(2, q)
    for _ in range(40):
        circuit.add_gate("H", 0)
        circuit.add_gate("M", 0)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("M", 1)
    terms = len(program_forms(Program(circuit)).symbol)
    assert terms == 40 + 40 * 41 // 2
    made = []
    of_arrays = SymbolRun._of_arrays.__func__
    monkeypatch.setattr(SymbolRun, "_of_arrays", classmethod(
        lambda cls, *args, **kwargs: made.append(1) or of_arrays(cls, *args, **kwargs)))
    for backend in (True, False):
        with monkeypatch.context() as patch:
            if not backend:
                patch.setattr(_backend, "_choose", lambda name: None)
            patch.setattr(_form_shots, "MOST_TERMS", terms)
            assert program_forms(Program(circuit)).num_records == 80
            patch.setattr(_form_shots, "MOST_TERMS", terms - 1)
            program = Program(circuit)
            made.clear()
            assert sample_measurements(program, 5) is None and sample_measurements(program, 5) is None
            assert len(made) == 1
            patch.setattr(_form_shots, "MOST_TERMS", terms)
            patch.setattr(_form_shots, "MOST_WORK", 2 * 80 // 8 * (1 if q == 2 else 2))
            assert program_forms(Program(circuit)) is not None
            patch.setattr(_form_shots, "MOST_WORK", 2 * 80 // 8 * (1 if q == 2 else 2) - 1)
            assert program_forms(Program(circuit)) is None
