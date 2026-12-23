"""sdim._form_shots against Program.sample_measurements: the same records, fixed and random alike, and the same law."""
import random

import numpy as np

from sdim import Circuit, Program
from sdim._form_shots import forms_for, program_forms, sample_measurements, sample_records
from sdim._symbol_run import SymbolRun
from tests.test_fixed_records import random_circuit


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
    for name, q, params in (("N1", 2, {"prob": 0.1}), ("T", 2, {}), ("H", 3, {})):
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
    for name, q, params in (("N1", 2, {"prob": 0.1}), ("H", 3, {})):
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
