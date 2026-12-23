"""sdim._form_shots against Program.sample_measurements: the same records, fixed and random alike, and the same law."""
import random

import numpy as np

from sdim import Circuit, Program
from sdim._form_shots import forms_for, sample_records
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
