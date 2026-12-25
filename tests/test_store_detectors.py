"""
Detectors and observables that a circuit read from text holds as numbers: the sampler and the record checks
read them without making their texts, and give what they give with the texts.
"""
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import _backend
from sdim import program as program_module
from sdim.circuit import _OperationStore
from sdim.stim_io import from_stim
from sdim.tableau import tableau_runner

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
NATIVE = hasattr(_backend._native(), "store_sums")
needs_native = pytest.mark.skipif(not NATIVE, reason="needs the native extension")


def _text(rng, rounds: int, detectors: int = 5, repeat: bool = True) -> str:
    """A circuit of three qudits whose detectors are random sums of one to four different records."""
    def sums(low):
        lines = []
        for _ in range(detectors):
            records = rng.sample(range(1, low + 1), rng.randint(1, 4))
            lines.append("DETECTOR " + " ".join(f"rec[-{k}]" for k in records))
        return lines
    body = ["H 0", "CX 0 1 1 2", "DEPOLARIZE1(0.05) 0 1 2", "M 0 1 2", *sums(6)]
    lines = ["R 0 1 2", "M 0 1 2", "X_ERROR(0.1) 0", "M 0 1 2"]
    lines += [f"REPEAT {rounds} {{", *body, "}"] if repeat else body * rounds
    return "\n".join(lines + ["OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]", "OBSERVABLE_INCLUDE(1) rec[-3]"])


def _shots(circuit, seed: int = 3, calls: int = 3):
    np.random.seed(seed)
    random.seed(seed)
    program = Program(circuit)
    return [values for _ in range(calls) for values in program.sample_detectors(7)], random.random(), np.random.rand()


def _same(first, second):
    assert first[1:] == second[1:]
    for a, b in zip(first[0], second[0], strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def _with_texts(monkeypatch):
    monkeypatch.setattr(program_module, "_sum_rows", lambda *args: None)
    monkeypatch.setattr(program_module, "_sums_in_range", lambda store: None)


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("repeat", [False, True])
def test_the_shots_are_those_with_the_texts(dimension, repeat, monkeypatch):
    for seed in range(4):
        text = _text(random.Random(seed), 12 + seed, repeat=repeat)
        new = _shots(from_stim(text, dimension))
        with monkeypatch.context() as patch:
            _with_texts(patch)
            _same(new, _shots(from_stim(text, dimension)))


def _data(circuit, lazy: bool):
    """The detector data of a circuit, and the rows that its values are computed from."""
    fast = program_module._store_ir(circuit, circuit.num_qudits, circuit.dimension)
    rows = np.arange(fast[6], dtype=np.int64)[::-1].copy()
    data, functions, _, _, detectors, observables, linear = program_module._store_detectors(
        fast[-1], fast[4], fast[5], circuit.dimension, (circuit.dimension, rows), lazy)
    # Only the way without the texts gives pending entries here.
    assert (type(data) is program_module._PendingEntries) == lazy
    if lazy:
        data = data.make()
    return data, [f.compiled_from for f in functions], detectors, observables, linear


@needs_native
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_entries_and_rows_are_those_of_the_texts(dimension, monkeypatch):
    monkeypatch.setattr(program_module, "_BATCH_MIN_DETECTORS", 10 ** 9)
    for seed in range(4):
        text = _text(random.Random(seed), 9)
        new = _data(from_stim(text, dimension), True)
        old = _data(from_stim(text, dimension), False)
        assert new[:4] == old[:4]
        for a, b in zip(new[4], old[4], strict=True):
            assert (a is None) == (b is None)
            for x, y in zip(a or (), b or (), strict=True):
                np.testing.assert_array_equal(x, y)


@pytest.mark.skipif(not tableau_runner.JIT_ENABLED, reason="the first shot reads the store only with numba's JIT")
@needs_native
def test_no_text_is_made_for_the_first_shot(monkeypatch):
    circuit = from_stim(_text(random.Random(1), 40))
    monkeypatch.setattr(program_module, "_record_template", None)
    monkeypatch.setattr(program_module, "_records_needed", None)
    monkeypatch.setattr(_OperationStore, "_pass_params", None)
    Program(circuit).sample_detectors(1)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_a_text_changed_after_it_was_read_is_used(dimension):
    """Reading an instruction gives its dict, which can be changed, also between two calls."""
    text = _text(random.Random(5), 20)
    plain = _shots(from_stim(text, dimension), calls=1)
    for before in (False, True):
        circuit = from_stim(text, dimension)
        if before:
            Program(circuit).sample_detectors(1)
        detector = next(op for op in circuit.operations if op.gate_id == 19)
        detector.params["expr"] = "1 + " + detector.params["expr"]
        values = _shots(circuit, calls=1)
        np.testing.assert_array_equal(values[0][0][:, 0], (plain[0][0][:, 0] + 1) % dimension)
        np.testing.assert_array_equal(values[0][0][:, 1:], plain[0][0][:, 1:])


@needs_native
def test_an_append_after_the_arrays_were_read():
    circuit = from_stim(_text(random.Random(2), 15))
    Program(circuit).sample_detectors(1)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    again = from_stim(_text(random.Random(2), 15))
    again.add_gate("M", 0)
    again.add_gate("DETECTOR", expr="rec[-1]")
    _same(_shots(circuit), _shots(again))
    with pytest.raises(ValueError):
        circuit.add_gate("DETECTOR", expr="rec[-999]")
        Program(circuit).sample_detectors(1)


@needs_native
def test_arrays_without_the_sums():
    store = from_stim(_text(random.Random(3), 10)).__dict__["operations"]
    bare = store.block_arrays(False)
    assert store.block_arrays(False) is bare
    assert {type(p) for p, g in zip(bare[3], bare[1].tolist()) if g in (19, 20)} == {type(None)}
    full = store.block_arrays()
    assert store.block_arrays(False) is full
    assert all(type(p) is dict for p in full[3])
    for a, b in zip(bare[:3] + bare[4:], full[:3] + full[4:], strict=True):
        assert a is b
    other = from_stim(_text(random.Random(3), 10)).__dict__["operations"].block_arrays()
    assert other[3] == full[3]


@needs_native
def test_counts_with_the_loops_as_they_are():
    native = _backend._native()
    for rounds in (1, 2, 17):
        circuit = from_stim(_text(random.Random(rounds), rounds))
        store = circuit.__dict__["operations"]
        assert native.store_sums_in_range(store, lambda params: None) == (5 * rounds, 2, 6 + 3 * rounds)
        assert rounds == 1 or store.folded
    circuit = Circuit(1, 2)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    assert native.store_sums_in_range(circuit.__dict__["operations"], lambda params: None) is None


@needs_native
@pytest.mark.parametrize("lookback, there", [(-1, True), (-2, True), (-3, False)])
def test_a_lookback_in_a_loop_to_before_the_circuit(lookback, there):
    """The store takes every lookback in a loop, so the first round is checked when the sums are counted."""
    circuit = Circuit(1, 3)
    circuit.add_gate("M", 0)
    store, data = circuit.__dict__["operations"], circuit.gate_data
    gate = data.get_gate_id("DETECTOR")
    head = (data, gate, data.get_gate_name(gate), "DETECTOR", ("expr",), (None,))
    store._open_loop(4)
    circuit.add_gate("M", 0)
    store._append_terms(head, None, [lookback], [1], 3, 2)
    store._close_loop()
    counts = _backend._native().store_sums_in_range(store, lambda params: None)
    assert counts == ((4, 0, 5) if there else None)


@needs_native
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_coefficients(dimension):
    """Rows with coefficients, one of them 0 mod q, give the values of their texts."""
    native = _backend._native()
    for odd in ([], [dimension]):
        made = []
        for as_terms in (True, False):
            circuit = Circuit(2, dimension)
            for _ in range(40):
                circuit.add_gate("H", 0)
                circuit.add_gate("CNOT", 0, 1)
                circuit.add_gate("N1", 0, prob=0.2, noise_channel="d")
                circuit.add_gate("M", [0, 1])
            store, data = circuit.__dict__["operations"], circuit.gate_data
            for k in range(40):
                coefs = [1 + k % 3, dimension - 1, *odd][:2 + len(odd)]
                records = [2 * k, 2 * k + 1, (2 * k + 5) % 80][:len(coefs)]
                if as_terms:
                    name = data.get_gate_name(19)
                    native.store_terms_row(store, data, 19, name, "DETECTOR", [r - 80 for r in records],
                                           coefs, dimension, 80)
                else:
                    text = " + ".join(f"rec[{r}]" if c == 1 else f"{c}*rec[{r}]" for r, c in zip(records, coefs))
                    circuit.add_gate("DETECTOR", expr=text)
            made.append(_shots(circuit))
        _same(*made)


@pytest.mark.usefixtures("streams_of_2_0")
@needs_native
@pytest.mark.parametrize("before, text", [
    ("M 0 1\n", "X 1\nM 1\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1] rec[-2]\n"),
    ("", "H 0\nM 0\nX_ERROR(0.1) 1\nM 1\nDETECTOR rec[-1]\nCX 0 1\nMR 1\nMR 0\nDETECTOR rec[-1] rec[-3]\n"),
    ("", "MPP Z0*Z1 Z1*Z2\nX_ERROR(0.1) 0 1 2\nREPEAT 3 {\nM 2\nDETECTOR rec[-1] rec[-2]\n}\n")])
def test_a_product_is_sampled_with_its_loop(before, text, monkeypatch):
    def made():
        circuit = from_stim(text)
        return from_stim(before) + circuit * 2000 if before else circuit * 2000
    listed = made()
    listed.operations
    want, circuit = _shots(listed), made()

    def unfold(self):
        raise AssertionError("the loops are written out")
    if tableau_runner.JIT_ENABLED:      # without numba's JIT the reference shot goes through the calls one by one
        monkeypatch.setattr(_OperationStore, "_unfold", unfold)
    assert circuit.__dict__["operations"].folded
    found = _shots(circuit)
    assert all(np.array_equal(a, b) for a, b in zip(found[0], want[0])) and found[1:] == want[1:]
