"""The shots from forms (sdim._symbol_run and sdim._form_shots) and from relations (sdim._measurement_records) are the same bytes."""
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _streams
from sdim import _form_shots, _object_shot
from sdim import _measurement_records as records
from sdim._symbol_run import SymbolRun, stream_key

PAIRS = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
SINGLES = ("H", "H_INV", "P", "P_INV", "X", "X_INV", "Z", "Z_INV", "MUL")


def random_records(rng, n, q, operations, measured):
    """Gates with M, M_X and RESET between them, a share `measured` of all operations."""
    circuit = Circuit(n, q)
    for _ in range(operations):
        a = int(rng.integers(n))
        if rng.random() < measured:
            circuit.add_gate(("M", "M_X", "RESET")[rng.integers(3)], a)
        elif n > 1 and rng.random() < 0.5:
            circuit.add_gate(PAIRS[rng.integers(len(PAIRS))], a, int((a + rng.integers(1, n)) % n))
        else:
            name = SINGLES[rng.integers(len(SINGLES))]
            circuit.add_gate(name, a, **({"a": int(rng.integers(1, q))} if name == "MUL" else {}))
    return circuit


def from_relations(circuit, shots, seed, *, packed=False, native=True, isa=None):
    plan = records.plan_of([circuit], circuit.num_qudits, circuit.dimension, use_native=native)
    run = SymbolRun(circuit)
    assert np.array_equal(plan.random, np.flatnonzero(run.random >= 0))
    width = (plan.records + 7) // 8 if packed else plan.records
    out = np.empty((shots, width), dtype=np.uint8 if packed else run.dtype)
    plan.fill(stream_key(seed), 0, out, packed, isa=isa)
    return out


def instruction_sets():
    module = _backend._native()
    found = []
    for isa in ("scalar", "sse2", "avx2", "avx512", "neon") if module is not None else ():
        try:
            from_relations(random_records(np.random.default_rng(0), 2, 2, 20, 0.5), 1, 0, isa=isa)
        except ValueError:
            continue
        found.append(isa)
    assert module is None or "scalar" in found
    return found


@pytest.mark.parametrize("q", (2, 3, 5, 7, 127, 131, 32749, 32771, 65537, 2147483629))
def test_random_circuits(q):
    rng = np.random.default_rng(q)
    native = _backend._native() is not None
    for case in range(12):
        n = int(rng.integers(1, 12))
        circuit = random_records(rng, n, q, int(rng.integers(20, 300)), (0.1, 0.3, 0.6)[case % 3])
        run, seed = SymbolRun(circuit), int(rng.integers(2 ** 63))
        for shots in (1, 65, 1000):
            expected = from_relations(circuit, shots, seed)
            assert np.array_equal(run.sample(shots, seed), expected)
        for first, shots in ((777, 3), (33, 200), (64, 64), (511, 2), (999, 1)):
            assert np.array_equal(run.sample(shots, seed, first=first), expected[first:first + shots])
        if case < 3:
            assert np.array_equal(SymbolRun(circuit, backend="numba").sample(300, seed, first=130), expected[130:430])
            if native:
                assert np.array_equal(from_relations(circuit, 300, seed, native=False), expected[:300])
            for isa in instruction_sets():
                assert np.array_equal(from_relations(circuit, 1000, seed, isa=isa), expected)
        if q == 2:
            packed = np.packbits(expected, axis=1, bitorder="little")
            assert np.array_equal(run.sample(1000, seed, bit_packed=True), packed)
            assert np.array_equal(run.sample(5, seed, first=60, bit_packed=True), packed[60:65])
            assert np.array_equal(from_relations(circuit, 1000, seed, packed=True), packed)


@pytest.mark.parametrize("q", (2, 3, 5, 65537))
def test_many_shots_on_several_threads(q):
    rng = np.random.default_rng(q)
    circuit = random_records(rng, 7, q, 120, 0.3)
    expected = from_relations(circuit, 65537, 9)
    run = SymbolRun(circuit)
    assert np.array_equal(run.sample(65537, 9), expected)
    edges = [0, 1, 700, 4096, 20001, 50000, 65537]
    with ThreadPoolExecutor(3) as pool:
        parts = pool.map(lambda edge: run.sample(edge[1] - edge[0], 9, first=edge[0]), zip(edges, edges[1:]))
        assert np.array_equal(np.concatenate(list(parts)), expected)


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_more_random_records_than_a_fill_block(q):
    # A block of fills has 1024 random records.  These circuits have 1024, 1025 and about 2,500 of them.
    for rounds in (1024, 1025, 2500):
        circuit = Circuit(2, q)
        for t in range(rounds):
            circuit.add_gate("H", 0)
            circuit.add_gate("M", 0)
            if t % 50 == 0:
                circuit.add_gate("CNOT", 0, 1)
                circuit.add_gate("M", 1)
        run = SymbolRun(circuit)
        assert run.num_symbols == rounds
        expected = from_relations(circuit, 700, 3)
        for shots, first in ((700, 0), (1, 0), (1, 699), (70, 500)):
            assert np.array_equal(run.sample(shots, 3, first=first), expected[first:first + shots])
        assert np.array_equal(SymbolRun(circuit, backend="numba").sample(130, 3), expected[:130])


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_programs_give_the_same_and_leave_the_same_generators(q, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(records, "_core_plan", lambda *args: None)      # it comes before first_plan
    monkeypatch.setattr(records, "_store_plan", lambda *args: None)
    monkeypatch.setattr(_object_shot, "first_row", lambda *args: None)
    rng = np.random.default_rng(q)
    for case in range(4):
        circuit = random_records(rng, 5, q, 150, 0.3)
        for shots in (1, 300, 3000):
            for options in ({}, {"dtype": "auto"}) + (({"bit_packed": True},) if q == 2 else ()):
                results = []
                for make in (records.plan_of, _form_shots.form_plan):
                    monkeypatch.setattr(_form_shots, "first_plan", lambda circuits, n, q, reset_columns, make=make, **_:
                                        make(circuits, n, q, reset_columns=reset_columns))
                    program = Program(circuit)
                    np.random.seed(case)
                    random.seed(case)
                    for _ in range(2):
                        values = program.sample_measurements(shots, **options)
                        results.append((values.dtype, values.tobytes(), random.random(), np.random.random()))
                    assert (type(program._record_plan[1]) is _form_shots.FormPlan) == (make is not records.plan_of)
                assert results[:2] == results[2:]
