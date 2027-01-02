"""The shots of the state engine, `sdim._magic_engine`: exact laws, equal rows of both versions, and the rounding."""

import collections
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim import _magic_engine as engine
from sdim import _magic_order as _order
from sdim import _magic_state as state
from sdim import magic
from sdim._magic_decisions import DecisionSampler, compile_decision_sampler
from sdim.magic import MagicCircuitError, MagicSampler, _Sweep, compile_sampler, model
from sdim.stim_io import from_stim

from . import _merged_gates
from . import _statevector as dense
from .test_magic_small_calls import _free, _LockWithoutMemory
from .test_magic_state import _density_law, _mirrored, _random_circuit

NATIVE = _backend._native()
native_only = pytest.mark.skipif(NATIVE is None, reason="needs the C++ extension")


@pytest.fixture(params=["native", "numpy"])
def version(request, monkeypatch):
    if request.param == "native" and NATIVE is None:
        pytest.skip("needs the C++ extension")
    if request.param == "numpy":
        monkeypatch.setattr(_backend, "_native_module", False)
    return request.param


def _matrix(prepared, faults: int) -> np.ndarray:
    """The rows (digits of rotations, then outputs) over the unit faults."""
    rows, ptr, row, value = prepared.engine.fault_columns()
    assert len(ptr) == faults + 1
    out = np.zeros((rows, faults), dtype=np.int64)
    for f in range(faults):
        out[row[ptr[f]:ptr[f + 1]], f] = value[ptr[f]:ptr[f + 1]]
    return out


def _law(prepared, matrix, times, q: int) -> np.ndarray:
    digits = (matrix @ np.asarray(times, dtype=np.int64) % q).astype(np.uint32)
    at = len(prepared.engine.fault_rows)
    return prepared.engine.law(digits[:at], digits[at:]).reshape((q,) * (len(matrix) - at))


def _random_faults(rng, circuit, count: int) -> list:
    q = circuit.dimension
    return [(int(rng.integers(len(circuit.operations))), int(rng.integers(circuit.num_qudits)),
             *(int(v) for v in rng.integers(min(q, 1 << 30), size=2))) for _ in range(count)]


# ---------------------------------------------------------------------- the law
@pytest.mark.parametrize("q,n,gates,count", [(2, 2, 30, 25), (2, 3, 50, 30), (2, 4, 60, 8), (3, 2, 40, 20), (3, 3, 40, 5),
                                             (5, 1, 26, 12), (5, 2, 22, 8), (7, 1, 16, 8), (11, 1, 24, 4)])
def test_the_law_equals_the_dense_one(version, q, n, gates, count):
    wide = 0
    for seed in range(count):
        rng = np.random.default_rng([q, n, gates, seed])
        circuit = _random_circuit(rng, q, n, gates)
        faults = _random_faults(rng, circuit, 3)
        prepared = engine.prepare(circuit, faults)
        assert isinstance(prepared.engine, engine.Engine) == (version == "numpy")
        matrix = _matrix(prepared, len(faults))
        for times in ([0, 0, 0], *rng.integers(q, size=(2, 3)).tolist()):
            forced = [dense.Fault(after, a, x * t % q, z * t % q) for (after, a, x, z), t in zip(faults, times) if t]
            want = dense.detector_law(circuit, forced, reference="zero")
            np.testing.assert_allclose(_law(prepared, matrix, times, q), want, atol=1e-10)
        wide = max(wide, prepared.width)
    assert wide >= 1


@pytest.mark.parametrize("make,seeds,count", [(_mirrored, range(60), 20), (_merged_gates.circuit, range(480), 114)],
                         ids=["mirrored", "products"])
def test_circuits_with_faults_between_merged_gates(version, make, seeds, count):
    refused = 0
    for seed in seeds:
        quiet, noisy, tables = make(seed)
        try:
            model(noisy)
            continue
        except MagicCircuitError as error:
            assert error.code == "FAULT_BETWEEN_MERGED_GATES"
        refused += 1
        faults = [(after, a, x, 1 - x) for after, qudits, _ in tables for a in qudits for x in (1, 0)]
        prepared = engine.prepare(quiet, faults)
        matrix, at = _matrix(prepared, len(faults)), len(prepared.engine.fault_rows)
        # The law of the digits, then the law of the outputs for each set of them.
        digits, place = {(0,) * len(matrix): 1.0}, 0
        for _, qudits, table in tables:
            new = collections.defaultdict(float)
            for pauli, p in table.items():
                move = matrix[:, place:place + len(pauli)] @ np.array(pauli) % 2
                for key, weight in digits.items():
                    new[tuple((np.array(key) ^ move).tolist())] += weight * p
            digits, place = new, place + 2 * len(qudits)
        laws, total = {}, 0
        for key, weight in digits.items():
            if key[:at] not in laws:
                zero = np.zeros(len(matrix) - at, dtype=np.uint32)
                laws[key[:at]] = prepared.engine.law(np.array(key[:at], dtype=np.uint32), zero).reshape((2,) * len(zero))
            total = total + weight * laws[key[:at]][np.ix_(*[[s, 1 - s] for s in key[at:]])]
        np.testing.assert_allclose(total, _density_law(quiet, tables), atol=1e-10)
    assert refused == count


# Decisions and detectors that read the axes of T gates. X and Z mark places of faults.
DECISIONS = """
R 0 1 2; H 1; T_DAG 1; CX 2 0; S 1; T 1; T_DAG 2; H 2; CX 1 2; X 2; M 0 2; OUT 2; OUT 1
R 0 1; CX 1 0; T 1; H 1; CX 1 0; M 0 1; OUT 2; OUT 1
R 0 1 2; H 0; H 1; Z 0; CX 2 0; T 2; H 2; M 0 1 2; OUT 3; OUT 2; OUT 1
R 0 1; H 0; X 0; T 1; Z 1; CX 0 1; CZ 1 0; T_DAG 1; H 0; M 1 0; OUT 2; OUT 1
R 0 1 2 3; H 0; H 2; CZ 1 0; T_DAG 1; CX 0 2; T 2; H 3; H 2; X 2; M 3 0 2 1; OUT 4; OUT 3; OUT 2; OUT 1
R 0 1 2; H 1; Z 0; X 2; T 0; S 0; CZ 1 0; H 0; CZ 0 2; CX 2 1; M 1 2 0; OUT 3; OUT 2; OUT 1
R 0 1; H 1; T_DAG 1; H 0; H 1; Z 0; T_DAG 0; M 1; OUT 1
R 0 1; H 0; H 1; T_DAG 0; X 1; Z 0; Z 0; H 0; CX 0 1; X 0; M 0; OUT 1
R 0 1 2; H 0; H 2; X 0; T 2; CX 2 0; X 1; H 2; Z 0; CX 1 2; M 1 2 0; OUT 3; OUT 2; OUT 1
R 0 1; H 0; T_DAG 0; CX 1 0; T 0; X 0; H 1; M 1 0; OUT 2; OUT 1
R 0 1; H 0; H 0; X 0; T_DAG 0; CZ 1 0; T 1; H 1; M 1; OUT 1
R 0 1 2; H 0; H 1; CZ 1 2; H 1; T 2; T 0; H 0; M 0 1 2; OUT 3; OUT 2; OUT 1
R 0 1 2; H 0; H 2; T 1; S 2; H 1; X 1; CX 1 2; CZ 2 1; M 1 0 2; OUT 3; OUT 2; OUT 1
R 0 1; H 1; CX 0 1; CZ 1 0; T 1; CX 0 1; H 0; CX 0 1; M 0; OUT 1
R 0 1; H 0; CZ 1 0; CX 0 1; T_DAG 1; X 0; H 1; CZ 0 1; M 0 1; OUT 2; OUT 1
R 0 1 2; H 0; H 1; H 2; T_DAG 0; S 2; CX 1 0; H 1; CZ 0 2; M 0 2 1; OUT 3; OUT 2; OUT 1
R 0 1 2; T_DAG 0; T_DAG 1; CX 2 1; X 1; H 0; X 1; M 2 0 1; OUT 3; OUT 2; OUT 1
R 0 1; H 0; H 1; T_DAG 0; CX 0 1; CX 1 0; H 1; M 1; OUT 1
R 0 1 2 3; H 0; H 2; H 3; CZ 1 0; CX 0 2; T_DAG 0; H 0; M 0 1 3; OUT 3; OUT 2; OUT 1
R 0 1; T 0; CX 1 0; H 1; M 1 0; OUT 2; OUT 1
R 0 1 2 3; H 0 2; CX 0 1; X 0; Z 1; T 0; CX 0 3; CX 1 3; M 3; R 3; OUT 1; M 3; OUT 1; H 2; T 2; H 2; M 2; OUT 1; OUT 2
"""


@pytest.mark.parametrize("q", [2, 3])
def test_outputs_that_read_the_axes(version, q):
    names = {"R": "RESET", "CX": "CNOT", "S": "P", "T_DAG": "T_INV"}
    wide = []
    for line in DECISIONS.strip().splitlines():
        n = 1 + max(int(a) for a in re.findall(r"\d+", re.sub(r"OUT \d+", "", line)))
        circuit, faults = Circuit(n, q), []
        for part in line.split("; "):
            name, *targets = part.split()
            targets = [int(a) for a in targets]
            if name == "OUT":
                circuit.add_gate("DETECTOR", expr=f"rec[-{targets[0]}]")
            elif name in ("X", "Z"):
                faults += [(len(circuit.operations) - 1, a, int(name == "X"), int(name == "Z")) for a in targets]
            elif name in ("CX", "CZ"):
                circuit.add_gate(names.get(name, name), *targets)
            else:
                for a in targets:
                    circuit.add_gate(names.get(name, name), a)
        prepared = engine.prepare(circuit, faults)
        matrix = _matrix(prepared, len(faults))
        for times in itertools.product(range(q), repeat=len(faults)):
            forced = [dense.Fault(after, a, x * t, z * t) for (after, a, x, z), t in zip(faults, times) if t]
            want = dense.detector_law(circuit, forced, reference="zero")
            np.testing.assert_allclose(_law(prepared, matrix, times, q), want, atol=1e-10)
        wide.append(prepared.width)
    assert len(wide) == 21 and max(wide) >= 1


# ---------------------------------------------------------------------- the rows
def _inputs(rng, q: int, rows: int, blocks: int) -> tuple:
    after = rng.integers(1 << 64, size=(blocks, 4), dtype=np.uint64, endpoint=False)
    if q == 2:
        a, b = rng.integers(1 << 64, size=(2, blocks, rows, 4), dtype=np.uint64, endpoint=False)
        return after, a & b
    digits = rng.integers(q, size=(blocks, rows, 256)) * (rng.random((blocks, rows, 256)) < 0.3)
    return after, digits.astype(np.uint32)


def _rows(some_engine, q: int, after, faults, first: int, last: int, outputs: int, cache: int = 1 << 21, tight: bool = False):
    out = np.full((last - first, outputs), 99, dtype=np.uint8 if q == 2 else np.uint32)
    some_engine.rows(after, first, last, faults, out, cache, tight)
    return out


def _wide(name: str):
    sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
    try:
        import magic_order_circuits as circuits
    finally:
        sys.path.pop(0)
    kind, *numbers = name.split("-")
    numbers = [int(v) for v in numbers]
    text = circuits.random_circuit(*numbers) if kind == "random" else getattr(circuits, kind)(*numbers, end="random")
    return from_stim(re.sub(r"(?m)^(DEPOLARIZE|[XYZ]_ERROR).*\n", "", text))


def _same_rows(circuit, rng, blocks: int = 3) -> int:
    """The rows of both versions, however the vectors are kept, on every instruction set. Returns the width."""
    q, faults = circuit.dimension, _random_faults(rng, circuit, 12)
    plan = state.make_plan(state.simplify(state.normal_form(circuit, faults))[0], 0)
    slow = engine.Engine(plan)
    setup = engine.native_setup(NATIVE, _Sweep(circuit), faults)
    sets = [isa for isa in ("scalar", "sse2", "avx2", "avx512", "neon") if isa in NATIVE.supported_isas()]
    fast = [NATIVE.MagicStateEngine(setup, isa=isa) for isa in sets]
    after, digits = _inputs(rng, q, len(slow.faults), blocks)
    last, wide = 256 * blocks - 118, len(plan.outputs)
    for given in (None, digits):
        want = _rows(slow, q, after, given, 30, last, wide)
        assert want.max() < q
        for e in fast:
            for cache, tight in ((1 << 21, False), (0, False), (0, True), (12 * 2 * q**plan.width, True), (1 << 21, True),
                                 (3 * 2 * q**plan.width, True), (1 << 21, False)):
                np.testing.assert_array_equal(_rows(e, q, after, given, 30, last, wide, cache, tight), want)
        np.testing.assert_array_equal(_rows(fast[0], q, after, given, 100, 101, wide), want[70:71])
    return plan.width


@native_only
@pytest.mark.parametrize("q,n,gates,count", [(2, 3, 50, 30), (3, 3, 45, 15), (5, 2, 30, 10), (7, 2, 24, 6), (11, 1, 20, 4)])
def test_both_versions_give_the_same_rows(q, n, gates, count):
    rngs = [np.random.default_rng([q, n, gates, seed, 1]) for seed in range(count)]
    assert max(_same_rows(_random_circuit(rng, q, n, gates, measured=n), rng) for rng in rngs) >= 1


@native_only
@pytest.mark.parametrize("name,width", [("random-8-24-24-0", 3), ("random-8-24-24-2", 4), ("random-12-40-60-0", 5),
                                        ("distillation-1", 4), ("cultivation-3", 4)])
def test_both_versions_give_the_same_rows_of_wide_states(name, width):
    # Faults at random places can only leave more open.
    assert _same_rows(_wide(name), np.random.default_rng(width), 1) >= width


@native_only
@pytest.mark.parametrize("name", ["random-12-40-60-0", "random-14-60-90-1", "cultivation-3", "distillation-1", "q3"])
def test_the_rows_do_not_depend_on_what_shots_share(name):
    """After some blocks a call stops sharing the levels whose states do not repeat."""
    rng = np.random.default_rng(8)
    circuit = _random_circuit(rng, 3, 5, 110, measured=5) if name == "q3" else _wide(name)
    q, faults = circuit.dimension, _random_faults(rng, circuit, 20)
    prepared = engine.prepare(circuit, faults)
    rows, _, _, _ = prepared.engine.fault_columns()
    after, digits = _inputs(rng, q, rows, 40)
    outputs = rows - len(prepared.engine.fault_rows)
    want = _rows(prepared.engine, q, after, digits, 0, 10240, outputs, 0, True)
    for cache in (1 << 23, 1 << 19, 1 << 15, 0):
        fresh = engine.prepare(circuit, faults).engine
        for _ in range(2):
            np.testing.assert_array_equal(_rows(fresh, q, after, digits, 0, 10240, outputs, cache), want)
    # In two arrays.
    parts = [np.full((9000, n), 99, dtype=want.dtype) for n in (outputs - 1, 1)]
    prepared.engine.rows(after, 300, 9300, digits, parts[0], 1 << 21, False, parts[1])
    np.testing.assert_array_equal(np.hstack(parts), want[300:9300])


@native_only
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("small_first", [0, 1024, 4097])
def test_sharing_survives_changes_in_the_space_for_tables(seed, small_first):
    """Keep the worker across calls that change its budget, including a cut inside a block."""
    circuit = _wide(f"random-12-40-60-{seed}")
    worker = engine.prepare(circuit).engine
    rows, _, _, _ = worker.fault_columns()
    outputs = rows - len(worker.fault_rows)
    rng = np.random.default_rng(118)
    after = rng.integers(1 << 64, size=(48, 4), dtype=np.uint64, endpoint=False)
    want = _rows(engine.prepare(circuit).engine, 2, after, None, 0, 12288, outputs, 0, True)
    large, small = 1 << 23, 1 << 19
    if small_first:
        got = _rows(worker, 2, after, None, 0, small_first, outputs, small - 1, False)
        np.testing.assert_array_equal(got, want[:small_first])
    for first, last, cache, tight in (
            (0, 1023, large, False), (1023, 1024, large, False), (1024, 1025, large, False),
            (1025, 4901, large, False), (4901, 7449, small - 1, False), (7449, 9099, small, False),
            (9099, 9999, 0, True), (9999, 12288, large, False), (0, 12288, large, False)):
        got = _rows(worker, 2, after, None, first, last, outputs, cache, tight)
        np.testing.assert_array_equal(got, want[first:last])


@native_only
@pytest.mark.parametrize("shots", [1024, 2048, 4096])
def test_repeating_a_call_that_fits_the_tables(shots):
    """The last few levels split, but the tables hold all the shots of the call."""
    worker = engine.prepare(_wide("random-12-40-60-1")).engine
    outputs = worker.fault_columns()[0] - len(worker.fault_rows)
    after = np.random.default_rng(1234).integers(1 << 64, size=(shots // 256, 4), dtype=np.uint64)
    want = _rows(worker, 2, after, None, 0, shots, outputs, 1 << 23, False)
    before = worker.steps
    # A partial block must be a hit too. A full replay alone could
    # reactivate a table even after a premature cut.
    np.testing.assert_array_equal(_rows(worker, 2, after, None, 113, 145, outputs, 1 << 23, False), want[113:145])
    assert worker.steps == before
    got = _rows(worker, 2, after, None, 0, shots, outputs, 1 << 23, False)
    np.testing.assert_array_equal(got, want)
    assert worker.steps == before


@native_only
def test_a_replayed_block_after_a_miss_and_a_partial_block():
    circuit = _wide("random-12-40-60-1")
    worker = engine.prepare(circuit).engine
    outputs = worker.fault_columns()[0] - len(worker.fault_rows)
    states = np.random.default_rng(44278).integers(1 << 64, size=(64, 4), dtype=np.uint64)
    fresh = np.random.default_rng(111).integers(1 << 64, size=(1, 4), dtype=np.uint64)
    want = _rows(worker, 2, states, None, 0, 16384, outputs, 1 << 23, False)
    # Probe a different stream. A partial table hit must not carry any
    # of its outcome bits into the ordinary draw.
    oracle = engine.prepare(circuit).engine
    expected = _rows(oracle, 2, fresh, None, 0, 256, outputs, 0, True)
    np.testing.assert_array_equal(_rows(worker, 2, fresh, None, 0, 256, outputs, 1 << 23, False), expected)
    before = worker.steps
    np.testing.assert_array_equal(_rows(worker, 2, states, None, 113, 145, outputs, 1 << 23, False), want[113:145])
    assert worker.steps > before
    before = worker.steps
    np.testing.assert_array_equal(_rows(worker, 2, states, None, 0, 256, outputs, 1 << 23, False), want[:256])
    assert worker.steps == before


@native_only
def test_team_replays_across_the_table_budget():
    """Whole and partial draws can change both the number of workers and their space."""
    circuit = _wide("random-12-40-60-1")
    worker, oracle = (engine.prepare(circuit).engine for _ in range(2))
    outputs = worker.fault_columns()[0] - len(worker.fault_rows)
    states = np.random.default_rng(44278).integers(1 << 64, size=(17, 4), dtype=np.uint64)
    want = _rows(oracle, 2, states, None, 0, 17 * 256, outputs, 0, True)
    # Two workers get eight blocks each, enough for several decisions
    # on the same task before the team and its table budget change.
    for team, first, count, extra in ((2, 0, 4096, 0), (4, 0, 4096, 0), (1, 113, 97, -1),
                                      (2, 257, 2048, 1), (4, 1, 1024, 0), (1, 0, 4096, -1),
                                      (4, 113, 4096, 0), (2, 1, 4096, 1)):
        got = np.empty((count, outputs), np.uint8)
        worker.rows(states, first, first + count, None, got, (1 << 19) + extra, False, None, team)
        np.testing.assert_array_equal(got, want[first:first + count])


def test_the_rows_follow_the_law(version):
    for q, seed in ((2, 0), (2, 1), (2, 2), (3, 0), (3, 1)):
        rng = np.random.default_rng([q, seed, 9])
        circuit = _random_circuit(rng, q, 3 if q == 2 else 2, 50)
        prepared = engine.prepare(circuit)
        law = prepared.engine.law(np.zeros(0, dtype=np.uint32), np.zeros(3, dtype=np.uint32))
        shots = 40 * 256
        after, _ = _inputs(rng, q, 0, 40)
        rows = _rows(prepared.engine, q, after, None, 0, shots, 3)
        counts = np.bincount(rows @ q**np.arange(2, -1, -1), minlength=q**3)
        assert not counts[law < 1e-12].any()
        live = law > 1e-12
        chi = ((counts[live] - shots * law[live])**2 / (shots * law[live])).sum()
        assert chi < live.sum() + 6 * np.sqrt(2 * live.sum()) + 6


@native_only
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_both_versions_make_the_same_plan(q):
    turn = {2: 8, 3: 9}.get(q)
    for seed in range(12):
        rng = np.random.default_rng([q, seed, 2])
        n = int(rng.integers(1, 5 if q == 2 else 3))
        circuit = _random_circuit(rng, q, n, int(rng.integers(8, 60)))
        faults = _random_faults(rng, circuit, int(rng.integers(0, 20)))
        written = state.normal_form(circuit, faults)
        for merge in range(3):
            normal, checks = (written, np.zeros((0, len(faults)))) if not merge else state.simplify(written, merge == 2)
            plan = state.make_plan(normal, 0, 1 << 80)
            setup = engine.native_setup(NATIVE, _Sweep(circuit), faults, merge, 1, 1 << 80)
            angles = np.rint(normal.phases * turn).astype(np.int64) % turn if turn else normal.phases
            want = (normal.axes, angles, normal.outputs, normal.axis_faults, normal.output_faults, normal.gates, checks)
            for a, b in zip(setup.normal(), want):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(setup.order(), plan.order)
            np.testing.assert_array_equal(setup.outputs(), plan.outputs)
            steps = [(True, s.index, bool(s.grow), s.x, s.z, s.digit.tolist()) if isinstance(s, state.Rotate) else
                     (False, s.outcome, False, s.x, s.z, None) for s in plan.steps]
            assert [(*s[:5], None if s[5] is None else s[5].tolist()) for s in setup.steps()] == steps
            assert (setup.width, setup.num_coins, setup.num_outcomes) == (plan.width, plan.num_coins, plan.num_outcomes)


@native_only
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_without_faults_the_plan_has_the_quiet_form(q):
    """`prepare` reads the noiseless values from it then."""
    turned = 0
    for seed in range(40):
        rng = np.random.default_rng([q, seed, 4])
        sweep = _Sweep(_random_circuit(rng, q, int(rng.integers(1, 5)), int(rng.integers(8, 90))))
        plain = engine.native_setup(NATIVE, sweep, (), 1, 1, 1 << 80).normal()
        for a, b in zip(plain[:3], engine.native_setup(NATIVE, sweep, (), 2, -1).normal()):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)
        turned += len(plain[0]) > 1
    assert turned >= 10


# ---------------------------------------------------------------------- numbers and limits
def test_the_roots_of_unity():
    for n in (3, 5, 7, 9, 16, 11, 65537, 2147483629):
        few = np.arange(min(n, 4000), dtype=np.int64)
        a = np.unique(np.concatenate([few, n - 1 - few, np.arange(9, dtype=np.int64) * n // 8 % n]))
        re_, im = engine._roots(a, n)
        exact = 2 * np.pi * np.where(2 * a > n, a - n, a) / n
        assert max(np.abs(re_ - np.cos(exact)).max(), np.abs(im - np.sin(exact)).max()) < 5e-16
    re_, im = engine._roots(np.arange(16), 16)
    assert re_[0] == im[4] == 1 and im[0] == re_[4] == re_[12] == im[8] == 0 and abs(re_[2] - im[2]) < 2e-16


@pytest.mark.parametrize("bits", [8, 12, 16, 20])
def test_the_rounding_stays_below_its_bound(version, bits):
    """On coarse grids, where the error is far above that of the arithmetic."""
    seen = 0
    for q, seed in itertools.chain(((2, s) for s in range(12)), ((3, s) for s in range(6))):
        rng = np.random.default_rng([q, seed, 3])
        circuit = _random_circuit(rng, q, 3 if q == 2 else 2, 60)
        prepared = engine.prepare(circuit, grid=bits)
        plan = state.make_plan(state.simplify(state.normal_form(circuit))[0], 0)
        opens = [len(s.x) - 1 for s in plan.steps if isinstance(s, state.Measure)]
        bound = sum(np.sqrt(2 * q**k) * 2.0**-bits + 2.0**-40 for k in opens)
        want = dense.detector_law(circuit, [], reference="zero").reshape(-1)
        got = prepared.engine.law(np.zeros(0, dtype=np.uint32), np.zeros(3, dtype=np.uint32))
        distance = np.abs(got - want).sum() / 2
        assert distance <= bound + 1e-12
        seen += distance > 1e-9
    assert seen or bits > 12


def test_a_state_too_large_is_refused(version):
    circuit = Circuit(2, 3)
    for a in (0, 1):
        circuit.add_gate("H", a)
        circuit.add_gate("T", a)
    circuit.add_gate("CNOT", 0, 1)
    for a in (0, 1):
        circuit.add_gate("T", a)
        circuit.add_gate("H", a)
    for a in (0, 1):
        circuit.add_gate("M", a)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert engine.prepare(circuit, limit=48 * 9).width == 2
    with pytest.raises(MagicCircuitError, match="STATE_TOO_LARGE.*432 bytes, and the limit is 431") as error:
        engine.prepare(circuit, limit=48 * 9 - 1)
    assert circuit.operations[error.value.gates[0]].name == "T"


# ---------------------------------------------------------------------- the sampler
def _refused(q: int, seed: int) -> Circuit:
    """A circuit without noise whose T gates do not commute."""
    for more in itertools.count():
        rng = np.random.default_rng([q, seed, more, 4])
        circuit = _random_circuit(rng, q, 3 if q == 2 else 2, 45)
        try:
            model(circuit)
        except MagicCircuitError as error:
            if error.code == "NONCOMMUTING_T_GATES":
                return circuit


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_rows_depend_on_the_number_of_the_shot_alone(version, q):
    for seed in range(4):
        circuit = _refused(q, seed)
        with pytest.raises(MagicCircuitError):
            compile_sampler(circuit, seed=seed)
        sampler = engine.StateSampler(circuit, seed)
        want = np.hstack(sampler.sample(3000))
        assert want.shape == (3000, 3) and want.dtype == np.int64
        split = engine.StateSampler(circuit, seed)
        parts = [np.hstack(split.sample(n, threads=t)) for n, t in ((1, 1), (0, 1), (1, 1), (254, 1), (3, 2), (1741, 3), (1000, 2))]
        np.testing.assert_array_equal(np.vstack(parts), want)
        # A limit that leaves room for one shot at a time.
        tight = engine.StateSampler(circuit, seed, np.uint8, limit=48 * q**sampler.width)
        rows = np.hstack(tight.sample(3000, threads=4))
        assert rows.dtype == np.uint8
        np.testing.assert_array_equal(rows, want)


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_values_are_shifts_from_the_noiseless_ones(version, q):
    circuit = _refused(q, 0)
    # An outcome that is always q - 1 is reported as 0.
    circuit.add_gate("RESET", 0)
    circuit.add_gate("X_INV", 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    # The detectors come before the observables.
    fixed = sum(op.name == "DETECTOR" for op in circuit.operations) - 1
    detectors, _ = engine.StateSampler(circuit, 1).sample(500)
    assert not detectors[:, fixed].any()
    law = engine.prepare(circuit).engine.law(np.zeros(0, dtype=np.uint32), np.zeros(4, dtype=np.uint32)).reshape((q,) * 4)
    assert np.isclose(law.take(q - 1, axis=fixed).sum(), 1)


def _noiseless(law) -> list:
    """The value of each output that always has the same one, and 0 for the others."""
    marginals = [law.sum(axis=tuple(k for k in range(law.ndim) if k != j)) for j in range(law.ndim)]
    return [int(m.argmax()) if m.max() > 1 - 1e-9 else 0 for m in marginals]


def test_a_fixed_value_that_only_the_law_shows(version):
    """The CCZ turns the T gate onto an axis that does not commute with the output, which is 1 in every shot."""
    circuit = Circuit(3, 2)
    for name, *targets in (("X", 1), ("X", 2), ("H", 0), ("CCZ", 0, 1, 2), ("H", 0), ("T_INV", 0), ("M", 0)):
        circuit.add_gate(name, targets if name == "CCZ" else targets[0])
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert dense.detector_law(circuit, [], reference="zero")[1] > 1 - 1e-12
    assert not engine.StateSampler(circuit, 1).sample(1000)[0].any()


@pytest.mark.parametrize("q,n,count", [(2, 3, 250), (3, 2, 60), (5, 2, 25), (7, 1, 15), (7, 2, 12), (11, 1, 15), (13, 1, 15)])
def test_the_subtracted_values_are_those_of_the_exact_law(version, q, n, count, monkeypatch):
    fixed = hard = 0
    for seed in range(count if version == "native" else count // 4):
        rng = np.random.default_rng([q, n, seed, 10])
        # Nothing but Zs of the first qudits at the end, and few gates that mix, so that many outputs are fixed.
        circuit = _random_circuit(rng, q, n, int(rng.integers(6, 30)))
        law = dense.detector_law(circuit, [], reference="zero")
        want = _noiseless(law)
        zero = np.zeros(0, dtype=np.uint32), np.zeros(law.ndim, dtype=np.uint32)
        got = engine.prepare(circuit, reference=True).engine.law(*zero).reshape(law.shape)
        np.testing.assert_allclose(got, np.roll(law, tuple(-v for v in want), tuple(range(law.ndim))), atol=1e-10)
        fixed += sum(v != 0 for v in want)
        # The exact sum alone, for every output.
        quiet, _ = state.simplify(state.normal_form(circuit), True)
        turn = {2: 8, 3: 9}.get(q)
        angles = np.rint(quiet.phases * turn).astype(np.int64) % turn if turn else quiet.phases
        for j, output in enumerate(quiet.outputs):
            marginal = law.sum(axis=tuple(k for k in range(law.ndim) if k != j))
            value, = engine._expected(q, quiet.axes, angles, output[None])
            assert value == (int(marginal.argmax()) if marginal.max() > 1 - 1e-9 else None)
            hard += value is None
    assert hard and (fixed or q > 2 or version == "numpy")


def test_values_that_are_taken_from_shots_give_a_warning(version, monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        test_a_fixed_value_that_only_the_law_shows(version)
    monkeypatch.setattr(engine, "_TERMS", 0)
    with pytest.warns(RuntimeWarning, match=r"too costly to compute: D0\. .* 256 noiseless shots"):
        test_a_fixed_value_that_only_the_law_shows(version)


@pytest.mark.parametrize("n", [8, 9, 5, 7, 101, 8209])
def test_the_primes_hold_a_root_of_unity(n):
    primes, roots = engine._primes(n)
    assert len(set(primes.tolist())) == 4
    for p, r in zip(primes.tolist(), roots):
        assert 2**30 < p < 2**31 and p % n == 1 and all(p % d for d in range(2, 46341))
        assert pow(r, n, p) == 1 and all(pow(r, k, p) != 1 for k in range(1, n))


@pytest.mark.parametrize("threads,error", [(0, ValueError), (-1, ValueError), ("a", TypeError), (1.5, TypeError)])
def test_threads_are_checked_as_by_the_other_sampler(threads, error):
    accepted = Circuit(1, 2)
    accepted.add_gate("M", 0)
    accepted.add_gate("DETECTOR", expr="rec[0]")
    messages = []
    for sampler in (engine.StateSampler(_refused(2, 0), 1), compile_sampler(accepted)):
        with pytest.raises(error) as raised:
            sampler.sample(10, threads=threads)
        messages.append(str(raised.value))
    assert messages[0] == messages[1]


def _three_turns(q: int) -> Circuit:
    circuit = Circuit(1, q)
    for name in ("H", "T", "H", "T", "H", "M"):
        circuit.add_gate(name, 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    return circuit


def test_a_shot_with_too_much_work_is_refused(version):
    assert engine.StateSampler(_three_turns(101), 1).sample(3)[0].shape == (3, 1)
    with pytest.raises(MagicCircuitError, match="STATE_TOO_LARGE.* ns .*dimension 65537, and the limit is 30000000000"):
        engine.prepare(_three_turns(65537))
    # Both versions count the same steps.
    text = []
    for native in (NATIVE or False, False):
        with pytest.MonkeyPatch.context() as patch, pytest.raises(MagicCircuitError) as error:
            patch.setattr(_backend, "_native_module", native)
            engine.prepare(_three_turns(101), work=1000)
        text.append(str(error.value))
    assert text[0] == text[1]


LARGE = """
import resource, sys
from sdim import Circuit, _backend, _magic_engine
if sys.argv[1] == "numpy":
    _backend._native_module = False
q = 2147483629
def one(*gates):
    circuit = Circuit(2, q)
    for name, *targets in gates:
        circuit.add_gate(name, *targets)
    return circuit
circuits = [one(("H", 0), ("M", 0)),
            one(("H", 0), ("T", 1), ("M", 0)),
            one(("X", 0), ("T", 0), ("N1", 0), ("CNOT", 0, 1), ("M", 0), ("M", 1)),
            one(("H", 0), ("T", 0), ("T_INV", 0), ("H_INV", 0), ("X", 0), ("M", 0)),
            one(("H", 0), ("CNOT", 0, 1), ("T", 1), ("M", 1), ("M", 0))]
start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
for circuit in circuits:
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    sampler = _magic_engine.StateSampler(circuit, seed=1)
    assert sampler.width == 0
    print(sampler.sample(600, threads=1)[0].reshape(-1).tolist())
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - start
assert peak < (1 << 28 if sys.platform == "darwin" else 1 << 18), peak  # 256 MiB, in bytes or KiB
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs resource")
def test_circuits_without_a_state_take_little_memory_at_the_largest_q():
    text = {}
    for name in ("numpy", *(("native",) if NATIVE else ())):
        done = subprocess.run([sys.executable, "-c", LARGE, name], capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr
        text[name] = done.stdout
    assert len(set(text.values())) == 1
    rows = [json.loads(line) for line in text["numpy"].splitlines()]
    assert len(set(rows[0])) == 600 and max(rows[0]) > 2**30


@native_only
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs timers")
def test_a_signal_ends_the_search():
    circuit = _random_circuit(np.random.default_rng(1), 2, 30, 6000, measured=30)
    sweep = _Sweep(circuit)

    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    old = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        with pytest.raises(Stop):
            while True:
                engine.native_setup(NATIVE, sweep)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@native_only
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs timers")
@pytest.mark.parametrize("threads", [1, 3])
def test_a_signal_ends_a_long_call(threads):
    sampler = engine.StateSampler(_open_layers(2, 16, 0.05), 1)

    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    old = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        begin = time.perf_counter()
        with pytest.raises(Stop):
            sampler.sample(100_000, threads=threads)
        assert time.perf_counter() - begin < 30
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert sampler._next == 0


def test_an_interrupted_thread_does_not_hide_the_cause():
    """A thread can note that it was interrupted before the calling thread has noted what its signal handler raised."""
    class Stop(Exception):
        pass

    caller, busy, failures = threading.get_ident(), threading.Event(), []

    def task(i):
        if threading.get_ident() != caller:
            busy.wait(10)
            raise RuntimeError("the call was interrupted")
        busy.set()
        limit = time.monotonic() + 10
        while not failures and time.monotonic() < limit:
            time.sleep(0.001)
        raise Stop

    with pytest.raises(Stop):
        engine._run(task, 100, 2, failures=failures)
    assert [type(error) for error in failures] == [RuntimeError, Stop]


def test_an_interrupted_call_alone_says_so():
    def task(i):
        raise RuntimeError("the call was interrupted")

    with pytest.raises(RuntimeError, match="the call was interrupted"):
        engine._run(task, 3, 2)


@native_only
@pytest.mark.parametrize("q,n,gates,count", [(2, 4, 60, 60), (2, 6, 120, 25), (3, 3, 45, 40), (5, 2, 30, 20)])
def test_the_width_is_that_of_the_separate_count(q, n, gates, count):
    """`magic_order.cpp` against `sdim._magic_order`, in the order of the circuit and in the one it finds."""
    lower = 0
    for seed in range(count):
        rng = np.random.default_rng([q, n, gates, seed, 11])
        circuit = _random_circuit(rng, q, n, gates, measured=n)
        problem = _order.pure(_order.rotations_of(circuit))
        # Without the merge both have one rotation for each T gate.
        setups = [engine.native_setup(NATIVE, _Sweep(circuit), (), 0, order) for order in (0, 1)]
        assert setups[0].width == _order.width_of(problem)
        assert setups[1].width == _order.width_of(problem, setups[1].order().tolist()) <= setups[0].width
        lower += setups[1].width < setups[0].width
        if len(problem.axes) <= 8:
            best = _order.optimal_width(problem)
            assert best is None or best <= setups[1].width
    assert lower or q == 5


def _toffolis(random: bool) -> Circuit:
    """T gates that don't commute, a detector D0 that is always 1, and D1 that is random without noise or always 0."""
    circuit = Circuit(4, 2)
    for name, *targets in (("X", 1), ("X", 2), ("H", 0), ("CCZ", 0, 1, 2), ("H", 0), ("H", 1), ("CCZ", 0, 1, 2), ("H", 1)):
        circuit.add_gate(name, targets if name == "CCZ" else targets[0])
    circuit.add_gate("H" if random else "I", 3)
    for a in (0, 1, 2, 3):
        circuit.add_gate("M", a)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("DETECTOR", expr="rec[3]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]")
    return circuit


def test_every_reason_for_a_refusal_counts(version):
    """The first refusal must not hide a second one that the engine does not take."""
    good, bad = _toffolis(False), _toffolis(True)
    law = dense.detector_law(good, [], reference="zero")
    assert law.max() > 1 - 1e-12 and np.unravel_index(law.argmax(), law.shape) == (1, 0, 0)
    for circuit in (good, bad):
        with pytest.raises(MagicCircuitError, match="NONCOMMUTING_T_GATES"):
            compile_sampler(circuit)
    sampler = compile_sampler(good, seed=1, _state=True)
    assert isinstance(sampler, engine.StateSampler)
    assert not np.hstack(sampler.sample(1000)).any()
    with pytest.raises(MagicCircuitError, match="NONDETERMINISTIC_DETECTOR.*: D1[.]") as error:
        compile_sampler(bad, _state=True)
    assert error.value.targets == ("D1",)
    # The same with decisions, which may vary.
    rows = compile_decision_sampler(good, ["rec[0]", "rec[3]"], 1, _state=True).sample(100)
    assert (rows[2] == [1, 0]).all() and not rows[0].any()
    with pytest.raises(MagicCircuitError, match="NONDETERMINISTIC_DETECTOR"):
        compile_decision_sampler(bad, ["rec[3]"], _state=True)
    # What the message proposes works: without the detector the circuit passes, and a decision has the values.
    assert "Leave them out" in str(error.value) and "as decisions" in str(error.value)
    left = Circuit(4, 2)
    left.operations = [op for op in bad.operations if getattr(op, "params", None) != {"expr": "rec[3]"}]
    assert len(left.operations) == len(bad.operations) - 1
    assert not np.hstack(compile_sampler(left, 1, _state=True).sample(100)).any()
    values = compile_decision_sampler(left, ["rec[3]"], 1, _state=True).sample(1000)[2]
    assert 400 < values.sum() < 600
    codes = set()
    for q in (2, 3, 5):
        for seed in range(6):
            circuit = _refused(q, seed)
            shifts = dense.detector_law(circuit, [], reference="zero")
            vary = [j for j in range(3) if shifts.sum(axis=tuple(k for k in range(3) if k != j)).max() < 1 - 1e-9]
            try:
                compile_sampler(circuit, _state=True)
                assert not vary
            except MagicCircuitError as error:
                codes.add(error.code)
                assert error.targets == tuple(("D0", "D1", "L0")[j] for j in vary)
    assert codes == {"NONDETERMINISTIC_DETECTOR"}


def test_the_set_up_draws_few_slow_shots(version, monkeypatch):
    drawn = []
    rows = engine.Engine.rows
    monkeypatch.setattr(engine.Engine, "rows", lambda self, *a, **k: (drawn.append(a[2] - a[1]), rows(self, *a, **k))[1])
    # Never fewer than two, and they show that this detector is random.
    for q in (5003, 7001):
        drawn.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            engine.StateSampler(_three_turns(q), 1)
        assert version == "native" or sum(drawn) == 2
        with pytest.raises(MagicCircuitError, match="NONDETERMINISTIC_DETECTOR.*: D0[.]"):
            engine.StateSampler(_three_turns(q), 1, strict=True)
    # Fewer shots than a block. The warning says how many.
    monkeypatch.setattr(engine, "_TERMS", 0)
    circuit = _toffolis(False)
    monkeypatch.setattr(engine, "_DRAWS", 1)  # so that the cost is counted and no bound
    monkeypatch.setattr(engine, "_DRAWS", 10 * engine.prepare(circuit).cost)
    with pytest.warns(RuntimeWarning, match="D0.* one value in 10 noiseless shots"):
        assert not np.hstack(engine.StateSampler(circuit, 1).sample(100)).any()


def test_threads_and_failed_calls_leave_the_rows_alone(version):
    for q in (2, 3):
        circuit = _refused(q, 1)
        want = np.hstack(engine.StateSampler(circuit, 5).sample(1500))
        for split in ((700, 800), (1, 1499), (256, 1244)):
            sampler = engine.StateSampler(circuit, 5)
            parts = [np.hstack(sampler.sample(n, threads=t)) for n, t in zip(split, (3, 2))]
            np.testing.assert_array_equal(np.vstack(parts), want)
        # The last conversion fails, as it does without memory.
        sampler = engine.StateSampler(circuit, 5)
        first = np.hstack(sampler.sample(100))
        # Short calls of the extension have the dtype from the start, so this one goes the other way.
        sampler.dtype, sampler._short, kept = "no dtype", None, (sampler.dtype, sampler._short)
        with pytest.raises(TypeError):
            sampler.sample(500)
        sampler.dtype, sampler._short = kept
        if sampler._short is not None:
            # A short call that fails after its draws.
            made = sampler._engine
            sampler._engine = SimpleNamespace(whole=lambda *args: (made.whole(*args), 1 // 0))
            with pytest.raises(ZeroDivisionError):
                sampler.sample(500, threads=1)
            sampler._engine = made
        np.testing.assert_array_equal(np.vstack([first, np.hstack(sampler.sample(1400))]), want)


def test_accepted_circuits_keep_their_sampler():
    circuit = Circuit(1, 2)
    for name in ("H", "T", "T_INV", "M_X"):
        circuit.add_gate(name, 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    assert isinstance(compile_sampler(circuit, _state=True), MagicSampler)


def _decision_circuit(line: str, q: int) -> tuple:
    """(a line of DECISIONS without its faults and outputs, the outputs as decisions)."""
    names = {"R": "RESET", "CX": "CNOT", "S": "P", "T_DAG": "T_INV"}
    n = 1 + max(int(a) for a in re.findall(r"\d+", re.sub(r"OUT \d+", "", line)))
    circuit, records, reads = Circuit(n, q), 0, []
    for part in line.split("; "):
        name, *targets = part.split()
        targets = [int(a) for a in targets]
        if name == "OUT":
            reads.append(records - targets[0])
        elif name in ("CX", "CZ"):
            circuit.add_gate(names.get(name, name), *targets)
        elif name not in ("X", "Z"):
            for a in targets:
                circuit.add_gate(names.get(name, name), a)
                records += name == "M"
    return circuit, reads


@pytest.mark.parametrize("q", [2, 3, 5])
def test_refused_decisions_follow_the_exact_law(version, q):
    codes = set()
    for seed, line in enumerate(DECISIONS.strip().splitlines()):
        circuit, reads = _decision_circuit(line, q)
        if q == 5 and circuit.num_qudits > 2:
            continue
        try:
            compile_decision_sampler(circuit, reads, seed)
            continue
        except MagicCircuitError as error:
            codes.add(error.code)
        sampler = compile_decision_sampler(circuit, iter(reads), seed, np.uint8, _state=True)
        assert isinstance(sampler, engine.StateSampler) and sampler.num_decisions == len(reads)
        detectors, observables, decisions = sampler.sample(20_000 if version == "native" else 3_000)
        assert detectors.shape[1] == observables.shape[1] == 0 and decisions.dtype == np.uint8
        for r in reads:
            circuit.add_gate("DETECTOR", expr=f"rec[{r}]")
        _fits(decisions.astype(np.int64), dense.detector_law(circuit, [], reference="zero"), q)
    assert ("QUBIT_ROTATED_DECISION" if q == 2 else "BORN_DECISION") in codes


@pytest.mark.parametrize("q", [2, 3])
def test_decisions_are_values_and_detectors_are_shifts(version, q):
    circuit = Circuit(3, q)
    circuit.add_gate("X", 0)
    circuit.add_gate("X", 1)
    circuit.add_gate("H", 2)
    circuit.add_gate("T", 2)
    circuit.add_gate("H", 2)
    for a in range(3):
        circuit.add_gate("M", a)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]")
    circuit.add_gate("DECISION", index=1, rec=-1)
    circuit.add_gate("DECISION", index=0, rec=0)
    with pytest.raises(MagicCircuitError, match="DECISION"):
        compile_decision_sampler(circuit, ["rec[1] + rec[2]"], 3)
    sampler = compile_decision_sampler(circuit, ["rec[1] + rec[2]"], 3, _state=True)
    parts = [sampler.sample(n, threads=2) for n in (100, 700, 1200)]
    detectors, observables, decisions = (np.vstack(a) for a in zip(*parts))
    assert (sampler.num_detectors, sampler.num_observables, sampler.num_decisions) == (1, 1, 3)
    assert not detectors.any() and not observables.any()
    assert (decisions[:, 0] == 1).all() and len(np.unique(decisions[:, 1])) == q
    np.testing.assert_array_equal(decisions[:, 2], (decisions[:, 1] + 1) % q)
    whole = compile_decision_sampler(circuit, ["rec[1] + rec[2]"], 3, _state=True).sample(2000)
    np.testing.assert_array_equal(whole[2], decisions)


def test_decisions_that_stay_with_their_sampler_or_stay_refused():
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    assert isinstance(compile_decision_sampler(circuit, [0], _state=True), DecisionSampler)
    # A detector that is random without noise is no question of the engine.
    circuit.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(MagicCircuitError, match="NONDETERMINISTIC_DETECTOR"):
        compile_decision_sampler(circuit, [0], _state=True)
    # `test_outputs_that_read_the_axes` finds one with a state.
    refused = 0
    for line in DECISIONS.strip().splitlines():
        rotated, reads = _decision_circuit(line, 2)
        exprs = [f"rec[{r}]" for r in reads]
        if engine.StateSampler(rotated, decisions=exprs).width:
            refused += 1
            with pytest.raises(MagicCircuitError, match="STATE_TOO_LARGE"):
                engine.StateSampler(rotated, limit=50, decisions=exprs)
    assert refused


def test_noisy_decisions_follow_the_exact_law(version):
    seen = 0
    for seed in range(12):
        rng = np.random.default_rng([seed, 12])
        circuit = _random_circuit(rng, 2, 3, 20)
        circuit.operations[:] = [op for op in circuit.operations if op.name != "LOGICAL_OBSERVABLE"]
        # The outputs of the circuit, read as decisions.
        exprs = [op.params["expr"] for op in circuit.operations if op.name == "DETECTOR"]
        noisy, tables = _noisy(circuit, rng, 0.2)
        while np.prod([len(t) for *_, t in tables]) > 700:
            noisy, tables = _noisy(circuit, rng, 0.2)
        bare = Circuit(3, 2)
        bare.operations.extend(op for op in noisy.operations if op.name != "DETECTOR")
        try:
            compile_decision_sampler(bare, exprs)
            continue
        except MagicCircuitError as error:
            assert error.code in engine.CODES
        rows = compile_decision_sampler(bare, exprs, seed, _state=True).sample(40_000 if version == "native" else 4_000)[2]
        _fits(rows, _exact(circuit, tables), 2)
        seen += 1
    assert seen >= 4


def _noisy(circuit, rng, p: float) -> tuple:
    """(the circuit with noise after some gates, [(after, qudits, {pauli: probability})])."""
    q, n = circuit.dimension, circuit.num_qudits
    noisy, tables = Circuit(n, q), []
    last = max(i for i, op in enumerate(circuit.operations) if op.name not in ("M", "M_X", "DETECTOR", "LOGICAL_OBSERVABLE"))
    places = set(rng.choice(last + 1, size=4, replace=False).tolist())
    for i, op in enumerate(circuit.operations):
        targets = [a for a in (op.qudit_index, op.target_index) if a is not None]
        noisy.add_gate(op.name, *targets, **{k: v for k, v in (op.params or {}).items()})
        if i in places:
            two = n > 1 and rng.random() < 0.5
            qudits = tuple(rng.choice(n, size=1 + two, replace=False).tolist())
            if rng.random() < 0.5:
                noisy.add_gate(f"N{1 + two}", *qudits, prob=p)
                paulis = [v for v in itertools.product(range(q), repeat=2 * len(qudits)) if any(v)]
                table = dict.fromkeys(paulis, p / len(paulis))
            else:
                paulis = {tuple(int(v) for v in rng.integers(q, size=2 * len(qudits))) for _ in range(3)}
                table = {v: p / 3 for v in paulis if any(v)} or {(1,) * (2 * len(qudits)): p}
                noisy.add_gate(f"N{1 + two}", *qudits, pauli_probs=table)
            tables.append((i, qudits, {**table, (0,) * (2 * len(qudits)): 1 - sum(table.values())}))
    return noisy, tables


def _exact(circuit, tables) -> np.ndarray:
    """The law of the raw outputs, by the dense simulator for each combination of faults."""
    total = 0
    for paulis in itertools.product(*(table.items() for *_, table in tables)):
        weight = np.prod([p for _, p in paulis])
        forced = [dense.Fault(after, a, v[2 * j], v[2 * j + 1]) for (after, qudits, _), (v, _) in zip(tables, paulis)
                  for j, a in enumerate(qudits) if v[2 * j] or v[2 * j + 1]]
        total = total + weight * dense.detector_law(circuit, forced, reference="zero")
    return total


def _fits(rows, law, q: int) -> None:
    counts = np.bincount(rows @ q**np.arange(rows.shape[1] - 1, -1, -1), minlength=law.size)
    want = len(rows) * law.reshape(-1)
    assert not counts[want < 1e-9].any()
    # Cells with few shots go together.
    small = want < 10
    a, b = np.append(counts[~small], counts[small].sum()), np.append(want[~small], want[small].sum())
    a, b = a[b > 0], b[b > 0]
    chi, free = ((a - b)**2 / b).sum(), max(1, len(b) - 1)
    assert chi < free + 5 * np.sqrt(2 * free) + 5


def test_noisy_rows_follow_the_exact_law(version):
    """Refused qubit circuits, against their density matrices."""
    seen = 0
    for seed in range(60):
        quiet, noisy, tables = _merged_gates.circuit(seed)
        try:
            model(noisy)
            continue
        except MagicCircuitError:
            seen += 1
        # Nothing here is always 1 without noise, so the shifts are the raw values.
        rows = np.hstack(engine.StateSampler(noisy, seed).sample(40_000 if version == "native" else 4_000))
        _fits(rows, _density_law(quiet, tables), 2)
    assert seen >= 10


@pytest.mark.parametrize("q", [2, 3])
def test_noise_of_every_kind_follows_the_exact_law(version, q):
    for seed in range(4):
        rng = np.random.default_rng([q, seed, 6])
        circuit = _random_circuit(rng, q, 2, 25)
        noisy, tables = _noisy(circuit, rng, 0.2)
        # Fewer combinations, since the dense simulator takes them one by one.
        while np.prod([len(t) for *_, t in tables]) > 700:
            noisy, tables = _noisy(circuit, rng, 0.2)
        sweep = _Sweep(circuit)
        shift = _noiseless(dense.detector_law(circuit, [], reference="zero"))
        law = _exact(circuit, tables)
        law = np.roll(law, tuple(-int(v) for v in shift), tuple(range(law.ndim)))
        assert law.ndim == sweep.num_detectors + sweep.num_observables
        _fits(np.hstack(engine.StateSampler(noisy, seed).sample(40_000 if version == "native" else 8_000)), law, q)


@native_only
@pytest.mark.parametrize("q", [2, 3, 5])
def test_noisy_rows_do_not_depend_on_the_calls(q, monkeypatch):
    for seed in range(4):
        rng = np.random.default_rng([q, seed, 7])
        noisy, _ = _noisy(_refused(q, seed), rng, 0.3)
        sampler = engine.StateSampler(noisy, seed)
        want = np.hstack(sampler.sample(5000, threads=1))
        split = engine.StateSampler(noisy, seed)
        calls = ((1, 1), (1, 2), (253, 1), (1, 1), (3, 2), (1741, 3), (500, 1), (2500, 4))
        assert sum(n for n, _ in calls) == 5000
        np.testing.assert_array_equal(np.vstack([np.hstack(split.sample(n, threads=t)) for n, t in calls]), want)
        tight = engine.StateSampler(noisy, seed, limit=48 * q**sampler.width)
        np.testing.assert_array_equal(np.hstack(tight.sample(5000, threads=4)), want)
        with monkeypatch.context() as patch:
            patch.setattr(_backend, "_native_module", False)
            slow = engine.StateSampler(noisy, seed)
            assert isinstance(slow._engine, engine.Engine)
            np.testing.assert_array_equal(np.vstack([np.hstack(slow.sample(n)) for n in (300, 900)]), want[:1200])


@native_only
def test_a_walk_of_other_rows_is_refused():
    quiet, noisy, _ = _merged_gates.circuit(1)
    sampler = engine.StateSampler(noisy, 1)
    other = engine.prepare(quiet).engine
    states, out = np.ones((1, 4), dtype=np.uint64), np.empty((256, quiet.num_qudits), dtype=np.uint8)
    with pytest.raises(ValueError, match="the walk is not one of these rows"):
        other.rows(states, 0, 256, sampler._walk, out, 0, False)


def _pairs(seed: int) -> Circuit:
    """Pairs of T gates about one axis, some with a fault or another axis between them."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 4))
    circuit = Circuit(n, int(rng.choice([2, 2, 3, 5])))
    for name in rng.choice(["H", "P", "T", "T_INV", "PAIR", "PAIR", "CNOT", "N1"], size=int(rng.integers(6, 24))).tolist():
        a = int(rng.integers(n))
        if name == "CNOT":
            if n > 1:
                circuit.add_gate(name, a, (a + 1) % n)
        elif name == "N1":
            circuit.add_gate(name, a, prob=0.1, noise_channel="d")
        elif name == "PAIR":
            circuit.add_gate("T", a)
            circuit.add_gate(*[("I", a), ("H", a), ("Z", a)][int(rng.integers(3))])
            circuit.add_gate("T_INV", a)
        else:
            circuit.add_gate(name, a)
    circuit.add_gate("M", 0)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
    return circuit


@native_only
def test_the_short_way_to_the_engine_changes_nothing(monkeypatch):
    """`clashing` finds only circuits that `model` refuses, and rows and errors are those of the way through `model`."""
    from sdim import magic
    from sdim.magic import _Sweep, model

    def result(circuit):
        try:
            sampler = compile_sampler(circuit, 1, _state=True)
        except MagicCircuitError as error:
            return error.code, str(error), error.targets
        return type(sampler), np.hstack(sampler.sample(50)).tobytes()

    short = merged = 0
    clashing = engine.clashing
    for seed in range(1500):
        circuit = _pairs(seed)
        if clashing(_Sweep(circuit)) is None:
            continue
        short += 1
        with pytest.raises(MagicCircuitError) as error:
            model(circuit)
        assert error.value.code in engine.CODES[:2]
        merged += "were merged" in str(error.value)
        found = result(circuit)
        with monkeypatch.context() as patch:
            patch.setattr(engine, "clashing", lambda sweep: None)
            assert result(circuit) == found
    assert short > 100 and merged > 5
    # The analysis isn't started at all.
    monkeypatch.setattr(magic, "model", None)
    assert isinstance(compile_sampler(_toffolis(False), 1, _state=True), engine.StateSampler)


def test_a_second_compile_does_not_repeat_the_sums(version, monkeypatch):
    circuit = _toffolis(False)
    monkeypatch.setattr(engine, "_SEEN", {})
    first = engine.StateSampler(circuit, 1, strict=True).sample(20)
    monkeypatch.setattr(engine, "_expected", None)
    again = engine.StateSampler(circuit, 1, strict=True).sample(20)
    assert (np.hstack(first) == np.hstack(again)).all()


def test_the_runner_ends_with_the_first_exception():
    done, stopped = [], []
    engine._run(done.append, 20, 4)
    assert sorted(done) == list(range(20))
    wait = threading.Event()

    def task(i):
        if i == 0:
            raise ValueError("no")
        wait.wait(20)

    begin = time.perf_counter()
    with pytest.raises(ValueError, match="no"):
        engine._run(task, 8, 3, lambda: (stopped.append(1), wait.set()))
    assert stopped == [1] and time.perf_counter() - begin < 10


def _open_layers(q: int, n: int, noise: float = 0.0) -> Circuit:
    """Layers of T, H and CNOT on n open qudits, and a record of each."""
    rng = np.random.default_rng([q, n])
    circuit = Circuit(n, q)
    for a in range(n):
        circuit.add_gate("H", a)
    for _ in range(4):
        for a in range(n):
            circuit.add_gate("T", a)
            circuit.add_gate("H", a)
        order = rng.permutation(n).tolist()
        for a, b in zip(order[::2], order[1::2]):
            circuit.add_gate("CNOT", a, b)
            if noise:
                circuit.add_gate("N1", a, prob=noise, noise_channel="d")
    for a in range(n):
        circuit.add_gate("M", a)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit


@native_only
@pytest.mark.parametrize("q,n", [(2, 10), (3, 6), (7, 4)])
def test_little_memory_costs_few_steps(q, n):
    """Shots share their states also when each thread has room for a few vectors only, whatever the number of threads."""
    circuit = _open_layers(q, n)
    want, one = None, None
    vector = 16 * q**n
    for limit, threads in ((1 << 30, 1), (20 * vector, 1), (80 * vector, 4), (16 * vector, 4), (5 * vector, 1)):
        sampler = engine.StateSampler(circuit, 3, limit=limit)
        before = sampler._engine.steps
        rows = np.hstack(sampler.sample(2560, threads=threads))
        steps = sampler._engine.steps - before
        if want is None:
            want, one = rows, steps
        np.testing.assert_array_equal(rows, want)
        # Ten blocks. Each shot alone would take about 2,560 times the first level.
        assert steps < 60 * one, (limit, threads, steps / one)


def test_threads_go_before_shared_states():
    for q, width in ((2, 20), (3, 13), (7, 7)):
        size = q**width
        for threads in (1, 4, 16):
            most, keep, tight = engine._room(q, width, 100, threads, 1 << 30)
            assert tight and 1 <= most <= threads
            assert most * (32 * size + 8 * keep) <= 1 << 30
    # A shot of its own needs no room, so noise keeps the threads.
    assert engine._room(2, 23, 100, 4, 1 << 30, 0.0)[0] > engine._room(2, 23, 100, 4, 1 << 30, 1.0)[0]
    assert not engine._room(2, 12, 100, 4, 1 << 30)[2]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("threads", [1, 3])
def test_a_task_that_is_lost_without_memory_is_an_error(threads):
    class Full(list):
        def append(self, _):
            raise MemoryError

    main, stopped = threading.current_thread(), []

    def task(i):
        # With more threads only the others fail, so no exception reaches the calling thread.
        if threads == 1 or threading.current_thread() is not main:
            raise ValueError("no")
        time.sleep(0.05)

    with pytest.raises(MemoryError):
        engine._run(task, 12, threads, lambda: stopped.append(1), Full())
    assert stopped == [1]


@native_only
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning")
def test_a_child_forked_during_a_call_can_draw():
    circuit = _open_layers(2, 14, 0.05)
    want = np.hstack(engine.StateSampler(circuit, 1).sample(20))
    sampler, ended = engine.StateSampler(circuit, 1), []

    def call():
        try:
            sampler.sample(1_000_000, threads=2)
        except RuntimeError:
            ended.append(1)

    thread = threading.Thread(target=call)
    thread.start()
    while _free(sampler._lock):
        time.sleep(0.001)
    time.sleep(0.1)
    child = os.fork()
    if not child:
        status = 1
        try:
            signal.alarm(60)
            status = 0 if (np.hstack(sampler.sample(20)) == want).all() else 2
        finally:
            os._exit(status)
    _, status = os.waitpid(child, 0)
    while thread.is_alive():
        sampler._engine.stop()
        thread.join(0.05)
    assert status == 0 and ended == [1]


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_a_team_of_the_extension_draws_the_rows_of_one_thread(q):
    """Whatever part of the blocks a call takes, and for more threads than blocks too."""
    native = _backend._native()
    if native is None:
        pytest.skip("needs the extension")
    if q < 11:
        circuit = _open_layers(q, 3, 0.02)
    else:                                   # no state fits, so these have none
        circuit = Circuit(2, q)
        for name, a, b in (("CNOT", 0, 1), ("T", 0, None), ("CNOT", 1, 0)):
            circuit.add_gate("N1", 0, prob=0.3, noise_channel="d")
            circuit.add_gate(name, *(x for x in (a, b) if x is not None))
        for a in range(2):
            circuit.add_gate("M", a)
            circuit.add_gate("DETECTOR", expr="rec[-1]")
    sampler = engine.StateSampler(circuit, seed=4)
    made, walk = sampler._engine, sampler._walk
    states = np.ascontiguousarray(sampler._stream.states(0, 9))
    kind, width = np.uint8 if q == 2 else np.uint32, sampler.num_detectors + sampler.num_observables
    for split in (width, width // 2):
        def rows(first, last, threads):
            det, obs = np.zeros((last - first, split), dtype=kind), np.zeros((last - first, width - split), dtype=kind)
            spent = made.rows(states, first, last, walk, det, 1 << 21, False, obs, threads)
            assert spent >= 0
            return np.hstack([det, obs])

        want = rows(0, 9 * 256, 1)
        for first, last in ((0, 9 * 256), (255, 257), (3, 2100), (256, 512), (700, 700)):
            for threads in (1, 2, 3, 4, 40):
                np.testing.assert_array_equal(rows(first, last, threads), want[first:last])


def test_a_call_takes_the_threads_that_its_work_pays_for():
    pace = engine._Pace(1000)
    pace.add(256, 256 * 40, 1)
    assert pace.team(1024, 4) == 1                  # 40 us
    assert pace.team(1 << 20, 4) == 4               # 40 ms
    assert pace.team(1 << 20, 1) == 1
    assert pace.team(8 * 256, 64) == 1              # 82 us
    # One thread took 850 us extra to build its states. The others can
    # build theirs in parallel and still save a third on this call.
    startup = engine._Pace(1000)
    startup.add(256, 256_000 + 850_000, 1)
    startup.add(256, 256_000, 1)
    assert startup.team(2048, 4) == 4
    assert startup.team(1024, 4) == 1
    assert startup.missed > 0
    assert startup.team(1024, 4) == 4
    assert startup.missed == 0
    many = engine._Pace(1000)
    many.add(256, 10**8, 1)                         # the states of one thread take 0.1 s
    many.add(256, 256 * 40, 1)
    assert many.team(1 << 20, 4) == 1               # each other thread would make them again
    assert many.team(1 << 20, 4, fresh=True) == 4   # and so would this one
    later = [many.team(1 << 20, 4) for _ in range(40)]
    assert 4 in later                               # over many calls that pays
    many.add(256, 256 * 40, 4)
    assert many.team(1 << 20, 4) == 4               # now they have them
    slow = engine._Pace(10**6)
    slow.add(1, 10**6, 1)
    assert slow.team(512, 2) == 2


def test_the_work_of_a_call_is_measured_after_the_looks():
    pace = engine._Pace(1000)
    pace.add(256, 256 * 40, 1)
    assert pace.look and pace.work(1000, 512) == 512_000
    pace.look = 0
    assert pace.work(1000, 512) == 512 * 40


@native_only
def test_a_pace_that_falls_slower_once_is_looked_at_again(monkeypatch):
    """The shots get faster with the states that are there. One look that is hardly faster than the last must not end this."""
    sampler, spent = engine.StateSampler(_open_layers(3, 3, 0.02), seed=8), iter([100, 99, 60, 59, 58] + [1] * 9)
    add, team, looks = engine._Pace.add, engine._Pace.team, []

    def timed(self, shots, took, threads):
        looks.append(threads)
        add(self, shots, 1000 * next(spent) * shots, threads)

    def asked(self, shots, threads, fresh=False):
        looks.append("team")
        assert self.shot == 58_000
        return team(self, shots, threads, fresh)

    sampler._pace.look = 16
    monkeypatch.setattr(engine._Pace, "add", timed)
    monkeypatch.setattr(engine._Pace, "team", asked)
    got = sampler.sample(9000, threads=2)
    assert looks[:6] == [1] * 5 + ["team"]
    want = engine.StateSampler(_open_layers(3, 3, 0.02), seed=8).sample(9000, threads=1)
    assert all(map(np.array_equal, got, want))


def _with_observable(q: int) -> Circuit:
    """A circuit with detectors and an observable, whose T gates commute where no state of q > 7 fits."""
    if q <= 7:
        circuit = _open_layers(q, 3, 0.05)
    else:
        circuit = Circuit(2, q)
        for name, *qudits in (("CNOT", 0, 1), ("T", 0), ("CNOT", 1, 0)):
            circuit.add_gate("N1", 0, prob=0.3, noise_channel="d")
            circuit.add_gate(name, *qudits)
        for a in range(2):
            circuit.add_gate("M", a)
            circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


@native_only
@pytest.mark.parametrize("dtype", [np.int64, "auto", np.int32])
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_short_calls_give_the_rows_of_the_others(q, dtype):
    """One call of the extension draws them, from inside a block too. One of less than a block goes the other way."""
    circuit, calls = _with_observable(q), (256, 1024, 300, 212, 512, 0, 1, 255, 768)
    if dtype == "auto" and q == 2147483629:
        dtype = np.uint32
    sampler, plain, count = engine.StateSampler(circuit, 8, dtype), engine.StateSampler(circuit, 8, dtype), []
    draw = sampler._draw_short
    sampler._draw_short = lambda shots: count.append(shots) or draw(shots)
    assert plain._short is None if np.dtype(sampler.dtype) == np.int32 else plain._short
    plain._short = None
    for n in calls:
        got, want = sampler.sample(n, threads=1), plain.sample(n, threads=1)
        for a, b in zip(got, want, strict=True):
            assert a.dtype == b.dtype == sampler.dtype and a.flags.writeable and a.flags.c_contiguous
            np.testing.assert_array_equal(a, b)
        assert sampler._next == plain._next and (sampler._block is None) == (plain._block is None)
    assert count == ([] if np.dtype(sampler.dtype) == np.int32 else [256, 1024, 300, 512, 768])


@native_only
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs timers")
def test_a_signal_ends_a_short_call_that_takes_long():
    """The stream stays where it was, and the next call gives its rows."""
    circuit = _open_layers(2, 16, 0.05)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    sampler = engine.StateSampler(circuit, 1)

    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    old = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.02)
        begin = time.perf_counter()
        with pytest.raises(Stop):
            sampler._draw_short(64 * 256)
        assert time.perf_counter() - begin < 30
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert sampler._next == 0 and sampler._block is None
    want = engine.StateSampler(circuit, 1)
    want._short = None
    assert all(map(np.array_equal, sampler.sample(256, threads=1), want.sample(256, threads=1)))


@native_only
def test_whole_refuses_arguments_that_do_not_fit():
    sampler = engine.StateSampler(_with_observable(3), 1)
    other = engine.StateSampler(_with_observable(2), 1)
    good = dict(base=1, gamma=3, first=0, shots=256, walk=sampler._walk, detectors=sampler.num_detectors, item=4, cache=1 << 19)
    assert len(sampler._engine.whole(**good)) == 3
    for wrong in ({"shots": 0}, {"shots": 64 * 256 + 1}, {"first": -1}, {"first": 256}, {"first": 1, "shots": 64 * 256}, {"detectors": 0}, {"detectors": sampler.num_detectors + 1},
                  {"item": 2}, {"walk": other._walk}):
        with pytest.raises(ValueError, match="do not fit"):
            sampler._engine.whole(**(good | wrong))


@pytest.mark.parametrize("team", [1, 2, 4])
def test_rows_do_not_depend_on_the_team(team, monkeypatch):
    circuit = _open_layers(3, 3, 0.02)
    want = np.hstack(engine.StateSampler(circuit, seed=8).sample(9000, threads=1))
    for most in (0, 1 << 60):                       # threads of Python, threads of the extension
        monkeypatch.setattr(engine, "_TEAM_MOST", most)
        monkeypatch.setattr(engine._Pace, "team", lambda self, shots, threads, fresh=False: min(team, threads))
        sampler = engine.StateSampler(circuit, seed=8)
        rows = [np.hstack(sampler.sample(n, threads=4)) for n in (1, 300, 3000, 0, 5699)]
        np.testing.assert_array_equal(np.vstack(rows), want)


LOOP = "RX 0\nT 0\nX_ERROR(0.1) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"


def test_a_call_gives_the_lock_back_without_memory(version, monkeypatch):
    """`with lock:` leaves the lock held when it has no memory for its end, so no call uses it."""
    circuit = _open_layers(3, 3, 0.02)
    a, b = engine.StateSampler(circuit, seed=8), engine.StateSampler(circuit, seed=8)
    a._lock = lock = _LockWithoutMemory()
    fill = engine.StateSampler._fill

    def failing(self, detectors, observables, threads, frame):
        raise MemoryError
    for shots in (300, 1000, 1):
        with monkeypatch.context() as patch:
            patch.setattr(engine.StateSampler, "_fill", failing)
            with pytest.raises(MemoryError):
                a.sample(shots)
        assert engine.StateSampler._fill is fill and _free(lock)
        assert all(map(np.array_equal, a.sample(shots), b.sample(shots)))
        assert _free(lock)
    loop = magic.compile_loop(from_stim(LOOP), seed=3)
    loop._lock = lock = _LockWithoutMemory()
    counts = loop.counters()
    loop._add_counts({"lines_shots": 2})
    assert loop.counters() == counts | {"lines_shots": counts["lines_shots"] + 2} and _free(lock)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")     # an interrupt in the callback of a weakref
@pytest.mark.parametrize("name", ["state engine", "loop"])
def test_a_call_gives_the_lock_back_after_an_interrupt(name):
    """Wherever in a call a signal handler raises. The rows after it are those of the stream from its place on."""
    if name == "loop":
        sampler = magic.compile_loop(from_stim(LOOP), seed=3)

        def call():
            sampler._add_counts({"lines_shots": 1})
            sampler.counters()
    else:
        circuit = _open_layers(3, 3, 0.02)
        sampler = engine.StateSampler(circuit, seed=8)

        def call():
            sampler.sample(300, threads=1)
    call()
    calls = []

    def interrupt(*args):
        calls.append(None)
        raise KeyboardInterrupt

    def draw_until(count):
        while len(calls) < count:
            call()

    old = signal.signal(signal.SIGALRM, interrupt)
    try:
        for k in range(1000):
            try:
                signal.setitimer(signal.ITIMER_REAL, 2e-5 + k % 100 * 1e-6)
                draw_until(k + 1)
            except KeyboardInterrupt:
                pass
            assert not sampler._lock._is_owned(), k
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert len(calls) == 1000 and _free(sampler._lock)
    if name == "state engine":
        first = sampler._next
        assert first % 300 == 0
        want = engine.StateSampler(circuit, seed=8).sample(first + 300)
        assert all(np.array_equal(a, b[first:]) for a, b in zip(sampler.sample(300), want, strict=True))
