"""
The frame setup reads the pauli_probs tables of a circuit held as a store natively, through
sdim.program._TableRows (see _store_build_ir): the noise model is the one the Python build makes,
and a table that pauli_table_sampler refuses is refused, even after a table of equal keys by ==
was read in an earlier build.

For qubit frames the table of places reached by a Pauli must also give the rows of the run
through the gates, including when several calls first look up whole Paulis together.
"""

import random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import program as P
from sdim._backend import native_available
from sdim._frame_forward import ForwardShots, plan_of
from tests._jit_mode import JIT

pytestmark = pytest.mark.skipif(not native_available(), reason="the native store build needs sdim._native")

_FIELDS = ("kind", "mode", "log_q", "cdf_offset", "cdf_data", "table_offset", "table_size", "table_cdf",
           "table_exponents")


def _circuit(q, tables, n2):
    c = Circuit(2, q)
    for r in range(3):
        for table in tables:
            c.add_gates("N1", [0, 1], prob=0.01)
            c.add_gates("N1", [0, 1], pauli_probs=dict(table))
        c.add_gates("N2", [0], [1], pauli_probs={"X,X": 0.01, "Z,I": 0.02} if r and n2 else {})
        c.add_gates("M", [0, 1])
    return c


def _models(make):
    native = P._store_build_ir(make(), 2, make().dimension, True, 1)
    assert native is not None
    listed = make()
    listed.operations           # its instructions made: the Python build reads them
    python = P._program_ir._build_ir([listed], 1, sample_noise=False)
    return native[3], python[3]


@pytest.mark.parametrize("n2", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("tables", [
    [{}],
    [{"X": 0.0}],
    [{}, {"Z": 0.0, "X": 0.0}],
    [{"X*": 0.01, "X*Z*": 0.001, "Z*": 0.1}],
    [{"X": 0.01, "Z": 0.02}, {}, {"X*": 0.03}],
])
def test_native_and_python_builds_make_the_same_noise_model(q, tables, n2):
    # Without n2 the tables of the first three cases are all empty: their gates still point at
    # table offset 0, as in the Python build.
    native, python = _models(lambda: _circuit(q, tables, n2))
    for name in _FIELDS:
        a, b = np.asarray(getattr(native, name)), np.asarray(getattr(python, name))
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), name


def test_a_table_changed_in_place_to_a_key_of_bools_is_refused_after_a_cached_build():
    c = Circuit(1, 2)
    table = {(1, 0): 0.1}
    for _ in range(70):         # enough gates for the fused native setup
        c.add_gate("N1", 0, pauli_probs=table)
    c.add_gate("M", 0)
    random.seed(1)
    np.random.seed(1)
    Program(c).sample_measurements(100)
    # (True, 0) == (1, 0), but pauli_table_sampler refuses a key that holds a bool.
    table.clear()
    table[(True, 0)] = 0.1
    with pytest.raises(ValueError, match="holds True"):
        Program(c).sample_measurements(100)


def test_equal_tables_do_not_elide_callback_results_or_errors():
    c = Circuit(2, 3)
    for i in range(3):
        c.add_gate("N1", i % 2, pauli_probs={(1, 0): 0.125})
        c.add_gate("H", i % 2)

    offsets = iter(range(3))

    def table_row(table, num_qudits):
        return P._NOISE_PAULI_TABLE, 2, -0.5, next(offsets), 1

    result = P._store_ir(c, 2, 3, table_row)
    assert result is not None
    np.testing.assert_array_equal(result[7], [0, 1, 2])
    offsets = iter([0])
    with pytest.raises(StopIteration):
        P._store_ir(c, 2, 3, table_row)


def test_fused_setup_propagates_a_replaced_table_callback_error(monkeypatch):
    c = Circuit(2, 3)
    for i in range(70):
        c.add_gate("N1", i % 2, pauli_probs={(1, 0): 0.125})
        c.add_gate("H", i % 2)
    c.add_gate("M", [0, 1])
    original = P._TableRows.__call__
    calls = 0

    def table_row(self, table, num_qudits):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second table")
        return original(self, table, num_qudits)

    monkeypatch.setattr(P._TableRows, "__call__", table_row)
    if not JIT:     # no fused reference shot, so no table is asked for here
        assert Program(c)._fused_reference(1) is None and calls == 0
        return
    with pytest.raises(RuntimeError, match="second table"):
        Program(c)._fused_reference(1)


def _pauli_plan(width, *, extra=False, runs=1):
    c = Circuit(3, 2)
    c.add_gate("H", 0)
    c.add_gate("N1", 0, noise_channel="p", prob=0.01)
    c.add_gate("N1", 1, noise_channel="f", prob=0.01)
    if runs == 1:
        c.add_gate("N2", 0, 1, prob=0.05)
    else:
        # Unequal rates in one group. Reverse the qudits in the second block so
        # that reusing the first block's Pauli responses changes the rows.
        for i in range(runs):
            a = i // 16 % 2
            c.add_gates("N2", [a] * 64, [1 - a] * 64, prob=(0.000068, 0.000082)[i % 2])
    c.add_gate("H", 0)
    c.add_gates("M", [0, 1, 2])
    # Z on 0 reaches five places including the observable. Together with X on 1
    # the last detector cancels and the pair reaches five places, or six with extra.
    for i in range(width):
        expr = "rec[-1]"       # the quiet qubit
        if i < 3:
            expr = "rec[-3]"
        elif i == width - 2 or (extra and i == width - 3):
            expr = "rec[-2]"
        elif i == width - 1:
            expr = "rec[-3] + rec[-2]"
        c.add_gate("DETECTOR", expr=expr)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3]")
    plan = plan_of([c], c.num_qudits, c.dimension)
    assert plan.native is not None and plan.make_table()
    return plan


def _pauli_rows(plan, seed, first, count, packed, *, table, ready=None):
    stream = ForwardShots(plan, seed, first + count, from_table=table)
    stream.next(first)
    out = tuple(np.full((count, (w + 7) // 8 if packed else w), 255, np.uint8) for w in plan.widths)
    if ready is not None:
        ready.wait(timeout=30)
    stream.fill(stream.next(count), out, packed, threads=1)
    return out


@pytest.mark.parametrize("width,first,count,packed,extra", [
    (511, 7, 8193, True, False),
    (512, 0, 8191, False, False),
    (512, 0, 8192, True, False),
    (513, 63, 8193, False, True),
    # The last detector fits in 12 bits at 4096, but the padded observable does not.
    (4096, 1, 8257, True, False),
    (4097, 65, 8193, True, False),
])
def test_qubit_pauli_rows_match_gates(width, first, count, packed, extra):
    plan = _pauli_plan(width, extra=extra)
    args = plan, 47, first, count, packed
    expected = _pauli_rows(*args, table=False)
    for a, b in zip(expected, _pauli_rows(*args, table=True), strict=True):
        np.testing.assert_array_equal(a, b)


def test_threads_share_the_first_qubit_pauli_lookup():
    plan = _pauli_plan(513, runs=40)
    blocks, _ = plan.native.parts()
    assert any(b[3] and not b[6] for b in blocks)    # nonzero offset and unequal rates
    calls = [(19, 0, 8192, True), (37, 63, 8193, False), (87, 7, 8257, True)]
    expected = [_pauli_rows(plan, *args, table=False) for args in calls]
    before = plan.native.bytes()
    ready = Barrier(len(calls))
    with ThreadPoolExecutor(len(calls)) as pool:
        jobs = [pool.submit(_pauli_rows, plan, *args, table=True, ready=ready) for args in calls]
        for rows, job in zip(expected, jobs, strict=True):
            for a, b in zip(rows, job.result(), strict=True):
                np.testing.assert_array_equal(a, b)
    held = plan.native.bytes()
    assert 40 * 64 * 16 * 8 <= held - before <= 2 << 20
    for a, b in zip(expected[0], _pauli_rows(plan, *calls[0], table=True), strict=True):
        np.testing.assert_array_equal(a, b)
    assert plan.native.bytes() == held


def test_short_calls_share_a_qubit_pauli_lookup_only_after_enough_whole_tiles():
    plan = _pauli_plan(513, runs=40)
    tile = plan.shots
    assert 1 < tile <= 2048 and 2048 % tile == 0
    before = plan.native.bytes()
    # Every tile-length call at offset one contains two partial tiles.
    calls = [(1, tile)] * (6144 // tile) + [(0, 2048)] * 3
    for j, (first, count) in enumerate(calls):
        args = plan, 71 + j, first, count, True
        for a, b in zip(_pauli_rows(*args, table=False), _pauli_rows(*args, table=True), strict=True):
            np.testing.assert_array_equal(a, b)
        if j + 1 < len(calls):
            assert plan.native.bytes() == before
    assert 40 * 64 * 16 * 8 <= plan.native.bytes() - before <= 2 << 20


def test_large_pauli_group_stays_within_the_lookup_budget():
    # The two-qubit group alone would need more than 2 MiB for all its Paulis.
    plan = _pauli_plan(513, runs=257)
    before = plan.native.bytes()
    args = plan, 71, 3, 8193, True
    for a, b in zip(_pauli_rows(*args, table=False), _pauli_rows(*args, table=True), strict=True):
        np.testing.assert_array_equal(a, b)
    assert plan.native.bytes() - before <= 2 << 20
