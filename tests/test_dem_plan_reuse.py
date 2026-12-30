"""A repeated event plan shares no stream state and matches the ordinary list builder."""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import _backend, _poisson_build as build
from sdim._model_store import ModelStore
from sdim._poisson_plan import DEM_STREAM
from sdim._poisson_rows import _row_rules
from sdim.dem import DetectorErrorModel, ErrorMechanism


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(NATIVE is None, reason="native plans of stored models")


def _columns(n=24):
    return (np.resize(np.array([0.125, 0.01, 0.001, 0.25]), n),
            np.arange(n + 1, dtype=np.int64) * 2, np.arange(2 * n + 1, dtype=np.int64) * 2,
            np.arange(4 * n, dtype=np.int64) % 19, np.ones(4 * n, dtype=np.int64))


def _model(columns, width, stored):
    p, f, o, t, v = columns
    dem = DetectorErrorModel(2, width - 1, 1, [])
    if stored:
        dem.mechanisms = ModelStore.copied(tuple(c.copy() for c in columns))
    else:
        for i, probability in enumerate(p):
            rows = [{int(t[k]): int(v[k]) for k in range(o[r], o[r + 1])} for r in range(f[i], f[i + 1])]
            dem.mechanisms.append(ErrorMechanism(float(probability), rows))
    return dem


def _raw(c, width=19, seed=42, rates=None, block=None, counts=None):
    shots, limits, stride, nprime = _row_rules(2, width)
    if block is not None:
        limits = (block, *limits[1:])
    return NATIVE.event_rows_of_model(c, 2, width, shots, *limits, rates or build._rate_words, counts or build._slow_counts,
                                      stride, *NATIVE.seed_stream_key(seed), DEM_STREAM, nprime)


def _same(left, right):
    for x, y in zip(left, right, strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("n", [1, 4, 64, 255, 512, 513])
@pytest.mark.parametrize("width", [19, 64, 195])
def test_repeated_columns_own_their_stream_after_eviction(n, width):
    columns = _columns(n)
    pending = [(_model(columns, width, True).compile_sampler(seed, dtype="auto"), seed)
               for seed in (42, 11, 105, 3, 42)]
    # Replace the most recent plan, and release all inputs before sampling.
    for _ in range(4):
        assert _raw(_columns(31), 39) is not None

    def check(pair):
        sampler, seed = pair
        reference = _model(columns, width, False).compile_sampler(seed, dtype="auto")
        for shots, packed in ((0, False), (11, True), (1, False), (1025, False), (64, True)):
            _same(sampler.sample(shots, bit_packed=packed), reference.sample(shots, bit_packed=packed))

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(check, pending))


@pytest.mark.parametrize("column,at,x", [(0, 9, 0.901), (1, 2, 5), (2, 9, 17), (3, 3, 15), (4, 4, 0)])
def test_each_content_change_invalidates_the_small_plan(column, at, x):
    c = _columns()
    for _ in range(4):
        assert _raw(c) is not None
    n = 8192
    old = _model(c, 19, False).compile_sampler(42, dtype="auto").sample(n)
    c[column][at] = x
    rows = _raw(c)
    assert rows is not None
    expected = _model(c, 19, False).compile_sampler(42, dtype="auto").sample(n)
    # A stale plan must be distinguishable for this particular seed and change.
    assert any(np.any(x != y) for x, y in zip(old, expected, strict=True))
    actual = np.empty((n, 18), dtype=np.uint8), np.empty((n, 1), dtype=np.uint8)
    rows.sample(0, 0, n, *actual, 18, 1, False, 0, _backend.native_isa())
    _same(actual, expected)


def test_repeated_models_check_width_rules_and_invalid_columns():
    c = _columns()
    fresh = _raw(c)
    for _ in range(3):
        assert _raw(c).blocks == fresh.blocks
    assert _raw(c, width=18) is None
    assert _raw(c, block=1).blocks > fresh.blocks
    assert _raw(c).blocks == fresh.blocks
    c[3][-1] = 19
    assert _raw(c) is None
    c[3][-1] = 0
    assert _raw(c) is not None
    c[2][-1] += 1
    assert _raw(c) is None


def test_a_rate_callback_stays_live_even_if_it_builds_another_plan():
    c = _columns()
    c[0][0] = 1.0
    nested = _columns(29)
    calls = []

    def rates(p, q):
        calls.append((p, q))
        assert _raw(nested) is not None
        return build._rate_words(p, q)

    for _ in range(4):
        calls.clear()
        assert _raw(c, rates=rates) is not None
        assert (1.0, 2) in calls

    def stop(*args):
        raise RuntimeError("interrupted rate")

    with pytest.raises(RuntimeError, match="interrupted rate"):
        _raw(c, rates=stop)
    assert _raw(nested) is not None


def test_masks_keep_the_first_independent_rows_in_source_order():
    # Each four-row mechanism reduces to two short rows, so the reference
    # uses the separate one- or two-generator path with no mask workspace.
    lo, hi = -(1 << 63), (1 << 63) - 1
    rows = [{18: -1, 1: hi, 0: lo}, {18: 1, 1: 1}, {18: 3, 3: -7}, {1: 1, 3: 1},
            {}, {4: 0, 18: lo}, {},
            {}, {3: hi, 1: -1}, {1: 2, 18: 1}, {18: 1, 1: 3, 3: -3}]
    c = (np.array([0.125, 0.25, 0.01, 0.5]),
         np.array([0, 4, 4, 7, 11], dtype=np.int64),
         np.cumsum([0, *map(len, rows)], dtype=np.int64),
         np.array([t for row in rows for t in row], dtype=np.int64),
         np.array([v for row in rows for v in row.values()], dtype=np.int64))
    reference = DetectorErrorModel(2, 18, 1, [
        ErrorMechanism(0.125, [{18: 1, 1: 1}, {18: 1, 3: 1}]),
        ErrorMechanism(0.5, [{3: 1, 1: 1}, {18: 1}]),
    ])
    n = 2048
    expected = reference.compile_sampler(42, dtype="auto").sample(n)
    for _ in range(4):
        row = _raw(c)
        assert row is not None
        actual = np.empty((n, 18), dtype=np.uint8), np.empty((n, 1), dtype=np.uint8)
        row.sample(0, 0, n, *actual, 18, 1, False, 0, _backend.native_isa())
        _same(actual, expected)
    # A zero residue does not exempt a target from validation.
    c[3][2] = 19
    assert _raw(c) is None


def test_count_callback_belongs_to_sampler_after_reuse():
    c = _columns(1)
    # Rank two gives two units of 2**-128 per shot. Its tiny mean
    # forces the native count table to ask Python for exact thresholds.
    c[0][0] = 2.0 ** -127
    calls = []

    def make(tag):
        def interrupted(*limbs):
            calls.append((tag, limbs))
            raise RuntimeError("count callback")
        return _raw(c, counts=interrupted)

    rows = [make(tag) for tag in range(4)]
    assert not calls
    for tag in (3, 1, 2, 0, 3):
        with pytest.raises(RuntimeError, match="count callback"):
            rows[tag].draw(0, 0, np.empty(0, dtype=np.uint8), _backend.native_isa())
        assert calls.pop() == (tag, (2 * _row_rules(2, 19)[0], 0, 0))
        assert not calls


def test_mixed_masks_and_listed_rows_survive_builder_thread_exit():
    # Two rank-five sources use lists, interleaved with rank-one and
    # rank-two masks. The last mechanism is inert.
    c = (np.array([0.125, 0.02, 0.25, 0.05, 0.0]),
         np.array([0, 1, 6, 8, 13, 13], dtype=np.int64), np.arange(14, dtype=np.int64),
         np.arange(13, dtype=np.int64), np.ones(13, dtype=np.int64))
    seeds = (3, 7, 13, 23)
    with ThreadPoolExecutor(1) as pool:
        rows = list(pool.map(lambda seed: _raw(tuple(a.copy() for a in c), seed=seed), seeds))
    n = 5 * _row_rules(2, 19)[0] + 7
    for seed, row in zip(seeds, rows, strict=True):
        expected = _model(c, 19, False).compile_sampler(seed, dtype="auto").sample(n)
        got = np.empty((n, 18), dtype=np.uint8), np.empty((n, 1), dtype=np.uint8)
        row.sample(0, 0, n, *got, 18, 1, False, 0, _backend.native_isa())
        _same(got, expected)
        offsets, columns, values, obs = row.sparse(0, n, np.dtype(np.uint8), 18, 1, 1, _backend.native_isa())
        det = np.zeros_like(got[0])
        det[np.repeat(np.arange(n), np.diff(offsets)), columns] = values
        _same((det, obs), expected)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Python buffer hooks require Python 3.12")
def test_buffer_failure_releases_earlier_views_and_preserves_interrupts():
    c = _columns()
    released = []

    class Stop(BaseException):
        pass

    class Target:
        def __buffer__(self, flags):
            return memoryview(c[3])

        def __release_buffer__(self, view):
            released.append(_raw(_columns(3)) is not None)

    class Fail:
        def __init__(self, error):
            self.error = error

        def __buffer__(self, flags):
            raise self.error

    assert _raw((*c[:3], Target(), Fail(BufferError()))) is None
    assert released == [True]
    with pytest.raises(Stop, match="interrupted export"):
        _raw((*c[:3], Target(), Fail(Stop("interrupted export"))))
    assert released == [True, True]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Python buffer hooks require Python 3.12")
def test_the_plan_holds_each_export_through_its_last_read():
    c = _columns()
    target = np.empty_like(c[3])
    calls = []

    class Export:
        def __buffer__(self, flags):
            calls.append("open")
            target[:] = c[3]
            return memoryview(target)

        def __release_buffer__(self, view):
            calls.append("close")
            target.fill(-1)

    exported = (*c[:3], Export(), c[4])
    assert _raw((*exported[:4], c[4].astype(np.int32))) is None
    assert calls == ["open", "close"]
    n = 1024
    expected = _model(c, 19, False).compile_sampler(42, dtype="auto").sample(n)
    for _ in range(4):
        calls.clear()
        row = _raw(exported)
        assert calls == ["open", "close"]
        assert np.all(target == -1)
        assert row is not None
        actual = np.empty((n, 18), dtype=np.uint8), np.empty((n, 1), dtype=np.uint8)
        row.sample(0, 0, n, *actual, 18, 1, False, 0, _backend.native_isa())
        _same(actual, expected)

@pytest.mark.skipif(sys.version_info < (3, 12), reason="Python buffer hooks require Python 3.12")
def test_validation_finishes_before_reuse_and_release_can_evict():
    c = _columns()
    nested = _columns(29)
    released = []

    class Export:
        def __buffer__(self, flags):
            # Mutate an earlier column, then re-enter the builder.
            c[0][0] = 0.5
            assert _raw(nested) is not None
            return memoryview(c[4])

        def __release_buffer__(self, view):
            c[0][0] = 0.125
            released.append(_raw(nested))

    for _ in range(3):
        assert _raw(c) is not None
    n = 1024
    before = _model(c, 19, False).compile_sampler(42, dtype="auto").sample(n)
    row = _raw((*c[:4], Export()))
    assert len(released) == 1 and released[0] is not None
    assert c[0][0] == 0.125
    c[0][0] = 0.5
    expected = _model(c, 19, False).compile_sampler(42, dtype="auto").sample(n)
    assert any(np.any(x != y) for x, y in zip(before, expected, strict=True))
    actual = np.empty((n, 18), dtype=np.uint8), np.empty((n, 1), dtype=np.uint8)
    row.sample(0, 0, n, *actual, 18, 1, False, 0, _backend.native_isa())
    _same(actual, expected)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Python buffer hooks require Python 3.12")
@pytest.mark.parametrize("name,tail", [("matching_edges", (0, 1e-300)),
                                      ("matching_graph", (0, 1e-300, float(1 << 24))),
                                      ("union_find_edges", (False,))])
def test_edge_builders_release_after_their_last_read_and_on_error(name, tail):
    calls = []
    targets = np.arange(2, dtype=np.int64)

    class Stop(BaseException):
        pass

    class Export:
        def __buffer__(self, flags):
            calls.append("open")
            targets[:] = [0, 1]
            return memoryview(targets)

        def __release_buffer__(self, view):
            targets.fill(-1)
            calls.append(("close", _raw(_columns(3)) is not None))

    columns = (np.array([0.125]), np.array([0, 2], dtype=np.int64), np.arange(3, dtype=np.int64),
               Export(), np.ones(2, dtype=np.int64))

    def lines(p, q, rank):
        calls.append("lines")
        return 0.1

    def cancel(p, q, rank):
        calls.append("interrupt")
        raise Stop("interrupted line")

    make = getattr(NATIVE, name)
    assert make(columns, 2, 2, 0, 8, lines, *tail) is not None
    assert calls == ["open", "lines", ("close", True)]
    calls.clear()
    with pytest.raises(Stop, match="interrupted line"):
        make(columns, 2, 2, 0, 8, cancel, *tail)
    assert calls == ["open", "interrupt", ("close", True)]
