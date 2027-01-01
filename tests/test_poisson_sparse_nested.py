"""A nested sparse draw keeps its own output while a count table is built."""
import numpy as np
import pytest

from sdim import _backend, _poisson_build as build
from sdim._poisson_plan import DEM_STREAM
from sdim._poisson_rows import _row_rules
from sdim.dem import DetectorErrorModel, ErrorMechanism


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(NATIVE is None, reason="requires native event rows")


def test_nested_sparse_draw_in_count_callback():
    shots, limits, stride, nprime = _row_rules(2, 2)

    def rows(p, counts=build._slow_counts):
        columns = (np.array([p]), np.array([0, 2], dtype=np.int64), np.arange(3, dtype=np.int64),
                   np.arange(2, dtype=np.int64), np.ones(2, dtype=np.int64))
        return NATIVE.event_rows_of_model(columns, 2, 2, shots, *limits, build._rate_words, counts,
                                          stride, *NATIVE.seed_stream_key(42), DEM_STREAM, nprime)

    def draw(row, n):
        return row.sparse(0, n, np.dtype(np.uint8), 2, 0, 2, _backend.native_isa())

    inner = rows(0.5)
    called = []

    def nested(*limbs):
        called.append(limbs)
        assert draw(inner, 64)[1].size > 0
        return build._slow_counts(*limbs)

    # The rate is too small for the fast count table. More than four tiles
    # request the count table immediately, before the first row is written.
    p = 2.0 ** -127
    expected = draw(rows(p), 5 * shots)
    actual = draw(rows(p, nested), 5 * shots)
    assert called
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("q", (2, 3))
def test_sample_sparse_in_a_count_callback(q, monkeypatch):
    # Shots of one rate need a count table that the native code leaves to Python.
    def model(low):
        return DetectorErrorModel(q, 3, 0, [ErrorMechanism(p, [{d: 1}]) for d, p in enumerate((0.25, low, 0.125))])

    def draw(sampler, n):
        found, observables, *_ = sampler.sample_sparse(n)
        return [np.array(a) for a in (*found, observables) if isinstance(a, np.ndarray)]

    n = 5 * 1024
    expected = draw(model(2.0 ** -127).compile_sampler(5), n)
    wanted_inside = draw(model(0.125).compile_sampler(9), 64)
    inner = model(0.125).compile_sampler(9)
    slow, inside = build._slow_counts, []

    def nested(*limbs):
        if not inside:
            inside.append(None)
            inside[0] = draw(inner, 64)
        return slow(*limbs)

    monkeypatch.setattr(build, "_slow_counts", nested)
    actual = draw(model(2.0 ** -127).compile_sampler(5), n)
    assert inside and expected[0][-1] > 0
    for got, want in ((actual, expected), (inside[0], wanted_inside)):
        assert len(got) == len(want)
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a, b)
