"""Event row counts must use a complete mean table."""
import numpy as np
import pytest

from sdim import _backend, dem
from sdim import _poisson_build as build
from sdim import _poisson_plan as rules
from sdim._poisson_kernel import EventStream
from sdim._poisson_rows import _row_rules

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="native EventRows")


@pytest.mark.parametrize("q", [2, 4, 5, 257, 65537])
@pytest.mark.parametrize("empty", [False, True])
def test_validate_mean_before_counting_events_and_preserve_exact_valid_plan(q, empty):
    model = dem.DetectorErrorModel(q, 2, 1, [] if empty else [
        dem.ErrorMechanism(.125, [{0: 1, 2: 1}]),
        dem.ErrorMechanism(1.0, [{1: 1}]),
    ])
    stream = EventStream(model, 42)
    p = stream.plan
    _, _, stride, nprime = _row_rules(q, 3)

    def construct(mean):
        return native.EventRows(p.blocks, p.cells, p.counts, p.guide, p.entries, p.entry,
                                p.choice, p.choices, p.factors, mean, build._slow_counts,
                                p.shots, stride, *native.seed_stream_key(42),
                                rules.DEM_STREAM, q, nprime, rules.values_per_word(q))

    assert len(p.mean) == len(p.blocks)
    if not empty:
        assert len(p.mean)
        with pytest.raises(ValueError, match="shapes of a plan"):
            construct(p.mean[:-1].copy())
    with pytest.raises(ValueError, match="shapes of a plan"):
        construct(np.zeros((len(p.blocks) + 1, 3), dtype=np.uint64))
    rows = construct(p.mean.copy())
    expected = 0.0
    for _, middle, high in p.mean:
        expected += float(high) + 2.0 ** -64 * float(middle)
    assert rows.events == expected and rows.blocks == len(p.blocks)
    actual = rows.sample_new(0, 17, np.dtype(np.int64), 2, 1, False, _backend.native_isa())
    for a, b in zip(actual, stream.sample(17), strict=True):
        np.testing.assert_array_equal(a, b)
