"""Buffer checks for the native xDEM redraw, including the generator position."""

import numpy as np
import pytest

from sdim import _backend

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="needs sdim._native")


def _reject(arrays, message):
    rng = np.random.Generator(np.random.PCG64(83))
    before = rng.bit_generator.state
    saved = [a.copy() for a in arrays]
    with pytest.raises(ValueError, match=message):
        native.xdem_redraw(rng.bit_generator.capsule, *arrays, 11)
    assert rng.bit_generator.state == before
    for a, b in zip(arrays, saved):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_redraw_rejects_unaligned_arrays(index):
    arrays = [np.full(3, -1, np.int64), np.array([0, 3], np.int64), np.zeros(1, np.int64)]
    source = arrays[index]
    arrays[index] = np.empty(source.nbytes + 1, np.uint8)[1:].view(np.int64)
    arrays[index][:] = source
    _reject(arrays, "unaligned arrays")


@pytest.mark.parametrize("index,delta", [(1, -1), (1, 0), (1, 2), (2, 0), (2, 2)])
def test_redraw_rejects_hits_overlapping_inputs(index, delta):
    storage = np.full(5, -1, np.int64)
    arrays = [storage[1:4], np.array([0, 3], np.int64), np.zeros(1, np.int64)]
    shared = storage[1 + delta:1 + delta + len(arrays[index])]
    shared[:] = arrays[index]
    arrays[index] = shared
    _reject(arrays, "hits overlap input arrays")


def test_redraw_accepts_adjacent_and_shared_read_only_inputs():
    a, b = (np.random.Generator(np.random.PCG64(83)) for _ in range(2))
    storage = np.array([0, 3, -1, -1, -1, 0], dtype=np.int64)
    first, hits, bad = storage[:2], storage[2:5], storage[5:]
    first.flags.writeable = bad.flags.writeable = False
    expected = hits.copy()
    for lines in (bad, first[:1]):
        native.xdem_redraw(a.bit_generator.capsule, hits, first, lines, 11)
        native.xdem_redraw(b.bit_generator.capsule, expected, first.copy(), lines.copy(), 11)
        np.testing.assert_array_equal(hits, expected)
        assert a.bit_generator.state == b.bit_generator.state


def test_redraw_empty_view_with_shared_storage_consumes_no_rng():
    rng = np.random.Generator(np.random.PCG64(83))
    before = rng.bit_generator.state
    first = np.zeros(2, np.int64)
    native.xdem_redraw(rng.bit_generator.capsule, first[:0], first, first[:1], 11)
    assert rng.bit_generator.state == before
