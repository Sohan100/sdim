"""Packed xDEM collision redraws must leave NumPy's exact sample and stream."""
import numpy as np
import pytest

from sdim import _backend

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "xdem_redraw"), reason="needs native xDEM")


def _compare(shots, sizes, order, previous):
    ours, reference = (np.random.Generator(np.random.PCG64(67123)) for _ in range(2))
    if previous:
        for rng in (ours, reference):
            rng.integers(2**32, dtype=np.uint32)
    first = np.cumsum([0, *sizes], dtype=np.int64)
    bad = np.array(order, np.int64)
    first.flags.writeable = bad.flags.writeable = False
    # Surround even an empty view by sentinels and leave unlisted lines alone.
    storage = np.full(sum(sizes)+2, -7, np.int64)
    expected = storage.copy()
    NATIVE.xdem_redraw(ours.bit_generator.capsule, storage[1:-1], first, bad, shots)
    for i in order:
        if shots == 2**32-2:
            # One uniform draw, or none. Avoid depending on a reference
            # implementation's allocation policy at the integer limit.
            if sizes[i]:
                expected[1+first[i]] = reference.integers(shots, dtype=np.uint32)
        else:
            expected[1+first[i]:1+first[i+1]] = reference.choice(shots, size=sizes[i], replace=False)
    np.testing.assert_array_equal(storage, expected)
    assert ours.bit_generator.state == reference.bit_generator.state
    np.testing.assert_array_equal(ours.bit_generator.random_raw(8), reference.bit_generator.random_raw(8))


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("shots", [10000, 10001, 10049, 10050, 65536, 100000, 131072])
def test_dense_partial_shuffle_and_floyd_boundary(shots, previous):
    threshold = shots//50
    # Enter both dense and sparse paths, change counts, revisit a dense
    # line, leave a hole, and draw complete and almost-complete permutations.
    sizes = [0, 1, threshold-1, threshold, threshold+1, shots//20, 7, shots-1, shots]
    _compare(shots, sizes, [4, 8, 3, 1, 4, 0, 7, 2, 5], previous)


@pytest.mark.parametrize("shots,count", [(1, 0), (1, 1), (2, 1), (2, 2), (2**32-2, 0), (2**32-2, 1)])
def test_zero_one_and_largest_shot_count_use_no_large_table(shots, count):
    _compare(shots, [count], [0], True)


@pytest.mark.parametrize("shots", [-1, 0, 2**32-1, 2**32])
def test_invalid_shots_leave_generator_and_output_unaffected(shots):
    rng = np.random.default_rng(61)
    before = rng.bit_generator.state
    hits = np.full(1, -7, np.int64)
    with pytest.raises(ValueError, match="invalid generator or shots"):
        NATIVE.xdem_redraw(rng.bit_generator.capsule, hits, np.array([0, 1], np.int64),
                           np.zeros(1, np.int64), shots)
    assert rng.bit_generator.state == before and hits[0] == -7


def test_late_oversized_count_declines_before_earlier_dense_draw():
    shots = 10001
    first = np.array([0, 400, 400+shots+1], np.int64)
    rng = np.random.default_rng(71)
    before = rng.bit_generator.state
    hits = np.full(int(first[-1]), -1, np.int64)
    with pytest.raises(ValueError, match="invalid range"):
        NATIVE.xdem_redraw(rng.bit_generator.capsule, hits, first, np.array([0, 1], np.int64), shots)
    assert (hits == -1).all() and rng.bit_generator.state == before
