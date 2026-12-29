"""Exact single-line references for colliding and high-index xDEM shares."""
import numpy as np
import pytest

from sdim import _backend

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "XdemShots"), reason="needs native xDEM")


def _bucket(mask, words):
    # All axes used in this test lie in the first mask word. Force a
    # collision in the 64-slot primary table, including the first entry.
    limit = 2**64-1
    h = mask
    for _ in range(words):
        h = (h * 0x9e3779b97f4a7c15) & limit
        h ^= h >> 32
    return (((h * 0x94d049bb133111eb) & limit) >> 51) & 63


def _plan(width, masks, offset=0):
    groups = [[i for i in range(16) if (mask >> i) & 1] for mask in masks]
    n = len(groups)+offset
    zeros = np.zeros(n+1, np.int64)
    ptr = zeros.copy()
    ptr[offset+1:] = np.cumsum(list(map(len, groups)))
    axis = np.array([i for indices in groups for i in indices], np.int64)
    image = np.zeros((16, (width+63)//64), np.uint64)
    for i in range(16):
        bit = (width-1-13*i) % width
        image[i, bit//64] = 1 << (bit % 64)
    gauge = np.array([[1 << (63-i)] for i in range(16)], np.uint64)
    empty = np.empty(0, np.int64)
    return NATIVE.XdemShots(zeros, empty, ptr, axis, np.ones_like(axis), zeros, empty,
                             image, gauge, np.arange(16, dtype=np.int64) % 2, width)


def _forced(plan, width, lines, position):
    fs = np.arange(257, dtype=np.int64)
    first = np.zeros(lines+1, np.int64)
    first[position+1:] = len(fs)
    prefix = np.array([701, 23, 27, 0xffff], np.uint32)
    rows = np.full((len(fs), width), 0xa5, np.uint8)
    plan.draw(fs, first, 0, len(fs), prefix, width, rows, None, "scalar")
    return rows


@pytest.mark.parametrize("width,words", [(32, 1), (107, 2), (251, 4)])
def test_shares_compare_masks_on_collisions(width, words):
    picked = []
    for mask in range(1, 2**16):
        if _bucket(mask, words) == 0:
            picked.append(mask)
            if len(picked) == 16:
                break
    assert len(picked) == 16
    sequence = picked + picked[::-1] + picked
    combined = _plan(width, sequence)
    want = {mask: _forced(_plan(width, [mask]), width, 1, 0) for mask in picked}
    for index, mask in enumerate(sequence):
        np.testing.assert_array_equal(_forced(combined, width, len(sequence), index), want[mask])


@pytest.mark.parametrize("lines", [4096, 4097, 65536])
def test_last_line_is_a_new_share(lines):
    width = 107
    mask = 0xc901
    last = _plan(width, [mask], offset=lines-1)
    one = _plan(width, [mask])
    np.testing.assert_array_equal(_forced(last, width, lines, lines-1), _forced(one, width, 1, 0))
