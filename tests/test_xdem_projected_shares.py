"""Projected share storage against independent padding, rejection and exact rows."""
from concurrent.futures import ThreadPoolExecutor
import random

import numpy as np
import pytest

from sdim import _backend

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "XdemShots"), reason="needs native xDEM")


def _image(basis, label):
    image = 0
    while label:
        image ^= basis[(label & -label).bit_length()-1]
        label &= label-1
    return image


def _flatten(groups):
    return (np.cumsum([0, *map(len, groups)], dtype=np.int64),
            np.array([x for group in groups for x in group], np.int64))


def _columns(width, kind="full", count=167, padding=None):
    rng = random.Random(708)
    # Equal gauge labels on axes 0 and 1 give a nonzero half weight
    # even though their combined Gram column vanishes.
    basis = [1 | (1 << (width-1)), *[1 << j for j in range(1, 16)]]
    labels = [1, 1, *[1 << i for i in range(1, 16)]]
    labels.extend(rng.randrange(1, 65536) for _ in range(127-len(labels)))
    if kind == "dependent":
        labels = [(x & 0x7fff) ^ ((x & 1) << 15) or 2 for x in labels]
    elif kind in ("silent16", "silent63"):
        # The referenced high label has a zero image even with low
        # coordinates present. No odd bit can survive the exponent fold.
        top = int(kind[6:])
        basis.extend([0] * (top+1-len(basis)))
        basis[top] = basis[0] ^ basis[1]
        labels[3] = (1 << top) | 3
    elif kind in ("bit16", "bit63"):
        top = int(kind[3:])
        basis.extend([0] * (top+1-len(basis)))
        basis[top] = (1 << 2) | (1 << (width-2))
        labels[3] = 1 << top
    images = [_image(basis, g) for g in labels]
    # No fired line mentions the extra axes. These defeat the low
    # gauge guard, the projection certificate or the two-word size.
    if padding == "high":
        labels.append(1 << 16)
        images.append(1 << 3)
    elif padding == "reject":
        labels.append(0)
        images.append(1)
    elif padding == "wide":
        labels.extend([0, 0])
        images.extend([0, 0])
    words = (width+63)//64
    image = np.array([[(v >> (64*i)) & (2**64-1) for i in range(words)] for v in images], dtype=np.uint64)
    gauges = np.asarray(labels, np.uint64).reshape(-1, 1)
    signs = np.asarray([0, 0] + [i & 1 for i in range(len(labels)-2)], np.int64)
    turns, rotations, targets = [], [], []
    for i in range(count):
        if i < 127:
            group = [i]
        else:
            group = sorted(rng.sample(range(127), 1+i%11)) if i%8 else []
        rotations.append(group)
        turns.append([] if i < 3 else [(i+3) % 127, (i+7) % 127])
        targets.append([] if i < 3 else [(i*17) % width])
    start, axis = _flatten(rotations)
    values = np.full(len(axis), 3, np.int64)
    values[3::5] = 1
    return (*_flatten(targets), start, axis, values, *_flatten(turns), image, gauges, signs, width)


def _events(n, count):
    rng = random.Random(222)
    groups = [[] for _ in range(count)]
    for s in range(n):
        if s == 0 or s == 256:
            hits = [0, 1]
        elif s == 1:
            hits = [3, 16]
        elif s == 2:
            hits = [0, 0, 1, 1]
        elif s == 4 and n > 1024:
            hits = list(range(18))
        else:
            hits = rng.sample(range(count), 1 + rng.randrange(4))
        for i in hits:
            groups[i].append(s)
    offsets, rows = _flatten(groups)
    return rows, offsets


def _draw(plan, n, count, nd, no, packed, isa, lo=0):
    ids, first = _events(n, count)
    prefix = np.array([777, 0xffffffff, 17, 13], np.uint32)
    det = np.full((n, (nd+7)//8 if packed else nd+no), 0xa5, np.uint8)
    obs = np.full((n, (no+7)//8), 0xa5, np.uint8) if packed else None
    plan.draw(ids, first, lo, n, prefix, nd, det, obs, isa)
    if lo:
        assert (det[:lo] == 0xa5).all() and (obs is None or (obs[:lo] == 0xa5).all())
    return (det[lo:], obs[lo:]) if packed else det[lo:]


@pytest.mark.parametrize("kind,count,nd,no", [
    ("full", 63, 64, 1), ("full", 64, 64, 1), ("full", 65, 64, 1),
    ("full", 167, 107, 1), ("full", 167, 119, 9), ("full", 167, 65, 0),
    ("dependent", 167, 97, 7), ("bit16", 167, 107, 1), ("bit63", 167, 107, 1),
    ("silent16", 167, 107, 1), ("silent63", 167, 107, 1),
])
def test_combined_mask_and_fallbacks(kind, count, nd, no):
    width = nd+no
    columns = _columns(width, kind, count)
    tested = NATIVE.XdemShots(*columns)
    # A plan owns every input needed after construction.
    for a in columns[:-1]:
        a.fill(0)
    wide = NATIVE.XdemShots(*_columns(width, kind, count, "wide"))
    rejected = NATIVE.XdemShots(*_columns(width, kind, count, "reject"))
    plans = [tested, rejected]
    if kind in ("full", "dependent"):
        plans.append(NATIVE.XdemShots(*_columns(width, kind, count, "high")))
    for n, lo in ((257, 0), (513, 256), (1025, 0)):
        expected = _draw(wide, n, count, nd, no, False, "scalar", lo)
        packed = [np.packbits(part, axis=1, bitorder="little") for part in (expected[:, :nd], expected[:, nd:])]
        for plan in plans:
            for isa in sorted({"scalar", _backend.native_isa()}):
                got = _draw(plan, n, count, nd, no, True, isa, lo)
                for field, reference in zip(got, packed, strict=True):
                    np.testing.assert_array_equal(field, reference)
        np.testing.assert_array_equal(_draw(tested, n, count, nd, no, False, "scalar", lo), expected)


def test_zero_gram_nonzero_half_weight_and_reuse():
    # 127 axes force two words despite a small readout. The packed
    # short draw may not classify this file as a plain XOR-only file.
    n = 257
    plan = NATIVE.XdemShots(*_columns(17))
    wide = NATIVE.XdemShots(*_columns(17, padding="wide"))
    p = np.zeros(167, np.float64)
    p[:2] = 1.

    def draw(obj, seed):
        det = np.full((n, 2), 0xa5, np.uint8)
        obs = np.full((n, 1), 0xa5, np.uint8)
        assert obj._draw_packed(seed, p, 16, det, obs, "scalar")
        return np.column_stack((det, obs))

    forced = draw(plan, 92)
    np.testing.assert_array_equal(forced, np.tile(np.array([1, 0, 1], np.uint8), (n, 1)))
    p[:] = .015
    seeds = [18, 723, 536, 37]
    want = [draw(wide, seed) for seed in seeds]
    with ThreadPoolExecutor(4) as pool:
        actual = list(pool.map(lambda seed: draw(plan, seed), seeds))
    for got, expected in zip(actual, want, strict=True):
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("field,message", [(3, "invalid index"), (7, "invalid image"), (2, "invalid range")])
def test_rejected_before_projection(field, message):
    columns = _columns(107)
    columns[field].flat[-1] = 1 << 61
    with pytest.raises(ValueError, match=message):
        NATIVE.XdemShots(*columns)
