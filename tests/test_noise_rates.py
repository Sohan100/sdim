"""The rates and counts of uniform noise in C++ are those of sdim._frame_forward."""
import math
import random

import numpy as np
import pytest

from sdim import _backend, _frame_forward as frame

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")
DIMENSIONS = 2, 3, 4, 5, 6, 7, 9, 13, 131, 257, 65537, 16777213, 2147483629, 2147483647


def probabilities(rng, q):
    """Numbers of every size, and those whose share of a group is next to 1 or lies in the middle of two doubles."""
    yield from (0.0, -0.0, -1.0, 1.0, 2.0, math.inf, -math.inf, math.nan, 5e-324, 2.0 ** -1022, 2.0 ** -200, 2.0 ** -199, 2.0 ** -129)
    for rank in 1, 2, 4:
        edge = 1 - 1 / q ** rank
        for p in edge, 2.0 ** -128 * edge:
            yield from (p, math.nextafter(p, 0), math.nextafter(p, 1))
    for _ in range(150):
        yield rng.random()
        yield rng.random() * 10.0 ** -rng.randrange(45)
        yield rng.randrange(1, 1 << rng.randrange(1, 54)) * 2.0 ** -rng.randrange(1, 140)
        yield round(rng.random(), 3)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_rates(q):
    rate, rng, kinds = _backend._native().uniform_rate, random.Random(q), set()
    for p in probabilities(rng, q):
        for channel in "fpd2":
            want = frame._plain_rate(channel, p, q)
            assert rate(channel, p, q) == want, (channel, p)
            kinds.add(type(want))
    assert kinds == {tuple, bool, type(None)}


def test_what_python_decides():
    rate = _backend._native().uniform_rate
    assert rate("x", 0.1, 3) == rate("", 0.1, 3) == rate("f", 0.1, 1) == rate("f", 0.1, 1 << 31) == "ask"


def test_counts():
    count, rng = _backend._native().exact_poisson_count, random.Random(1)
    for k in range(60):
        mean = rng.randrange(1, 1 << rng.randrange(100, 142))
        limbs = [mean >> shift & (1 << 64) - 1 for shift in (0, 64, 128)]
        table = frame._counts(mean)
        edges = [int(t) + d for t in rng.sample(table.thresholds.tolist(), min(4, len(table.thresholds))) for d in (-1, 0, 1)]
        for word in (0, (1 << 64) - 1, rng.getrandbits(64), *edges):
            if 0 <= word < 1 << 64:
                assert count(*limbs, word) == frame._slow_count(*limbs, word), (mean, word)
    assert count(0, 0, 0, 5) is None and count(0, 0, 1 << 17, 5) is None


def test_a_word_that_quick_counts_leave_open(monkeypatch):
    """A word next to a threshold gets its count without Python."""
    native = _backend._native()
    mean = 5 << 128
    words = frame._counts(mean).thresholds
    assert native.kept_count(5.0, int(words[4])) == -1
    monkeypatch.setattr(frame, "_counts", None)
    assert native.exact_poisson_count(0, 0, 5, int(words[4])) >= 0
    assert words.dtype == np.uint64
