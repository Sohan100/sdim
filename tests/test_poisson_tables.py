"""
The integer tables of the event sampler (sdim/_poisson_tables.py): every probability against exact
arithmetic, and the bytes of the tables, which have to be the same on every platform.
"""

import hashlib
import itertools
import random
from fractions import Fraction

import mpmath
import numpy as np
import pytest

from sdim import _poisson_rates as rates
from sdim import _poisson_tables as tables

WORD = 1 << 64
ONE = 1 << rates.RATE_BITS
BOUND = Fraction(1, 1 << 60)

MEANS = [1, ONE >> 100, ONE >> 64, ONE >> 40, ONE // 1000, ONE // 3, ONE - 1, ONE, ONE + 1, 5 * ONE // 2,
         1024 * rates.subgroup_rate(1.0 - 2.0 ** -53), 9 * ONE, 44 * ONE, 45 * ONE, 100 * ONE + 12345, 1000 * ONE // 7, 4096 * ONE + 1]


def _exact_floors(mean, counts):
    """floor(2**64 P(N <= n)) for n in counts, from the exponential function at 120 digits."""
    with mpmath.workdps(120):
        m = mpmath.ldexp(mpmath.mpf(mean), -rates.RATE_BITS)
        term, total, out = mpmath.exp(-m), mpmath.mpf(0), []
        for n in range(max(counts) + 1):
            total += term
            out.append(total)
            term = term * m / (n + 1)
        return [int(mpmath.floor(out[n] * WORD)) for n in counts], out


@pytest.mark.parametrize("mean", MEANS)
def test_count_thresholds_are_exact_floors(mean):
    table = tables.count_table(mean)
    values = [int(v) for v in table.thresholds]
    counts = range(table.first, table.first + len(values))
    floors, exact = _exact_floors(mean, range(counts.stop))
    assert values == floors[table.first:]
    assert all(v == 0 for v in floors[:table.first])
    assert values[-1] == WORD - 1 and (len(values) == 1 or values[-2] < WORD - 1)
    # The probability of every count, those outside the table included.
    edges = [0] * table.first + values + [WORD]
    previous = mpmath.mpf(0)
    with mpmath.workdps(120):
        for n in range(len(edges)):
            drawn = Fraction(edges[n] - (edges[n - 1] if n else 0), WORD)
            true = (exact[n] if n < len(exact) else mpmath.mpf(1)) - previous
            previous += true
            assert abs(mpmath.mpf(drawn.numerator) / drawn.denominator - true) < mpmath.ldexp(1, -60)


def test_a_mean_of_zero_gives_no_events():
    table = tables.count_table(0)
    assert table.first == 0 and table.thresholds.tolist() == [WORD - 1]


def test_an_undecided_floor_gets_more_digits(monkeypatch):
    """Too few digits must be noticed, and more digits must give the same table."""
    asked = []
    real = tables._count_table
    monkeypatch.setattr(tables, "_count_table", lambda mean, bits: asked.append(bits) or real(mean, bits))
    for mean in MEANS:
        assert real(mean, 64) is None or mean < ONE >> 32
        expected = tables.count_table(mean)
        finer = real(mean, 512)
        assert finer.first == expected.first and np.array_equal(finer.thresholds, expected.thresholds)
    assert set(asked) <= {128, 256}


def test_means_out_of_range():
    for mean in (-1, (tables.MAX_MEAN << rates.RATE_BITS) + 1):
        with pytest.raises(ValueError):
            tables.count_table(mean)


def _probabilities(table, k):
    """The exact number of words out of 2**64 that pick each choice."""
    room = 1 << 64 - table.bits
    out = [0] * max(k, 1 << table.bits)
    for cell, (t, a) in enumerate(zip(table.threshold.tolist(), table.alias.tolist())):
        out[cell] += t
        out[a] += room - t
    return out


def _weight_lists():
    rng = random.Random(5)
    yield [1]
    yield [7, 0]
    yield [0, 0, 3]
    yield [1, 1]
    yield [1, 1, 1]
    yield [1, 1 << 200]
    yield [1 << 200] + [1] * 99
    yield [1] * 1024
    yield [1] * 1025
    for k in (2, 3, 7, 64, 100, 1000, 5000):
        yield [rng.getrandbits(rng.choice([1, 20, 128, 140])) + 1 for _ in range(k)]


@pytest.mark.parametrize("weights", list(_weight_lists()), ids=lambda w: str(len(w)))
def test_choices_have_their_probability(weights):
    table = tables.choice_table(weights)
    drawn = _probabilities(table, len(weights))
    assert drawn[:len(weights)] == tables.choice_weights(weights)
    assert sum(drawn) == WORD and not any(drawn[len(weights):])
    total = sum(weights)
    for w, words in zip(weights, drawn):
        assert abs(words * total - (w << 64)) < total          # within 2**-64
        assert w > 0 or words == 0
    assert table.bits >= 1 and 1 << table.bits >= len(weights)
    assert table.bits == 1 or len(weights) > (1 << table.bits) // 2
    assert table.alias.max() < len(weights)


def test_bad_weights():
    for weights in ([0], [0, 0], [-1, 2]):
        with pytest.raises(ValueError):
            tables.choice_table(weights)


def test_events_per_shot_from_tables_are_within_the_bound():
    """A whole block: P(count = n) and P(source) together stay within 2**-60 of the law."""
    probabilities = [0.001, 0.02, 1e-9, 0.3, 1e-18]
    found = [rates.subgroup_rate(p) for p in probabilities]
    table = tables.choice_table(found)
    drawn = _probabilities(table, len(found))
    with mpmath.workdps(60):
        exact = [-mpmath.log1p(-mpmath.mpf(p)) for p in probabilities]
        for words, rate in zip(drawn, exact):
            assert abs(mpmath.mpf(words) / WORD - rate / mpmath.fsum(exact)) < mpmath.ldexp(1, -60)


# The bytes of tables that cover small and large means, many weights and all rates of the noise channels.
DIGEST = "35de65626cf091607880ab7dc4f2a7f88a1aebdf5ec9f671f39191f68e5209b1"


def test_the_bytes_are_the_same_on_every_platform():
    digest = hashlib.sha256()

    def add(values, dtype):
        digest.update(np.asarray(values, dtype=dtype).tobytes())

    for mean in MEANS:
        table = tables.count_table(mean)
        assert table.thresholds.dtype == np.uint64
        add([table.first], "<i8")
        add(table.thresholds, "<u8")
    for weights in _weight_lists():
        table = tables.choice_table(weights)
        assert table.threshold.dtype == np.uint64 and table.alias.dtype == np.uint32
        add([table.bits], "<i8")
        add(table.threshold, "<u8")
        add(table.alias, "<u4")
    every = []
    for q, m, p in itertools.product([2, 3, 5, 7, 65537, 2147483629], [1, 2, 4], [1e-12, 1e-4, 0.001, 0.01, 0.4]):
        every.append(rates.subgroup_rate(p / (1.0 - 1 / q ** m)))
    table = tables.choice_table(every)
    add(table.threshold, "<u8")
    add(table.alias, "<u4")
    for shots in (1, 256, 1024):
        table = tables.count_table(shots * sum(every))
        add(table.thresholds, "<u8")
    assert digest.hexdigest() == DIGEST
