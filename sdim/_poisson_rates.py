"""
Rates of the noise events of a detector error model, as exact integers.

A mechanism that adds a uniform element of a group H with probability pi has the law of a Poisson
number of events with mean -ln(1 - pi), each adding its own uniform element of H. Independent
mechanisms on one group add their means. `docs/noise-events.md` has the proof, the rate of every
noise channel and the channels without a rate.

`event_sources` turns a model into a list of `Source`s, one for every distinct thing an event can
do. A rate is an integer in units of 2**-RATE_BITS. It is computed in integer arithmetic only, so it is
the same on every platform.
"""

from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

from . import _class_math
from ._primes import isprime

# Rates are integers in units of 2**-RATE_BITS.
RATE_BITS = 128
_GUARD = _class_math._BITS - RATE_BITS

# What one event of a source adds. FIXED: always the same row. LINE: a uniform non-zero multiple of one
# row. SPAN: a uniform combination of its rows, zero included. ONCE: one of its rows, by weight, and only
# the first event of the source in a shot counts.
FIXED, LINE, SPAN, ONCE = range(4)

# At q = 2 a span of at most this many rows is written out as its non-zero elements.
QUBIT_SPAN_ROWS = 4


class Source(NamedTuple):
    """
    One source of noise events.

    Attributes:
        kind (int): FIXED, LINE, SPAN or ONCE.
        rate (int or None): Mean number of events in a shot, in units of 2**-RATE_BITS. None for a source
            that has exactly one event in every shot.
        rows (tuple): The rows, each a tuple of (target, value) pairs in increasing target order, with
            values 1 .. q - 1.
        weights (tuple): For ONCE the weight of each row, positive integers. Empty otherwise.
    """

    kind: int
    rate: int | None
    rows: tuple
    weights: tuple = ()


def neg_log_ratio(n: int, d: int) -> int:
    """
    floor(2**RATE_BITS * ln(d / n)) for integers 0 < n <= d.

    The logarithm of a rational number other than 1 is irrational, so the floor is well defined and a
    finer enclosure always decides it.
    """
    if not 0 < n <= d:
        raise ValueError("neg_log_ratio needs 0 < n <= d")
    if n == d:
        return 0
    e = d.bit_length() - n.bit_length()
    if d < n << e:
        e -= 1
    y = e * _class_math._LOG[-1] + _class_math._log_ratio(d, n << e)
    error = 1024 + 512 * e
    low = (y - error) >> _GUARD
    if low == (y + error) >> _GUARD:
        return low
    return _neg_log_slow(n, d)


def _neg_log_slow(n: int, d: int) -> int:
    """`neg_log_ratio` from `decimal`, at growing precision until the floor is certain."""
    from decimal import MAX_EMAX, MIN_EMIN, ROUND_FLOOR, Context, Decimal

    precision = 80
    while True:
        c = Context(prec=precision, Emin=MIN_EMIN, Emax=MAX_EMAX, traps=[])
        # Each step is within one unit in the last place, and the quotient's error moves the logarithm by
        # no more than its relative error.
        y = c.ln(c.divide(Decimal(d), Decimal(n)))
        slack = c.scaleb(Decimal(4), 4 - precision)
        scale = Decimal(1 << RATE_BITS)
        low, high = (int(c.multiply(v, scale).to_integral_value(ROUND_FLOOR))
                     for v in (c.subtract(y, slack), c.add(y, slack)))
        if low == high:
            return low
        precision *= 2


def subgroup_rate(pi) -> int | None:
    """
    The rate -ln(1 - pi) of a mechanism that adds a uniform element of a group with probability pi.

    Args:
        pi (float): The probability, read as the exact value of the binary64 number.

    Returns:
        int or None: The rate in units of 2**-RATE_BITS, rounded down. None for pi = 1, which no finite rate
            gives.

    Raises:
        ValueError: If pi is not in [0, 1].
    """
    pi = float(pi)
    if not 0.0 <= pi <= 1.0:
        raise ValueError(f"a probability must be in [0, 1], not {pi!r}")
    if pi == 1.0:
        return None
    n, d = pi.as_integer_ratio()
    return neg_log_ratio(d - n, d)


def qubit_channel_rates(probabilities: list) -> list | None:
    """
    The rates of a channel on Z_2^r, one for each element, or None if it has none.

    With F the Walsh-Hadamard transform of the channel, the rate of a != 0 is
    2**-r * sum over c of (-1)**(a.c) ln F(c). The channel is a Poisson number of independent flips
    exactly when every F(c) is positive and no rate is negative. Every logarithm is rounded down to a
    whole unit, so a sum within 2**r units of 0 is taken as 0.

    Args:
        probabilities (list): 2**r Fractions that sum to 1.

    Returns:
        list or None: 2**r integers in units of 2**-RATE_BITS, with 0 for the element 0.
    """
    size = len(probabilities)
    values = _walsh([Fraction(p) for p in probabilities])
    if min(values) <= 0:
        return None
    # ln F = -(the logarithms below), so the sign flips in the sum.
    sums = _walsh([neg_log_ratio(v.numerator, v.denominator) for v in values])
    rates = [0]
    for total in sums[1:]:
        total = -total
        if total < -size:
            return None
        rates.append(0 if total <= size else total // size)
    return rates


def _walsh(values: list) -> list:
    """The Walsh-Hadamard transform of a list whose length is a power of two."""
    values = list(values)
    step = 1
    while step < len(values):
        for start in range(0, len(values), 2 * step):
            for i in range(start, start + step):
                a, b = values[i], values[i + step]
                values[i], values[i + step] = a + b, a - b
        step *= 2
    return values


def _add_row(into: dict, row: dict, factor: int, q: int) -> None:
    """into += factor * row mod q, keeping only the non-zero entries."""
    for target, value in row.items():
        new = (into.get(target, 0) + factor * value) % q
        if new:
            into[target] = new
        else:
            into.pop(target, None)


def _reduced_rows(rows: list, q: int) -> list:
    """The reduced row echelon form of rows over a prime q, by increasing pivot: equal for equal spans."""
    basis: dict = {}
    for row in rows:
        row = dict(row)
        for pivot, other in basis.items():
            if pivot in row:
                _add_row(row, other, -row[pivot], q)
        if not row:
            continue
        pivot = min(row)
        inverse = pow(row[pivot], -1, q)
        row = {target: value * inverse % q for target, value in row.items()}
        for other in basis.values():
            if pivot in other:
                _add_row(other, row, -other[pivot], q)
        basis[pivot] = row
    return [basis[pivot] for pivot in sorted(basis)]


def _frozen(row: dict) -> tuple:
    return tuple(sorted(row.items()))


def _table_alternatives(mechanism, generators: list, q: int) -> dict:
    """The visible rows of a table mechanism, {row: probability}, exact and without the zero row."""
    table = mechanism.table
    out: dict = {}
    for coefficients, probability in zip(table.coefficients.tolist(), table.probabilities.tolist()):
        if probability <= 0.0:
            continue
        row: dict = {}
        for coefficient, generator in zip(coefficients, generators):
            _add_row(row, generator, coefficient, q)
        if row:
            key = _frozen(row)
            out[key] = out.get(key, 0) + Fraction(probability)
    return out


def _table_sources(alternatives: dict, q: int) -> list:
    """The sources of one table mechanism: FIXED rows at q = 2 when it has rates, one ONCE source otherwise."""
    if not alternatives:
        return []
    total = sum(alternatives.values())
    if total > 1:
        raise ValueError("the probabilities of a table sum to more than 1")
    if q == 2 and total < 1:
        sources = _qubit_table_sources(alternatives, total)
        if sources is not None:
            return sources
    scale = 1
    for p in alternatives.values():
        scale = max(scale, p.denominator)      # powers of two, so the largest is a multiple of all
    weights = tuple(p.numerator * (scale // p.denominator) for p in alternatives.values())
    rate = None if total == 1 else neg_log_ratio((1 - total).numerator, (1 - total).denominator)
    return [Source(ONCE, rate, tuple(alternatives), weights)]


def _qubit_table_sources(alternatives: dict, total: Fraction) -> list | None:
    basis = _reduced_rows([dict(row) for row in alternatives], 2)
    pivots = [min(row) for row in basis]
    size = 1 << len(basis)
    probabilities = [Fraction(0)] * size
    probabilities[0] = 1 - total
    for row, p in alternatives.items():
        targets = dict(row)
        # In reduced form a row is the sum of the basis rows whose pivots it contains.
        probabilities[sum(1 << j for j, pivot in enumerate(pivots) if pivot in targets)] += p
    rates = qubit_channel_rates(probabilities)
    if rates is None:
        return None
    return [Source(FIXED, rate, (_combination(basis, element),)) for element, rate in enumerate(rates) if rate]


def _combination(rows: list, element: int) -> tuple:
    """The sum mod 2 of the rows whose bit is set in element."""
    row: dict = {}
    for j, other in enumerate(rows):
        if element >> j & 1:
            _add_row(row, other, 1, 2)
    return _frozen(row)


def _subgroup_sources(pi, generators: list, q: int, prime: bool) -> list:
    """The sources of a mechanism that adds a uniform combination of its generators with probability pi."""
    rate = subgroup_rate(pi)
    rows = _reduced_rows(generators, q) if prime else [g for g in generators if g]
    if rate == 0 or not rows:
        return []
    if rate is None:
        return [Source(SPAN, None, tuple(map(_frozen, rows)))]
    if q == 2 and len(rows) <= QUBIT_SPAN_ROWS:
        share = rate >> len(rows)
        return [Source(FIXED, share, (_combination(rows, e),)) for e in range(1, 1 << len(rows))] if share else []
    if len(rows) == 1:
        share = rate * (q - 1) // q
        return [Source(LINE, share, (_frozen(rows[0]),))] if share else []
    return [Source(SPAN, rate, tuple(map(_frozen, rows)))]


def event_sources(dem) -> list:
    """
    The sources of noise events of a detector error model.

    Sources of one kind with the same rows are merged, and their rates add. ONCE sources and sources with
    one event in every shot are never merged. The order is that of first appearance in the model.

    Args:
        dem (sdim.dem.DetectorErrorModel): An exact model.

    Returns:
        list: The `Source`s. Independent Poisson events with these rates have the law of the model.

    Raises:
        ValueError: If a probability is not in [0, 1], or the rows of a table sum to more than 1.
    """
    q = int(dem.dimension)
    prime = isprime(q)
    merged: dict = {}
    for index, mechanism in enumerate(dem.mechanisms):
        generators = []
        for generator in mechanism.generators:
            row: dict = {}
            _add_row(row, generator, 1, q)
            generators.append(row)
        if mechanism.table is not None:
            sources = _table_sources(_table_alternatives(mechanism, generators, q), q)
        else:
            sources = _subgroup_sources(mechanism.probability, generators, q, prime)
        for source in sources:
            key = index if source.kind == ONCE or source.rate is None else (source.kind, source.rows)
            old = merged.get(key)
            merged[key] = source if old is None else source._replace(rate=old.rate + source.rate)
    return list(merged.values())
