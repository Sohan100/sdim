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
# row. SPAN: a uniform combination of its rows, zero included. ONCE: one of the listed combinations of its
# rows, by weight, and only the first event of the source in a shot counts.
FIXED, LINE, SPAN, ONCE = range(4)

# Equal sources are merged as long as their rate stays within this many events in a shot. One mechanism
# has at most 53 ln 2 = 36.7 of them.
MAX_RATE = 64 << RATE_BITS

# At q = 2 a span of at most this many rows is written out as its non-zero elements.
QUBIT_SPAN_ROWS = 4


class Source(NamedTuple):
    """
    One source of noise events.

    Attributes:
        kind (int): FIXED, LINE, SPAN or ONCE.
        rate (int or None): Mean number of events in a shot, in units of 2**-RATE_BITS. None for a source
            that has exactly one event in every shot, which is always a SPAN or a ONCE source.
        rows (tuple): The rows, each a tuple of (target, value) pairs in increasing target order, with
            values 1 .. q - 1. At prime q the rows of a source with several are in reduced row echelon form.
        choices (tuple): For ONCE the coefficients of the rows in each choice, as tuples. Empty otherwise.
        weights (tuple): For ONCE the weight of each choice, positive integers. Empty otherwise.
    """

    kind: int
    rate: int | None
    rows: tuple
    choices: tuple = ()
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


def table_choices(table, coordinates: list, q: int) -> dict:
    """
    What the rows of a table do to the visible rows of a mechanism.

    Args:
        table (sdim.dem.PauliTable): The table.
        coordinates (list): For each coordinate of the table its response, as a tuple of residues.
        q (int): The dimension.

    Returns:
        dict: {response: probability} with exact Fractions, in the order of the table. Rows without a
            response are left out, and rows with equal responses are added.
    """
    out: dict = {}
    for coefficients, probability in zip(table.coefficients.tolist(), table.probabilities.tolist()):
        if probability <= 0.0:
            continue
        response = tuple(sum(c * v for c, v in zip(coefficients, column)) % q for column in zip(*coordinates))
        if any(response):
            out[response] = out.get(response, 0) + Fraction(probability)
    return out


def table_rates(choices: dict, q: int) -> list | None:
    """
    The rates of a table at q = 2, one for each element of Z_2^r (bit j is row j), or None without rates.

    Raises:
        ValueError: If the choices sum to more than 1.
    """
    total = sum(choices.values())
    if total > 1:
        raise ValueError("the probabilities of a table sum to more than 1")
    if q != 2 or total == 1 or not choices:
        return None
    probabilities = [Fraction(0)] * (1 << len(next(iter(choices))))
    probabilities[0] = 1 - total
    for response, p in choices.items():
        probabilities[sum(1 << j for j, bit in enumerate(response) if bit)] = p
    return qubit_channel_rates(probabilities)


def once_rate(choices: dict) -> tuple:
    """(rate, weights) of the first events of a table: rate None if its choices sum to 1."""
    total = sum(choices.values())
    scale = max(p.denominator for p in choices.values())    # powers of two: a multiple of every one
    weights = tuple(p.numerator * (scale // p.denominator) for p in choices.values())
    keep = 1 - total
    return None if total == 1 else neg_log_ratio(keep.numerator, keep.denominator), weights


def _table_sources(mechanism, generators: list, q: int, prime: bool) -> list:
    """The sources of one table mechanism: FIXED rows at q = 2 when it has rates, one ONCE source otherwise."""
    if prime:
        rows = _reduced_rows(generators, q)
        # In reduced form the coefficients of a combination are its values at the pivots.
        pivots = [min(row) for row in rows]
        coordinates = [tuple(g.get(pivot, 0) for pivot in pivots) for g in generators]
    else:
        rows = [g for g in generators if g]
        seen = iter(range(len(rows)))
        units = [next(seen) if g else None for g in generators]
        coordinates = [tuple(int(j == u) for j in range(len(rows))) for u in units]
    if not rows:
        return []
    choices = table_choices(mechanism.table, coordinates, q)
    if not choices:
        return []
    rates = table_rates(choices, q)
    if rates is not None:
        return [Source(FIXED, rate, (_combination(rows, element),)) for element, rate in enumerate(rates) if rate]
    rate, weights = once_rate(choices)
    if rate == 0:
        return []
    return [Source(ONCE, rate, tuple(map(_frozen, rows)), tuple(choices), weights)]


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

    Sources of one kind with the same rows are merged, and their rates add. When the sum would pass
    MAX_RATE, a new source with the same rows starts, and later ones join it. ONCE sources and sources with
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
    out: list = []
    latest: dict = {}
    for mechanism in dem.mechanisms:
        generators = []
        for generator in mechanism.generators:
            row: dict = {}
            _add_row(row, generator, 1, q)
            generators.append(row)
        if mechanism.table is not None:
            sources = _table_sources(mechanism, generators, q, prime)
        else:
            sources = _subgroup_sources(mechanism.probability, generators, q, prime)
        for source in sources:
            if source.kind == ONCE or source.rate is None:
                out.append(source)
                continue
            key = (source.kind, source.rows)
            at = latest.get(key)
            if at is not None and out[at].rate + source.rate <= MAX_RATE:
                out[at] = out[at]._replace(rate=out[at].rate + source.rate)
            else:
                latest[key] = len(out)
                out.append(source)
    return out
