"""
Rates of the noise events of a detector error model, as exact integers.

A mechanism that adds a uniform element of a group H with probability pi has the law of a Poisson
number of events with mean -ln(1 - pi), each adding its own uniform element of H. `docs/design/noise-events.md` has
the proof, the rate of every noise channel and the channels without a rate.

`event_sources` turns a model into a list of `Source`s, in most cases one for each mechanism. A rate is an
integer in units of 2**-RATE_BITS. It is computed in integer arithmetic only, so it is the same on every
platform.
"""

from __future__ import annotations

import operator
from collections import namedtuple

import numpy as np

from . import _backend, _class_math
from ._primes import isprime

# Rates are integers in units of 2**-RATE_BITS.
RATE_BITS = 128
_GUARD = _class_math._BITS - RATE_BITS

# What one event of a source adds. FIXED: always the same row. LINE: a uniform non-zero multiple of one
# row. SPAN: a uniform combination of its rows, zero included. ONCE: one of the listed combinations of its
# rows, by weight, and only the first event of the source in a shot counts.
FIXED, LINE, SPAN, ONCE = range(4)


# Every program with noise imports this module, and `typing.NamedTuple` takes three times as long to make a class.
class Source(namedtuple("Source", "kind rate rows choices weights", defaults=((), ()))):
    """
    One source of noise events.

    Attributes:
        kind (int): FIXED, LINE, SPAN or ONCE.
        rate (int or None): Mean number of events in a shot, in units of 2**-RATE_BITS. None for a source
            that has exactly one event in every shot, which is always a SPAN or a ONCE source.
        rows (tuple): The rows, each a tuple of (target, value) pairs in increasing target order, with
            values 1 .. q - 1. They are independent at prime q: the first independent generators of a
            mechanism at q = 2, and the reduced row echelon form of a span at q > 2 and of a table.
        choices (tuple): For ONCE the coefficients of the rows in each choice, as tuples. Empty otherwise.
        weights (tuple): For ONCE the weight of each choice, positive integers. Empty otherwise.
    """

    __slots__ = ()


def neg_log_ratio(n: int, d: int) -> int:
    """
    floor(2**RATE_BITS * ln(d / n)) for integers 0 < n <= d.

    The logarithm of a rational number other than 1 is irrational, so the floor is well defined and a
    finer enclosure always decides it.
    """
    if not 0 < n <= d:
        raise ValueError("neg_log_ratio needs 0 < n <= d")
    if (d - n) << RATE_BITS <= n:
        return 0        # ln(d / n) < (d - n) / n unless n = d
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


def subgroup_rates(probabilities) -> list:
    """
    `subgroup_rate` of each probability, by the native code where there is one.

    Args:
        probabilities (list or numpy.ndarray): The probabilities.

    Returns:
        list: The rate of each, an int, or None for probability 1.

    Raises:
        ValueError: If one is not in [0, 1].
    """
    values = np.ascontiguousarray(probabilities, dtype=np.float64).reshape(-1)
    native = _backend._native()
    if native is None:
        known = {p: subgroup_rate(p) for p in set(values.tolist())}
        return [known[p] for p in values.tolist()]
    limbs, settled = native.poisson_rates(values)
    rates = [low | middle << 64 | high << 128 for low, middle, high in limbs.tolist()]
    for i in np.flatnonzero(settled == 0).tolist():
        rates[i] = subgroup_rate(values[i])
    return rates


def sum_rates(sums: list, bits: int) -> list:
    """
    The rates -ln(1 - x / 2**bits) of integers 0 <= x < 2**bits, by the native code where there is one.

    Args:
        sums (list): The integers x, such as sums of probabilities, which no float needs to hold.
        bits (int): The number of bits after the point.

    Returns:
        list: The rate of each, in units of 2**-RATE_BITS, rounded down.
    """
    native = _backend._native()
    one = 1 << bits
    if native is None or bits > 128:
        return [neg_log_ratio(one - x, one) for x in sums]
    words = np.frombuffer(b"".join([(x << 128 - bits).to_bytes(16, "little") for x in sums]), dtype="<u8")
    limbs, settled = native.poisson_sum_rates(words.astype(np.uint64).reshape(-1, 2))
    return [low | middle << 64 | high << 128 if known else neg_log_ratio(one - x, one)
            for x, (low, middle, high), known in zip(sums, limbs.tolist(), settled.tolist())]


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
    from fractions import Fraction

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
    """The reduced row echelon form of rows over a prime q, by increasing pivot."""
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


def choice_weights(weights: list | tuple) -> list:
    """Integers that sum to 2**64, each within 1 of 2**64 * weight / sum(weights): differences of floors."""
    total = sum(weights)
    if total <= 0 or min(weights) < 0:
        raise ValueError("a choice needs weights of at least 0 with a positive sum")
    out = []
    partial = last = 0
    for w in weights:
        partial += w
        reached = (partial << 64) // total
        out.append(reached - last)
        last = reached
    return out


def _choice_lists(weights: list | tuple) -> tuple[int, list, list]:
    """
    The integer alias table, before storing thresholds and aliases in separate arrays for the
    event sampler or interleaving them for forward frames. The order of equal weights matters
    for a seeded draw. Keep both samplers on the same construction.
    """
    left = choice_weights(weights)
    # One cell would need a shift by 64 bits and room for 2**64. With two or more, only a weight on its
    # way through `left` can be 2**64, when it is the only one above 0.
    bits = max(1, (len(left) - 1).bit_length())
    if bits > 32:
        raise ValueError("a choice table holds at most 2**32 weights")
    cells = 1 << bits
    room = 1 << 64 - bits
    left += [0] * (cells - len(left))
    threshold = [0] * cells
    alias = list(range(cells))
    small = [i for i, w in enumerate(left) if w < room]
    large = [i for i, w in enumerate(left) if w >= room]
    while small:
        s = small.pop()
        g = large[-1]
        threshold[s] = left[s]
        alias[s] = g
        left[g] -= room - left[s]
        if left[g] < room:
            small.append(large.pop())
    return bits, threshold, alias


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
    from fractions import Fraction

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
    from fractions import Fraction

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


def table_parts(table, coordinates: list, q: int) -> tuple:
    """
    `table_choices`, `table_rates` and `once_rate` in one, with integers for the fractions.

    Returns:
        tuple: (rates, rate, choices, weights). At q = 2 with rates it is (rates, None, (), ()), and else
            (None, rate, choices, weights) with choices as a tuple. Without choices it is ([], None, (), ()).

    Raises:
        ValueError: If the choices sum to more than 1.
    """
    ratios = [p.as_integer_ratio() if p > 0.0 else (0, 1) for p in table.probabilities.tolist()]
    # Every denominator is a power of two.
    scale = max([d for _, d in ratios], default=1)
    columns = [[x % q for x in column] for column in zip(*coordinates)]
    found: dict = {}
    for coefficients, (n, d) in zip(table.coefficients.tolist(), ratios):
        if n:
            response = tuple([sum(map(operator.mul, coefficients, column)) % q for column in columns])
            found[response] = found.get(response, 0) + n * (scale // d)
    found.pop((0,) * len(columns), None)
    if not found:
        return [], None, (), ()
    total, bits = sum(found.values()), scale.bit_length() - 1
    if total > scale:
        raise ValueError("the probabilities of a table sum to more than 1")
    if q == 2 and total < scale:
        rates = _flip_rates(found, scale, bits, len(columns))
        if rates is not None:
            return rates, None, (), ()
    weights = found.values()
    common = min((w & -w).bit_length() - 1 for w in weights)
    rate = None if total == scale else sum_rates([total], bits)[0]
    return None, rate, tuple(found), tuple([w >> common for w in weights])


def _flip_rates(choices: dict, scale: int, bits: int, rank: int) -> list | None:
    """`qubit_channel_rates` of choices whose probabilities are integers over `scale` = 2**bits."""
    size = 1 << rank
    probabilities = [0] * size
    for response, p in choices.items():
        probabilities[sum([1 << j for j, bit in enumerate(response) if bit])] = p
    probabilities[0] = scale - sum(probabilities)
    values = _walsh(probabilities)
    if min(values) <= 0:
        return None
    sums = _walsh(sum_rates([scale - v for v in values], bits))
    if max(sums[1:]) > size:
        return None
    return [0, *[0 if total >= -size else -total // size for total in sums[1:]]]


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
    if q == 2:
        rows = _independent_rows(generators)
    else:
        rows = _reduced_rows(generators, q) if prime else [g for g in generators if g]
    if rate == 0 or not rows:
        return []
    if rate is not None and len(rows) == 1:
        # Without the events that add zero.
        share = rate * (q - 1) // q
        return [Source(FIXED if q == 2 else LINE, share, (_frozen(rows[0]),))] if share else []
    return [Source(SPAN, rate, tuple(map(_frozen, rows)))]


def _independent_rows(rows: list) -> list:
    """The rows mod 2 that are not a sum of rows before them."""
    basis: dict = {}
    out = []
    for row in rows:
        rest = dict(row)
        while rest and min(rest) in basis:
            _add_row(rest, basis[min(rest)], 1, 2)
        if rest:
            basis[min(rest)] = rest
            out.append(row)
    return out


def event_sources(dem) -> list:
    """
    The sources of noise events of a detector error model.

    Every mechanism has its own sources, in the order of the model: one for each mechanism without a table and for
    each first-event table, and one for each row of a table with rates.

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
    for mechanism in dem.mechanisms:
        generators = []
        for generator in mechanism.generators:
            row: dict = {}
            _add_row(row, generator, 1, q)
            generators.append(row)
        if mechanism.table is not None:
            out += _table_sources(mechanism, generators, q, prime)
        else:
            out += _subgroup_sources(mechanism.probability, generators, q, prime)
    return out
