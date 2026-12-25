"""
Integer tables for the draws of noise events: Poisson counts and weighted choices.

`docs/design/noise-events.md` defines every table by exact integers and floors, so any correct program makes the
same bytes. Nothing here uses floating point or a math library. A 64-bit word u is compared with the
thresholds of a table, and every probability is within 2**-64 of the exact one.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._poisson_rates import RATE_BITS

_WORD = 1 << 64
# The largest mean of a count table, in events. A tile has at most 1024 shots. A mechanism without a table has a rate
# of at most 53 ln 2 < 37. The probabilities of a table are multiples of 2**-1074, so 1 minus their sum is 0 or at
# least 2**-1074, and its rate is at most 1074 ln 2 < 745.
MAX_MEAN = 1 << 20


class CountTable(NamedTuple):
    """
    Poisson counts by inversion: a word u gives first + (number of thresholds <= u).

    Attributes:
        first (int): The smallest count.
        thresholds (np.ndarray): uint64, increasing: floor(2**64 * P(N <= n)) for n = first, first + 1, ...
    """

    first: int
    thresholds: np.ndarray


class ChoiceTable(NamedTuple):
    """
    A weighted choice (Walker's alias method). A word u gives cell c = its top `bits` bits, and the
    choice is c if the other bits are below threshold[c], and alias[c] otherwise.

    Attributes:
        bits (int): The table has 2**bits cells.
        threshold (np.ndarray): uint64, one per cell.
        alias (np.ndarray): uint32, one per cell.
    """

    bits: int
    threshold: np.ndarray
    alias: np.ndarray


def count_table(mean: int) -> CountTable:
    """
    The table of a Poisson count.

    Args:
        mean (int): The mean in units of 2**-RATE_BITS, at least 0.

    Returns:
        CountTable: The exact floors of 2**64 times the distribution function.

    Raises:
        ValueError: If the mean is negative or above MAX_MEAN events.
    """
    if not 0 <= mean <= MAX_MEAN << RATE_BITS:
        raise ValueError(f"a mean number of events must be between 0 and {MAX_MEAN}")
    if mean == 0:
        return CountTable(0, np.full(1, _WORD - 1, dtype=np.uint64))
    bits = 128
    while True:
        table = _count_table(mean, bits)
        if table is not None:
            return table
        bits *= 2


def _count_table(mean: int, bits: int) -> CountTable | None:
    """
    `count_table` with terms of `bits` fractional bits, or None if some floor stays undecided.

    The terms are P(N = n) / P(N = m) with m = floor(mean), so the largest is 1 and no exponential is needed:
    the sum of all terms takes its place. Going away from m each term is the one before times
    a factor of at most 1, rounded down. So after k steps a term is at most k units too small, and it is
    never too large.
    """
    middle = mean >> RATE_BITS
    one = 1 << bits
    down = []
    term, n = one, middle
    while n > 0:
        term = (term * n << RATE_BITS) // mean
        if term == 0:
            break
        n -= 1
        down.append(term)
    first = n
    up = [one]
    term, n = one, middle
    while True:
        n += 1
        term = term * mean // (n << RATE_BITS)
        if term == 0:
            break
        up.append(term)
    # n is the first count with a computed term of 0. Its true term is at most len(up) units, and the
    # later ones fall at least as fast as the geometric series with ratio mean / (n + 1).
    room = (n + 1 << RATE_BITS) - mean
    above = len(up) * ((n + 1 << RATE_BITS) // room + 1)
    # Below `first` there are `first` counts, with terms of at most len(down) + 1 units each that
    # also fall geometrically, with ratio at most first / mean.
    below = 0
    if first:
        below = (len(down) + 1) * min(first, mean // (mean - (first << RATE_BITS)) + 1)
    terms = down[::-1] + up
    # The true partial sum is in [partial, partial + error], for the total as well.
    error = below + above + len(down) * (len(down) + 1) // 2 + len(up) * (len(up) + 1) // 2
    total = sum(terms)
    thresholds = []
    start = None
    partial = 0
    for k, term in enumerate(terms):
        partial += term
        low = (partial << 64) // (total + error)
        # Also below 1: some count is always above n.
        high = min((partial + error << 64) // total, _WORD - 1)
        if low != high:
            return None
        if low == 0:
            continue
        if start is None:
            start = first + k
        thresholds.append(low)
        if low == _WORD - 1:
            break
    else:
        return None
    if start == first and first > 0:
        return None     # the counts below `first` might have a threshold above 0
    return CountTable(start, np.array(thresholds, dtype=np.uint64))


def choice_weights(weights: list) -> list:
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


def choice_table(weights: list) -> ChoiceTable:
    """
    The alias table that picks i with probability choice_weights(weights)[i] / 2**64, exactly.

    Args:
        weights (list): Integers of at least 0 with a positive sum, at most 2**32 of them.

    Returns:
        ChoiceTable: 2**bits cells, at least 2 and the smallest power of two that holds all weights.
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
    return ChoiceTable(bits, np.array(threshold, dtype=np.uint64), np.array(alias, dtype=np.uint32))
