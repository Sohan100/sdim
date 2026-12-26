"""
Lists that come again with moved numbers, as those of the rounds of a memory. A GPU gets them once, with their number. Internal.

An item is a relation between records or a place of noise. It has a list of terms, each with a number and a factor, and a label.
Items i and i + period are a round apart if they have equal labels and factors, and each number is the same or has moved by one
step for the whole round.
"""

from typing import NamedTuple

import numpy as np

_PERIODS = 8            # the most frequent distances between equal items that are looked at
_TRIED = 3              # of these the ones with the most equal items, for each key, are compared term by term
_FEWEST_SAVED = 16      # items that a part has to leave out


class Part(NamedTuple):
    """Items first .. last - 1, which come `times` times. Their numbers that move do so by `step` each time."""

    first: int
    last: int
    times: int
    step: int


def ranges(starts, sizes) -> np.ndarray:
    """starts[0] .. starts[0] + sizes[0] - 1, then the same for the next one."""
    ends = np.cumsum(sizes)
    return np.repeat(starts - ends + sizes, sizes) + np.arange(int(ends[-1]) if len(ends) else 0)


def _periods(key: np.ndarray) -> list:
    """The most frequent distances from an entry to the next one that is equal."""
    order = np.argsort(key, kind="stable")
    same = key[order[1:]] == key[order[:-1]]
    gaps, many = np.unique((order[1:] - order[:-1])[same], return_counts=True)
    return gaps[np.argsort(-many, kind="stable")[:_PERIODS]].tolist()


def _candidates(keys: list) -> list:
    """The distances that may be rounds. The keys of two items a round apart are equal."""
    found = set()
    for key in keys:
        # Next to `key` itself the places where a stretch of equal items ends, which a round has inside.
        ends = np.append(np.flatnonzero(key[1:] != key[:-1]), len(key) - 1)
        lengths = np.diff(ends, prepend=-1).astype(np.uint64)
        turns = np.arange(len(key), dtype=np.uint64) << np.uint64(32)       # no two are equal
        turns[ends] = key[ends] * np.uint64(3) + lengths * np.uint64(0x94D049BB133111EB)
        found |= {*_periods(key), *_periods(turns)}
    # A key without the numbers is equal at many distances that are no rounds, so each key has its own best ones.
    tried = set()
    for key in keys:
        many = {period: int(np.count_nonzero(key[period:] == key[:-period])) for period in found}
        tried |= set(sorted(found, key=lambda period: (-many[period], period))[:_TRIED])
    return sorted(tried)


def _repeats(period: int, step, first, sizes, labels, numbers, factors) -> tuple:
    """
    For each item how often it and the next period - 1 come one after the other, each time moved as far as the time before. Then
    the step of each item, and for each term whether it moves. `step` is None for the most
    frequent one.
    """
    n = len(sizes) - period
    same = (sizes[period:] == sizes[:n]) & (labels[period:] == labels[:n])
    # The terms of an item next to those of the later one.
    which = np.flatnonzero(same)
    here, there = ranges(first[which], sizes[which]), ranges(first[which + period], sizes[which])
    owner = np.repeat(which, sizes[which])
    moved = numbers[there] - numbers[here]
    if step is None:
        values, many = np.unique(moved[moved != 0], return_counts=True)
        step = np.full(n, values[np.argmax(many)] if len(values) else 0)
    else:
        step = step[period:] - step[:n]
    fits = (factors[here] == factors[there]) & ((moved == 0) | (moved == step[owner]))
    same[owner[~fits]] = False
    moves = np.zeros(len(numbers), bool)
    moves[here] = moved != 0
    # A run stops where the step changes, and where another set of terms moves than the time before.
    stop = ~same
    stop[1:] |= step[1:] != step[:-1]
    turned = owner[moves[here] != moves[there]] + period
    stop[turned[turned < n]] = True
    stops = np.append(np.flatnonzero(stop), n)
    end = stops[np.searchsorted(stops, np.arange(n), side="right")]
    times = np.ones(len(sizes), np.int64)
    times[:n] += np.where(same, (end - np.arange(n)) // period, 0)
    return times, step, moves


def fold(sizes, labels, numbers, factors, at=None) -> tuple:
    """
    The parts of a list of items, in order, and for each term whether its number moves with its part. The terms of item i are the
    sizes[i] next ones. `at` has a number for each item that has to move by the step of its part.
    """
    n = len(sizes)
    first = np.cumsum(sizes) - sizes
    moves = np.zeros(len(numbers), bool)
    if n <= _FEWEST_SAVED:
        return ([Part(0, n, 1, 0)] if n else []), moves
    owner = np.repeat(np.arange(n), sizes)
    weights = (np.asarray(factors).astype(np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
    # The second key also has the numbers, from that of the item or of its first term on.
    begin = at if at is not None else numbers[np.minimum(first, max(0, len(numbers) - 1))] if len(numbers) else first
    keys = [labels.astype(np.uint64) * np.uint64(1 << 32) + sizes.astype(np.uint64) for _ in range(2)]
    np.add.at(keys[0], owner, weights)
    np.add.at(keys[1], owner, weights * ((numbers - begin[owner]).astype(np.uint64) + np.uint64(1)))
    # The third one has the way from the item before, which tells a round from a row of equal items. It has no other numbers,
    # since one that stays has another distance in every round.
    way = np.diff(begin, prepend=begin[:1]).astype(np.uint64)
    keys.append(keys[0] + way * np.uint64(0xD6E8FEB86659FD93))
    # For each item the period that leaves out the most of those after it.
    saved, best, found = np.zeros(n, np.int64), np.zeros(n, np.int64), []
    for period in _candidates(keys):
        found.append((period, *_repeats(period, at, first, sizes, labels, numbers, factors)))
        times = found[-1][1]
        saves = np.where(times >= 3, (times - 1) * period, 0)
        best[saves > saved] = len(found) - 1
        saved = np.maximum(saved, saves)
    parts, done = [], 0
    for i in np.flatnonzero(saved >= _FEWEST_SAVED).tolist():
        if i < done:
            continue
        period, times, step, own_moves = found[best[i]]
        if done < i:
            parts.append(Part(done, i, 1, 0))
        parts.append(Part(i, i + period, int(times[i]), int(step[i])))
        here = slice(int(first[i]), int(first[i + period - 1] + sizes[i + period - 1]))
        moves[here] = own_moves[here]
        done = i + int(times[i]) * period
    if done < n:
        parts.append(Part(done, n, 1, 0))
    return parts, moves


def kept(parts: list) -> np.ndarray:
    """The items that stay."""
    return np.concatenate([np.zeros(0, np.int64), *(np.arange(p.first, p.last) for p in parts)])
