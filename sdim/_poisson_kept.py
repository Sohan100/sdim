"""
Lists of fired mechanisms that are kept for the next call.

To draw the lists of one shot takes the events of its whole tile. So a stream that is read a few shots at a time draws
more shots than it was asked for, and the next calls copy theirs. The first call draws no more than its own shots, so it
doesn't pay for calls that may never come. Every later one that finds nothing kept draws `_GROW` times as many as the
one before, up to the end of the tile. The lists of a shot depend on its number only, so none of this changes them.
Internal, as `sdim._poisson_fired`.
"""

from __future__ import annotations

from .dem import FiredMechanisms, _fired_rows, _join_fired

_GROW = 8
# A call for more than this many tiles beyond the kept lists draws all of its shots, to save the copy of joined parts.
_JOIN_TILES = 4


class KeptLists:
    """
    The lists of a stream of shots, some of them kept from the last draw.

    Args:
        size (int): The number of shots of a tile.
    """

    def __init__(self, size: int):
        self._size = size
        # The stream, the first and the end of the kept shots, their lists, the size of the last draw, and the end of the
        # last call. Replaced as one tuple, so that a thread never sees half of a change.
        self._state = (None, 0, 0, None, 0, 0)

    def lists(self, draw, stream, first: int, shots: int, threads: int | None = None) -> FiredMechanisms:
        """
        The lists of shots first .. first + shots - 1. The caller may write to them.

        Args:
            draw: draw(first, shots, threads) returns the lists of these shots as new arrays.
            stream: What tells the stream of `draw` from others.
            first, shots (int): The shots.
            threads (int | None): For `draw`.
        """
        if not shots:
            return draw(first, 0, threads)
        size, end = self._size, first + shots
        key, start, stop, kept, drawn, last = self._state
        same = key == stream
        inside = same and start <= first < stop
        if inside and end <= stop:
            self._state = (key, start, stop, kept, drawn, end)
            return _fired_rows(kept, first - start, end - start)
        head, begin = [], first
        if inside and end - stop <= _JOIN_TILES * size:
            head, begin = [_fired_rows(kept, first - start, stop - start)], stop
        # Calls go on where the last one ended, or after shots without lists.
        more = same and 0 <= first - last < size
        until = max(end, min(-(-end // size) * size, begin + _GROW * drawn)) if more else end
        made = draw(begin, until - begin, threads)
        if until == end:
            self._state = (stream, end, end, None, until - begin, end)
        elif shots <= size:
            self._state = (stream, begin, until, made, until - begin, end)
            made = _fired_rows(made, 0, end - begin)
        else:
            # Copies of the few that are left, and the large part as it is.
            self._state = (stream, end, until, _fired_rows(made, end - begin, until - begin), until - begin, end)
            n = int(made.offsets[end - begin])
            made = FiredMechanisms(made.offsets[:end - begin + 1], made.mechanism_index[:n],
                                   made.coefficient_offsets[:n + 1],
                                   made.coefficients[:int(made.coefficient_offsets[n])])
        return _join_fired(head + [made]) if head else made
