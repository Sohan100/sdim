"""
A throwaway list of one slot's shots, held as values until someone looks. Not part of sdim.

Reading one shot builds its result object and keeps it, so `shots[3] is shots[3]` and a changed attribute
stays. A loop over the shots, or a call that changes the list, turns it into a real list once. With a `group`,
the first such use turns every list of the group into a real list in one pass.
"""

from __future__ import annotations

from collections.abc import MutableSequence
from itertools import repeat

import numpy as np

from sdim._gc import _gc_paused


class ShotList(MutableSequence):
    __slots__ = ("cls", "qudit", "deterministic", "values", "made", "items", "group")

    def __init__(self, cls, qudit: int, deterministic: bool, values: np.ndarray, made: dict | None = None):
        self.cls, self.qudit, self.deterministic, self.values = cls, qudit, deterministic, values
        self.made = made if made is not None else {}  # index -> object already handed out
        self.items = None                             # the real list, once changed
        self.group = None                             # the lists to make together

    def _one(self, index: int):
        found = self.made.get(index)
        if found is None:
            found = self.made[index] = self.cls(self.qudit, self.deterministic, int(self.values[index]))
        return found

    def _list(self) -> list:
        if self.items is None:
            with _gc_paused():  # as sdim pauses it where it makes these objects today
                for member in self.group or (self,):
                    member._build()
        return self.items

    def _build(self) -> None:
        if self.items is None:
            items = list(map(self.cls, repeat(self.qudit, len(self.values)), repeat(self.deterministic),
                             self.values.tolist()))
            for index, found in self.made.items():
                items[index] = found
            self.items, self.values, self.made = items, None, None

    def __len__(self):
        return len(self.values) if self.items is None else len(self.items)

    def __getitem__(self, index):
        if self.items is not None:
            return self.items[index]
        if isinstance(index, slice):
            return [self._one(i) for i in range(*index.indices(len(self.values)))]
        length = len(self.values)
        if index < -length or index >= length:
            raise IndexError("list index out of range")
        return self._one(index % length)

    def __iter__(self):
        return iter(self._list())  # a loop over every shot makes them all at once

    def __setitem__(self, index, value):
        self._list()[index] = value

    def __delitem__(self, index):
        del self._list()[index]

    def insert(self, index, value):
        self._list().insert(index, value)

    def sort(self, *, key=None, reverse=False):
        self._list().sort(key=key, reverse=reverse)

    def copy(self):
        return list(self)

    def __eq__(self, other):
        if isinstance(other, (list, ShotList)):
            return list(self) == list(other)
        return NotImplemented

    __hash__ = None

    def __add__(self, other):
        return list(self) + list(other) if isinstance(other, (list, ShotList)) else NotImplemented

    def __radd__(self, other):
        return list(other) + list(self) if isinstance(other, list) else NotImplemented

    def __mul__(self, count):
        return list(self) * count

    __rmul__ = __mul__

    def __repr__(self):
        return repr(list(self))

    def __reduce__(self):
        return (list, (list(self),))  # pickles and deep copies as the list it stands for
