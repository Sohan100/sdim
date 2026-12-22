"""
A detector error model held as flat arrays, before anyone reads its list of mechanisms.

`DetectorErrorModel.from_circuit` puts a `ModelStore` in the model's __dict__ in place of the list.
`DetectorErrorModel.mechanisms` makes the list when it is first read, and from then on the list is
the model. A store never changes, so its arrays are read-only and samplers may keep them.
"""
from __future__ import annotations

import numpy as np

from . import _backend
from ._gc import _gc_paused


class ModelStore:
    """
    The mechanisms of a model.

    Mechanism i has probability[i] and the generators first[i] .. first[i + 1] - 1. Generator g has
    the entries offset[g] .. offset[g + 1] - 1 of target and coefficient, in the order of its dict.
    No mechanism has a table.

    The source of mechanism i joins the gates source_first[i] .. source_first[i + 1] - 1 with "+".
    A gate is four numbers of source_rows: an index into names, the gate's row in the circuit's
    IR, its qudit and its second qudit. names[k] is "N1[...]@" or "N2[...]@", and the second qudit
    is part of the text for N2 only.
    """

    __slots__ = ("probability", "first", "offset", "target", "coefficient", "source_first", "source_rows",
                 "names", "made", "_ranges")

    def __init__(self, probability, first, offset, target, coefficient, source_first, source_rows, names):
        for array in (probability, first, offset, target, coefficient, source_first, source_rows):
            array.setflags(write=False)
        self.probability = probability
        self.first = first
        self.offset = offset
        self.target = target
        self.coefficient = coefficient
        self.source_first = source_first
        self.source_rows = source_rows
        self.names = names
        self.made = {}
        self._ranges = None

    def __len__(self) -> int:
        return len(self.probability)

    def columns(self) -> tuple:
        """The arrays that sdim._native's sampler set-up reads."""
        return self.probability, self.first, self.offset, self.target, self.coefficient

    def materialize(self, fields: dict) -> list:
        """
        Puts the list of mechanisms in fields["mechanisms"] (a model's __dict__), in place of this
        store, and returns it. Threads that read it at the same time get one list: each may make
        one, and dict.setdefault, which is atomic, picks it. So there is no lock for a fork to
        leave held.
        """
        made = self.made.get("list")
        if made is None:
            from .dem import ErrorMechanism
            with _gc_paused():
                made = _backend._native().model_mechanisms(
                    ErrorMechanism, self.probability, self.first, self.offset, self.target, self.coefficient,
                    self.source_first, self.source_rows, self.names, None)
            made = self.made.setdefault("list", made)
        if fields.get("mechanisms") is self:
            fields["mechanisms"] = made
        return made

    def ranges(self) -> tuple:
        """The largest target, and the smallest and largest coefficient (-1, 0 and 0 without entries)."""
        found = self._ranges
        if found is None:
            if len(self.target):
                found = int(self.target.max()), int(self.coefficient.min()), int(self.coefficient.max())
            else:
                found = -1, 0, 0
            self._ranges = found
        return found
