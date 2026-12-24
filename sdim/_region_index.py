"""
`sdim._regions.detecting_regions` on the circuit object of the extension (native/regions.md).

The extension keeps what an X and a Z at each TICK flip, with alike rounds of a loop once.  `FoldedRegions` makes the
Paulis of a target when somebody reads it.
"""

from __future__ import annotations

from functools import partial

from ._circuit_core import readable_core
from ._core_errors import _text_terms
from ._pauli import Pauli
from ._regions import Regions, _wanted

__all__ = ["FoldedRegions", "regions"]


class FoldedRegions(Regions):
    """{target: {tick: Pauli}} of `detecting_regions`, read only, held by the extension."""

    def __init__(self, native, wanted, num_detectors: int, ticks: set | None):
        self._native, self._wanted, self._num_detectors, self._ticks = native, wanted, num_detectors, ticks
        self._maker, self._made = native.maker(Pauli), {}
        self._numbers = wanted if type(wanted) is range else set(wanted)

    def _number(self, target) -> int:
        """The number of a target such as "D3", or a KeyError."""
        if type(target) is str and target[1:].isdecimal():
            number = int(target[1:]) + (self._num_detectors if target[0] == "L" else 0)
            if number in self._numbers and target == self._name(number):
                return number
        raise KeyError(target)

    def _name(self, number: int) -> str:
        return f"D{number}" if number < self._num_detectors else f"L{number - self._num_detectors}"

    def __getitem__(self, target: str) -> dict:
        made = self._made.get(target)
        if made is None:
            made = self._maker.region(self._number(target), self._ticks)
            # Threads that read a target at the same time get the same dict.
            made = self._made.setdefault(target, made)
        return made

    def __contains__(self, target) -> bool:
        try:
            self._number(target)
        except KeyError:
            return False
        return True

    def __iter__(self):
        return map(self._name, self._wanted)

    def __len__(self) -> int:
        return len(self._wanted)


def regions(circuit, targets, ticks: list | None, drop_random: bool) -> FoldedRegions | None:
    """
    The regions, or None for a circuit that Python has to take, one that raises an error included.  `targets` and `ticks` are
    None or lists.
    """
    if type(circuit.num_qudits) is not int or ticks is not None and any(type(t) is not int for t in ticks):
        return None
    held = readable_core(circuit)
    if held is None:
        return None
    core, objects = held
    _, _, _, num_detectors, num_observables = core.totals()
    total = num_detectors + num_observables
    try:
        wanted = range(total) if targets is None else _wanted(targets, num_detectors, num_observables)
    except ValueError:
        return None
    chosen = None if len(wanted) == total else wanted
    whole = chosen is not None and len(chosen) >= num_detectors and (not num_detectors or chosen[num_detectors - 1] == num_detectors - 1)
    native = core.regions(objects, partial(_text_terms, core.dimension), chosen, whole, drop_random)
    return None if native is None else FoldedRegions(native, wanted, num_detectors, None if ticks is None else set(ticks))
