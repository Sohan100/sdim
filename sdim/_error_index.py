"""
`sdim._explain.explain_errors` on the circuit object of the extension (native/error-explanations.md).

The errors and their locations stay in arrays of the extension.  `ExplainedErrors` makes the objects of
an error when somebody reads it.
"""

from __future__ import annotations

import gc

from collections.abc import Sequence

import numpy as np

from ._circuit_core import readable_core
from ._core_errors import FoldedErrorModel, _table_rows
from ._model_store import ModelStore as _ModelStore
from ._gc import while_paused
from ._pauli import Pauli
from .dem import _CLASS_NAME_LIST, DetectorErrorModel

__all__ = ["ExplainedErrors", "explain"]

_BATCH = 128       # errors whose objects are made in one call


def _table_kinds(core, objects, q: int):
    """
    What `sdim._explain._gates` reads of each noise gate with a table, as error_index of error_explain.cpp takes it, or
    None for a table that has to stay in Python.
    """
    out = []
    for slot, qudits in sorted(set(core.tables())):
        params, width = objects[slot], 2 * qudits
        table = params.get("pauli_probs")
        if table:
            if any("*" in key for key in table):
                patterns = {tuple(v != 0 for v in key) for key in table}
                masks = [sum(1 << j for j, v in enumerate(p) if v) for p in patterns if len(p) == width]
                out.append((2 * slot + qudits - 1, True, masks))
                continue
            rows = [list(key) for key in table]
        elif qudits == 2 and params.get("prob_dist") is not None:
            rows = [[i // q ** 3 % q, i // q ** 2 % q, i // q % q, i % q]
                    for i, p in enumerate(params["prob_dist"]) if p and i]
        else:
            continue
        if any(len(row) != width or any(type(v) is not int or not 0 <= v < q for v in row) for row in rows):
            return None
        out.append((2 * slot + qudits - 1, False, [v for row in rows for v in row]))
    return out


def error_walk(circuit):
    """The FoldedErrorModel of a circuit and its tables for the extension, or None if Python has to take the circuit."""
    held = readable_core(circuit)
    if held is None:
        return None
    core, objects = held
    if objects:
        # A gate whose table has no rows is a gate without responses, which `sdim._explain` refuses.
        read = _table_rows(core, objects, core.dimension)
        if read is None or not all(rows for _, _, rows in read[0]):
            return None
    folded = FoldedErrorModel.from_core(core, objects)
    if folded is None:
        return None
    kinds = _table_kinds(core, objects, folded.dimension) if objects else []
    return None if kinds is None else (folded, kinds)


class ExplainedErrors(Sequence):
    """The `ExplainedError` objects of a call, made when they are first read.  It equals a list of them."""

    def __init__(self, native, info: tuple | None = None):
        self._native, self._info = native, info     # (coordinates by qudit, coordinates by detector, number of detectors)
        self._made: dict = {}
        self._length = len(native)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index):
        if isinstance(index, slice):
            chosen = range(self._length)[index]
            return list(self._from(chosen.start, chosen.stop)) if chosen.step == 1 else [self[i] for i in chosen]
        index = range(self._length)[index]
        made = self._made.get(index)
        return self._read(self._maker(), index, index + 1)[0] if made is None else made

    def __iter__(self):
        return self._from(0, self._length)

    def _from(self, first: int, end: int):
        maker = None
        while first < end:
            stop = min(first + _BATCH, end)
            known = [self._made.get(i) for i in range(first, stop)]
            if None in known:
                maker = maker or self._maker()
                known = self._read(maker, first, stop)
                if stop - first == _BATCH and gc.isenabled():
                    # The young objects are cheap to look through while they are in the cache of the CPU.
                    gc.collect(1)
            yield from known
            first = stop

    def __eq__(self, other):
        if not isinstance(other, (list, ExplainedErrors)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None

    def __repr__(self) -> str:
        return repr(list(self))

    def _maker(self):
        from ._explain import ExplainedError, FaultLocation

        return self._native.maker(ExplainedError, FaultLocation, Pauli, _CLASS_NAME_LIST)

    def _read(self, maker, first: int, end: int) -> list:
        """The objects first .. end - 1.  Threads that read one at the same time get the same object."""
        return while_paused(self._read_paused, maker, first, end)

    def _read_paused(self, maker, first: int, end: int) -> list:
        """The body of `_read`."""
        made = maker.objects(first, end)
        if self._info is not None:
            self._add_coordinates(made)
        keep = self._made.setdefault
        return [keep(i, error) for i, error in enumerate(made, first)]

    def _add_coordinates(self, errors: list) -> None:
        at_qudit, at_detector, boundary = self._info
        for error in errors:
            targets = sorted([*error.detectors, *(boundary + k for k in error.observables)])
            error.detector_coordinates = {t: tuple(at_detector[t]) for t in targets
                                          if t < len(at_detector) and at_detector[t]}
            for location in error.locations:
                location.qudit_coordinates = tuple([tuple(at_qudit.get(a, ())) for a in location.qudits])


def _generators(model) -> tuple:
    """(offset, target, coefficient) of the generators of a model, those of generator g from offset[g] on."""
    held = model.__dict__.get("mechanisms")
    if isinstance(held, _ModelStore):
        return held.offset, held.target, held.coefficient
    q = int(model.dimension)
    generators = [generator for mechanism in model.mechanisms for generator in mechanism.generators]
    offset = np.zeros(len(generators) + 1, np.int64)
    np.cumsum([len(generator) for generator in generators], out=offset[1:])
    return (offset, np.array([t for g in generators for t in g], np.int64),
            np.array([v % q for g in generators for v in g.values()], np.int64))


def explain(circuit, errors, one_location: bool, info):
    """
    `sdim._explain._explain` on the circuit object, or None for a circuit or errors that Python has to take, those that
    raise an error included.  `errors` is None, a DetectorErrorModel or a list.
    """
    if type(circuit.num_qudits) is not int:
        return None
    found = error_walk(circuit)
    if found is None:
        return None
    folded, kinds = found
    index = folded._walk.error_index(kinds)
    if index is None:
        return None
    distinct = errors is None
    if distinct:
        errors = folded._written(True)
        if errors is None:
            return None
    if isinstance(errors, DetectorErrorModel):
        native = index.explain_generators(*_generators(errors), one_location, distinct)
    else:
        native = index.explain(errors, one_location)
    if native is None:
        return None
    if info is None:
        return ExplainedErrors(native)
    return ExplainedErrors(native, (dict(info.qubit_coords), list(info.detector_coords), index.num_detectors))
