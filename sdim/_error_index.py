"""
`sdim._explain.explain_errors` on the circuit object of the extension (native/error-explanations.md).

The errors and their locations stay in arrays of the extension.  `ExplainedErrors` makes the objects of
an error when somebody reads it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ._circuit_core import held_of
from ._core_errors import FoldedErrorModel, _table_rows
from ._model_store import ModelStore as _ModelStore
from ._pauli import Pauli

__all__ = ["ExplainedErrors", "explain"]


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
    held = held_of(circuit)
    if held is None:
        return None
    objects = held.objects
    if objects:
        # A gate whose table has no rows is a gate without responses, which `sdim._explain` refuses.
        read = _table_rows(held.core, objects, held.core.dimension)
        if read is None or not all(rows for _, _, rows in read[0]):
            return None
    folded = FoldedErrorModel.from_core(held.core, objects)
    if folded is None:
        return None
    kinds = _table_kinds(held.core, objects, folded.dimension) if objects else []
    return None if kinds is None else (folded, kinds)


class ExplainedErrors(Sequence):
    """The `ExplainedError` objects of a call, made when they are first read.  It equals a list of them."""

    def __init__(self, native, dimension: int, qudit_coordinates: dict, detector_coordinates: list):
        self._native, self._dimension = native, dimension
        self._qudits, self._detectors = qudit_coordinates, detector_coordinates
        self._made: dict = {}
        self._length = len(native)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._length))]
        index = range(self._length)[index]
        made = self._made.get(index)
        return self._made.setdefault(index, self._error(index)) if made is None else made

    def __eq__(self, other):
        if not isinstance(other, (list, ExplainedErrors)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None

    def __repr__(self) -> str:
        return repr(list(self))

    def _error(self, index: int):
        from ._explain import ExplainedError, FaultLocation
        from .dem import _noise_source

        detectors, observables, rows = self._native.error(index)
        q, at_qudit, at_detector = self._dimension, self._qudits, self._detectors
        locations = []
        for instruction, tick, code, number, first, second, probability, powers, invisible, record, value in rows:
            qudits = (first,) if second < 0 else (first, second)
            source = _noise_source(code, "dfp"[code] if code < 3 else "", number, first, second)
            locations.append(FaultLocation(
                instruction, tick, source, qudits, _pauli(qudits, powers, q), [_pauli(qudits, v, q) for v in invisible],
                record, probability, value, tuple([tuple(at_qudit.get(a, ())) for a in qudits])))
        coordinates = {t: tuple(at_detector[t]) for t in sorted(detectors)
                       if t < len(at_detector) and at_detector[t]} if at_detector else {}
        return ExplainedError(detectors, observables, locations, coordinates)


def _pauli(qudits: tuple, powers: tuple, q: int) -> Pauli:
    pauli = object.__new__(Pauli)
    pauli.dimension, pauli.phase = q, 0
    factors = [(qudit, powers[2 * j:2 * j + 2]) for j, qudit in enumerate(qudits)]
    if len(factors) == 2 and factors[0][0] > factors[1][0]:
        factors.reverse()
    pauli.factors = {qudit: pair for qudit, pair in factors if pair != (0, 0)}
    return pauli


def _generators(model) -> tuple:
    """(offset, target, coefficient) of the generators of a model, those of generator g from offset[g] on."""
    held = model.__dict__.get("mechanisms")
    if type(held) is _ModelStore:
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
    raise included.  `errors` is None, a DetectorErrorModel or a list.
    """
    from .dem import DetectorErrorModel

    if type(circuit.num_qudits) is not int:
        return None
    found = error_walk(circuit)
    if found is None:
        return None
    folded, kinds = found
    index = folded._walk.error_index(kinds)
    distinct = errors is None
    if distinct:
        errors = folded.unroll()
        if errors is None:
            return None
    if isinstance(errors, DetectorErrorModel):
        native = index.explain_generators(*_generators(errors), one_location, distinct)
    else:
        native = index.explain(errors, one_location)
    if native is None:
        return None
    if info is None:
        return ExplainedErrors(native, folded.dimension, {}, [])
    return ExplainedErrors(native, folded.dimension, dict(info.qubit_coords), list(info.detector_coords))
