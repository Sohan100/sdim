"""
The error model of a circuit object (native/core-error-model.md), for tests and timings. Nothing in the library uses it yet.
"""
from __future__ import annotations

from functools import partial

from .dem import _CLASS_NAME_LIST, _LINEAR_SOURCE, DetectorErrorModel, _linear_terms, _ModelStore, _padded_labels
from .gatedata import _is_prime_dimension


def _text_terms(q: int, params):
    """
    (records needed, ((lookback, coefficient), ...)) of a detector's text that is a sum of records counted from its place,
    as `sdim.dem` reads it, or None. The object has no words for such a text where a record that it names cancels mod q.
    """
    expr = params.get("expr") if type(params) is dict else None
    if type(expr) is not str or _LINEAR_SOURCE.fullmatch(expr) is None:
        return None
    terms = _linear_terms(expr, q)
    if terms is None or not terms[1]:
        return None
    needed, _, records, coefficients = terms
    return needed, tuple((record - needed, coefficient) for record, coefficient in zip(records, coefficients))


def error_model(core, objects=(), merge: bool = True) -> DetectorErrorModel | None:
    """
    The model that `DetectorErrorModel.from_circuit(circuit, merge)` gives, made from the circuit object.

    Args:
        core: A circuit object with all its loops closed.
        objects (list): The params that the object's rows don't hold, `HeldCircuit.objects`.
        merge (bool): As for `from_circuit`.

    Returns:
        DetectorErrorModel: The model, or None for a circuit that `from_circuit` has to read: a dimension that isn't prime, a
            gate or a noise table that the walk doesn't know, and everything that `from_circuit` raises for.
    """
    q = core.dimension
    if not _is_prime_dimension(q):
        return None
    out = core.error_model(list(objects), _CLASS_NAME_LIST, partial(_text_terms, q), merge)
    if out is None:
        return None
    detectors, observables, detector_labels, observable_labels, columns = out
    model = object.__new__(DetectorErrorModel)
    model.dimension = q
    model.mechanisms = _ModelStore.built(*columns)
    model.num_detectors, model.num_observables = detectors, observables
    model.detector_labels = _padded_labels(detector_labels, detectors)
    model.observable_labels = _padded_labels(observable_labels, observables)
    model.approximate = False
    return model
