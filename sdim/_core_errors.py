"""
The error model of a circuit object (native/core-error-model.md), for tests and timings. Nothing in the library uses it yet.
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace

from .dem import (_CLASS_NAME_LIST, _LINEAR_SOURCE, _N1, _N1_TABLE, _N2, _N2_TABLE, _PROBE_COUNT, _PROBE_KIND_FLAT,
                  _PROBE_QUDIT_FLAT, DetectorErrorModel, _Compiled, _linear_terms, _ModelStore, _noise_rows, _padded_labels)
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


def _table_rows(core, objects, q: int):
    """
    The rows of `sdim.dem._noise_rows` for the noise gates with a table, read in one call so that equal tables are one
    PauliTable: ((slot, qudits, [(code, prob, pi, index of the table or -1)]) for each kind, the tables), or None where a
    table is not valid.
    """
    kinds = sorted(set(core.tables()))
    if not kinds:
        return [], []
    gates = [(SimpleNamespace(params=objects[slot], gate_id=_N1 if qudits == 1 else _N2, qudit_index=0,
                              target_index=1 if qudits == 2 else None), 0) for slot, qudits in kinds]
    try:
        _, _, _, _, _, codes, probs, pis, tables, gate_rows = _noise_rows(gates, q, 2)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None
    rows, found = [(slot, qudits, []) for slot, qudits in kinds], []
    for code, prob, pi, table, gate in zip(codes, probs, pis, tables, gate_rows):
        index = -1
        if table is not None:
            index = next((i for i, known in enumerate(found) if known is table), len(found))
            if index == len(found):
                found.append(table)
        rows[gate][2].append((code, float(prob), float(pi), index))
    return rows, found


def error_model(core, objects=(), merge: bool = True, fold: bool = True, stats: dict | None = None) -> DetectorErrorModel | None:
    """
    The model that `DetectorErrorModel.from_circuit(circuit, merge)` gives, made from the circuit object.

    Args:
        core: A circuit object with all its loops closed.
        objects (list): The params that the object's rows don't hold, `HeldCircuit.objects`.
        merge (bool): As for `from_circuit`.
        fold (bool): Walk alike rounds of a loop once. False walks every round; the model is the same.
        stats (dict): Gets "walked", the number of noise gates that the walk went to.

    Returns:
        DetectorErrorModel: The model, or None for a circuit that `from_circuit` has to read: a dimension that isn't prime, a
            gate or a noise table that the walk doesn't know, and everything that `from_circuit` raises for.
    """
    q = core.dimension
    if not _is_prime_dimension(q):
        return None
    objects = list(objects)
    read = _table_rows(core, objects, q)
    if read is None:
        return None
    table_rows, tables = read
    out = core.error_model(objects, _CLASS_NAME_LIST, partial(_text_terms, q), table_rows, _PROBE_COUNT,
                           _PROBE_QUDIT_FLAT, _PROBE_KIND_FLAT, merge, fold)
    if out is None:
        return None
    detectors, observables, detector_labels, observable_labels, columns, any_table, walked = out
    if stats is not None:
        stats["walked"] = walked
    model = object.__new__(DetectorErrorModel)
    model.dimension = q
    if any_table:
        ir, codes, q0, q1, prob, pi, table_of, *responses = columns
        codes = codes.tolist()
        compiled = _Compiled(q, detectors, observables, detector_labels, observable_labels, ir.tolist(),
                             [_N2 if code == 3 or code == _N2_TABLE or code > 8 else _N1 for code in codes], codes,
                             [{0: "d", 1: "f", 2: "p"}.get(code, "") for code in codes], q0.tolist(), q1.tolist(),
                             prob.tolist(), pi.tolist(), [None if i < 0 else tables[i] for i in table_of.tolist()],
                             *responses)
        model.mechanisms = compiled.mechanisms(merge, True)
    else:
        model.mechanisms = _ModelStore.built(*columns)
    model.num_detectors, model.num_observables = detectors, observables
    model.detector_labels = _padded_labels(detector_labels, detectors)
    model.observable_labels = _padded_labels(observable_labels, observables)
    model.approximate = False
    return model
