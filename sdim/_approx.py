"""
Equality up to small changes of the probabilities, and rounding them, as `stim.Circuit.approx_equals`,
`stim.DetectorErrorModel.approx_equals` and `stim.DetectorErrorModel.rounded` do.
"""

from __future__ import annotations

import dataclasses
import math
from numbers import Real

import numpy as np

from ._arrays import same_array
from .circuit import Circuit
from .dem import DetectorErrorModel, PauliTable

__all__ = ["approx_equals", "rounded"]


def _close(a, b, atol: float) -> bool:
    """Whether two parameters agree: numbers within atol, everything else exactly, containers by entry."""
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys()
                and all(_close(a[key], b[key], atol) for key in a))
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        return (isinstance(a, (list, tuple, np.ndarray)) and isinstance(b, (list, tuple, np.ndarray))
                and len(a) == len(b) and all(_close(u, v, atol) for u, v in zip(a, b)))
    if isinstance(a, Real) and isinstance(b, Real):
        return abs(a - b) <= atol
    return a == b


def _circuits(a: Circuit, b: Circuit, atol: float) -> bool:
    if (a.dimension, a.num_qudits) != (b.dimension, b.num_qudits):
        return False
    first, second = a.operations, b.operations
    return len(first) == len(second) and all(
        (u.gate_id, u.qudit_index, u.target_index) == (v.gate_id, v.qudit_index, v.target_index)
        and (u.params is v.params or _close(u.params or {}, v.params or {}, atol))
        for u, v in zip(first, second))


def _mechanisms(a, b, atol: float) -> bool:
    if not (_close(a.probability, b.probability, atol) and a.generators == b.generators):
        return False
    if a.table is None or b.table is None:
        return a.table is b.table
    return (a.table.num_coords == b.table.num_coords
            and same_array(a.table.coefficients, b.table.coefficients)
            and bool(np.all(np.abs(a.table.probabilities - b.table.probabilities) <= atol)))


def approx_equals(first, second, *, atol: float) -> bool:
    """
    Whether two circuits, or two detector error models, agree in everything but probabilities that
    differ by at most `atol`.  The order of instructions or mechanisms counts.

    The probability of a mechanism is the one it fires with, which for a mechanism of one generator
    is q / (q - 1) times the probability that something happens, so twice Stim's number at q = 2.

    Args:
        first (Circuit or DetectorErrorModel): One of them.
        second: The other; anything of another kind is unequal.
        atol (float): The largest difference of a numeric parameter or probability.
    """
    if not atol >= 0:
        raise ValueError("atol must not be negative")
    if isinstance(first, Circuit):
        return isinstance(second, Circuit) and _circuits(first, second, atol)
    if isinstance(first, DetectorErrorModel):
        return (isinstance(second, DetectorErrorModel)
                and (first.dimension, first.num_detectors, first.num_observables, first.approximate)
                == (second.dimension, second.num_detectors, second.num_observables, second.approximate)
                and len(first.mechanisms) == len(second.mechanisms)
                and all(_mechanisms(u, v, atol) for u, v in zip(first.mechanisms, second.mechanisms)))
    raise TypeError(f"approx_equals compares circuits or detector error models, not {type(first).__name__}")


def rounded(model: DetectorErrorModel, digits: int) -> DetectorErrorModel:
    """
    The model with each probability rounded to `digits` decimal places.  Mechanisms that round to 0
    stay.  A table mechanism gets rounded rows and their sum.

    Args:
        model (DetectorErrorModel): The model, which is left as it is.
        digits (int): Decimal places.

    Returns:
        DetectorErrorModel: A new model with the same mechanisms in the same order.
    """
    tables: dict = {}

    def make(mechanism):
        table = mechanism.table
        if table is None:
            return dataclasses.replace(mechanism, probability=round(float(mechanism.probability), digits))
        new = tables.get(id(table))
        if new is None:
            rows = np.array([round(float(p), digits) for p in table.probabilities.tolist()])
            new = tables[id(table)] = PauliTable(table.num_coords, table.coefficients, rows)
        return dataclasses.replace(mechanism, table=new, probability=math.fsum(new.probabilities.tolist()))

    return dataclasses.replace(model, mechanisms=[make(m) for m in model.mechanisms])
