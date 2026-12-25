"""
Probabilities of measurement outcomes in a stabilizer state, which stays as it is.

The outcome v of a Pauli P with an eigenvalue 1 is the eigenvalue w^v (at q = 2, v = 1 is the eigenvalue -1).
Its probability is 1, 0 or, if <P> = 0, 1 / q for each v, since no power of P except 1 is then a stabilizer.
"""

from __future__ import annotations

import numpy as np

from ._clifford_tableau import CliffordTableau, _check_order, postselect_observable
from ._expectation import expectation_phases
from ._pauli_string import PauliString
from ._state_values import StateValues


def _checked(observables, values):
    q, order = observables.dimension, observables.phase_order
    if order == 4 and (observables.weyl_phase & 1).any():
        _check_order(PauliString.stack(observables if observables.shape else [observables]),
                     lambda k: f"observable {k}")
    values = np.asarray(values)
    if values.dtype.kind not in "iub" or (values.size and (values.min() < 0 or values.max() >= q)):
        raise ValueError(f"outcomes are integers in [0, {q}).")
    return values.astype(np.int64)


def outcome_probabilities(state, observables: PauliString, values=0) -> np.ndarray:
    """
    For each string the probability that measuring it alone gives its value.

    Args:
        state: As for sdim._expectation.expectation_phases.
        observables (PauliString): One string or an array, each with an eigenvalue 1.
        values (array-like): Outcomes in [0, q), broadcast against the shape of observables.

    Returns:
        np.ndarray: float64, 0, 1 / q or 1.
    """
    observables = observables._now()        # both readings below are of one string
    values = _checked(observables, values)
    q = observables.dimension
    phases = expectation_phases(state, observables)
    unit = 2 if q == 2 else 1
    return np.where(phases < 0, 1 / q, (phases == values * unit).astype(float))


def joint_probability(state, observables: PauliString, values=0) -> float:
    """
    The probability that measuring the strings one after the other gives these values.  They need not commute.

    Args:
        state (ExtendedTableau or CliffordTableau): Not changed.
        observables (PauliString): An array with one axis, or one string.
        values (array-like): One outcome for each string, or one for all.
    """
    if isinstance(state, StateValues):
        raise TypeError("joint_probability takes an ExtendedTableau or a CliffordTableau.")
    observables = observables._now()
    values = _checked(observables, values)
    strings = observables if observables.shape else PauliString.stack([observables])
    if len(strings.shape) != 1:
        raise ValueError("joint_probability takes strings in one axis.")
    values = np.broadcast_to(values, strings.shape)
    copy = (state if isinstance(state, CliffordTableau) else CliffordTableau.from_state(state)).to_state()
    random = 0
    for k in range(strings.shape[0]):
        string, value = strings.row(k), int(values[k])
        deterministic = expectation_phases(copy, string) >= 0
        try:
            postselect_observable(copy, string, value)
        except ValueError:
            return 0.0
        random += not deterministic
    return float(strings.dimension) ** -random
