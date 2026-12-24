"""
Expectation values of Paulis in a stabilizer state, which stays as it is.

<P> is zero unless P commutes with all stabilizers.  Then P is a product of them times a phase, and <P> is that
phase.  A few Paulis take the rows of sdim._state_values, and many take the inverse of the tableau.
"""

from __future__ import annotations

import numpy as np

from ._clifford_tableau import CliffordTableau
from ._pauli_string import PauliString
from ._state_values import StateValues


def expectation_phases(state, observables: PauliString) -> np.ndarray:
    """
    The expectation values of one string or an array of them, as powers of zeta.

    Args:
        state (ExtendedTableau, CliffordTableau or StateValues): The state, or U for the state U|0...0>.  It does not
            change.  A StateValues saves the preparation of the state in each call.
        observables (PauliString): Of any shape.  They need not commute with each other.

    Returns:
        np.ndarray: int64, of the shape of observables.  k stands for zeta^k, with zeta = i at q = 2 and w at odd q,
            and -1 for the value 0.
    """
    return _phases(state, observables, observables._read())


def _phases(state, observables, v):
    """expectation_phases of the value v of observables."""
    kept, count = isinstance(state, StateValues), v.phase.size
    n, q = int(state.num_qudits), state.dimension
    # Up to about this many, the kept rows are faster than the inverse of the tableau.
    if count <= (8 * n if q == 2 else n if q < 32 else n // 4):
        return (state if kept else StateValues(state))._phases_of(observables, v)
    if kept:
        state = state.to_state()
    tableau = state if isinstance(state, CliffordTableau) else CliffordTableau.from_state(state)
    mine = PauliString._holding(v)
    mine._match(tableau.xs)
    q, shape = tableau.dimension, v.shape[:-1]
    rows = mine if len(shape) == 1 else PauliString(v.x.reshape(count, n), v.z.reshape(count, n), q,
                                                    v.phase.reshape(count))
    # U^dagger P U on |0...0>, for which only Z has a value.
    back = tableau.inverse()(rows)
    return np.where(back.x.any(axis=1), -1, back.phase).astype(np.int64).reshape(shape)


def expectation_values(state, observables: PauliString) -> np.ndarray:
    """
    The expectation values as complex128, or as -1, 0 and 1 in int64 if q = 2 and all observables are Hermitian.
    The arguments are those of expectation_phases.
    """
    v = observables._read()
    phases = _phases(state, observables, v)
    order = v.phase_order
    # The sign of the letters is i or -i for what is not Hermitian.
    if order == 4 and not (v.weyl_phase() & 1).any():
        return np.where(phases < 0, 0, 1 - phases)
    if order == 4:
        roots = np.array([1, 1j, -1, -1j])[phases]
    else:
        roots = np.exp(2j * np.pi * phases / order)
    return np.where(phases < 0, 0, roots)
