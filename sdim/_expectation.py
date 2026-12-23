"""
Expectation values of Paulis in a stabilizer state, which stays as it is.

<P> is zero unless P commutes with all stabilizers.  Then P is a product of them times a phase, and <P> is that
phase.  The powers of the stabilizers in this product are read off the destabilizers.
"""

from __future__ import annotations

import numpy as np

from ._clifford_tableau import CliffordTableau
from ._pauli_string import PauliString, matmul


def expectation_phases(state, observables: PauliString) -> np.ndarray:
    """
    The expectation values of one string or an array of them, as powers of zeta.

    Args:
        state (ExtendedTableau or CliffordTableau): The state, or U for the state U|0...0>.  It does not change.
        observables (PauliString): Of any shape.  They need not commute with each other.

    Returns:
        np.ndarray: int64, of the shape of observables.  k stands for zeta^k, with zeta = i at q = 2 and w at odd q,
            and -1 for the value 0.
    """
    tableau = state if isinstance(state, CliffordTableau) else CliffordTableau.from_state(state)
    observables._match(tableau.xs)
    q, n, shape = tableau.dimension, tableau.num_qudits, observables.shape
    count = observables.phase.size
    rows = observables if len(shape) == 1 else PauliString(
        observables.x.reshape(count, n), observables.z.reshape(count, n), q, observables.phase.reshape(count))
    if 4 * count > n:
        # U^dagger P U on |0...0>, for which only Z has a value.
        back = tableau.inverse()(rows)
        zero, phase = back.x.any(axis=1), back.phase
    else:
        # The same without the inverse.
        x, z, xs, zs = rows.x, rows.z, tableau.xs, tableau.zs
        zero = ((matmul(z, zs.x.T, q) - matmul(x, zs.z.T, q)) % q).any(axis=1)
        powers = (matmul(z, xs.x.T, q) - matmul(x, xs.z.T, q)) % q
        phase = (rows.phase - tableau(PauliString(0 * powers, powers, q)).phase) % rows.phase_order
    return np.where(zero, -1, phase).astype(np.int64).reshape(shape)


def expectation_values(state, observables: PauliString) -> np.ndarray:
    """
    The expectation values as complex128, or as -1, 0 and 1 in int64 if q = 2 and all observables are Hermitian.
    The arguments are those of expectation_phases.
    """
    phases = expectation_phases(state, observables)
    order = observables.phase_order
    if order == 4 and not (((observables.x & observables.z).sum(axis=-1) + observables.phase) % 2).any():
        return np.where(phases < 0, 0, 1 - phases)
    if order == 4:
        roots = np.array([1, 1j, -1, -1j])[phases]
    else:
        roots = np.exp(2j * np.pi * phases / order)
    return np.where(phases < 0, 0, roots)
