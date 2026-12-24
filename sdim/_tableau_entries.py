"""
Single entries and signs of a CliffordTableau, and tableaus and simulator states from state vectors.

Names that Stim's Tableau has mean the same here.  A qubit's Pauli is Stim's code 0, 1, 2 or 3 for I, X, Y and Z,
and at odd q a qudit's Pauli is its label (x, z), as in sdim._pauli_items.
"""

from __future__ import annotations

import numpy as np

from . import _backend
from ._pauli_string import PauliString, check_dimension, dot

_CODE = (0, 3, 1, 2)        # by 2 x + z
_SIGNS = tuple(np.complex128(value) for value in (1, 1j, -1, -1j))


def _ones(words) -> int:
    """The number of bits that are set."""
    return int.from_bytes(words.tobytes(), "little").bit_count()


_sign_of_row = getattr(_backend._native(), "pauli_sign_of_row", None)


def _odd_sign(x, z, phase, q: int):
    """PauliString.sign of one string at odd q: w to the exponent in front of the Weyl operator."""
    return np.exp(2j * np.pi * ((phase - dot(x, z, q) * ((q + 1) // 2)) % q) / q)


def _sign(x, z, phase: int):
    """The sign in front of the letters of i^phase X^x Z^z, x and z as rows of bits."""
    return _SIGNS[(phase - _ones(x & z)) & 3]


class TableauEntries:
    """A base of CliffordTableau.  It holds nothing."""

    def _entry(self, part: int, kind: int, qudit: int, image: int) -> int:
        """x (part 0) or z (part 1) on `qudit` of U X_image U^dagger (kind 0) or U Z_image U^dagger (kind 1)."""
        n, q = self.num_qudits, self.dimension
        if q == 2 and self._block is not None:
            rows, row = self._block[0][part], kind * n + image
        else:
            rows, row = self._strings()[kind]._as_words()[part], image
        if q == 2:
            return int(rows[row, qudit >> 6]) >> (qudit & 63) & 1
        return int(rows[row, qudit])

    def _inverse_pauli(self, input_index, output_index, has_x, has_z):
        i, o = (range(self.num_qudits)[k] for k in (input_index, output_index))
        q = self.dimension
        # The inverse of a symplectic matrix [[a, b], [c, d]] is [[d^T, -b^T], [-c^T, a^T]].
        x = z = 0
        if has_x:       # of U^dagger X_i U
            x, z = self._entry(1, 1, i, o), -self._entry(1, 0, i, o)
        if has_z:       # of U^dagger Z_i U
            x, z = x - self._entry(0, 1, i, o), z + self._entry(0, 0, i, o)
        x, z = x % q, z % q
        return _CODE[2 * x + z] if q == 2 else (x, z)

    def inverse_x_output_pauli(self, input_index: int, output_index: int):
        """The Pauli on qudit output_index of U^dagger X_input_index U, without the rest of the inverse."""
        return self._inverse_pauli(input_index, output_index, True, False)

    def inverse_y_output_pauli(self, input_index: int, output_index: int):
        """The same for Y."""
        return self._inverse_pauli(input_index, output_index, True, True)

    def inverse_z_output_pauli(self, input_index: int, output_index: int):
        """The same for Z."""
        return self._inverse_pauli(input_index, output_index, False, True)

    def _qubit_image(self, kind: int, k: int):
        """(x, z, phase) of U X_k U^dagger (kind 0) or U Z_k U^dagger (kind 1) at q = 2, x and z as rows of bits."""
        n = self.num_qudits
        if not -n <= k < n:
            raise IndexError(f"qudit {k} is not one of {n}.")
        k = int(k) % n
        if self._block is not None:
            bits, phases = self._block
            row = kind * n + k
            return bits[0, row], bits[1, row], int(phases[row])
        strings = self._images[kind]
        x, z = strings._as_words()
        return x[k], z[k], int(strings.phase[k])

    def _row_of_images(self, kind: int, k: int):
        """(x, z, phase) of U X_k U^dagger (kind 0) or U Z_k U^dagger (kind 1), for an int k in range."""
        strings = self._strings()[kind]
        return strings.x[k], strings.z[k], strings.phase[k]

    def x_sign(self, k: int):
        """The sign of x_output(k), PauliString.sign: at q = 2 it is 1 or -1, as in Stim."""
        q = self.dimension
        if q != 2:
            if type(k) is not int or not -self.num_qudits <= k < self.num_qudits:
                return self.x_output(k).sign
            x, z, phase = self._row_of_images(0, k)
            return _odd_sign(x, z, phase, q)
        block, n = self._block, self.num_qudits
        if block is not None and _sign_of_row is not None and -n <= k < n:
            return _SIGNS[_sign_of_row(*block, k % n)]
        return _sign(*self._qubit_image(0, k))

    def z_sign(self, k: int):
        q = self.dimension
        if q != 2:
            if type(k) is not int or not -self.num_qudits <= k < self.num_qudits:
                return self.z_output(k).sign
            x, z, phase = self._row_of_images(1, k)
            return _odd_sign(x, z, phase, q)
        block, n = self._block, self.num_qudits
        if block is not None and _sign_of_row is not None and -n <= k < n:
            return _SIGNS[_sign_of_row(*block, n + k % n)]
        return _sign(*self._qubit_image(1, k))

    def y_sign(self, k: int):
        q = self.dimension
        # Y = W(1, 1) is zeta^offset X Z.
        if q != 2:
            if type(k) is not int or not -self.num_qudits <= k < self.num_qudits:
                return (self.x_output(k) * self.z_output(k)).times_phase((q + 1) // 2).sign
            x, z, phase = self._row_of_images(0, k)
            u, v, second = self._row_of_images(1, k)
            # The product of the two images, and then times_phase.
            phase = (phase + second + dot(z, u, q) + (q + 1) // 2) % q
            return _odd_sign((x + u) % q, (z + v) % q, phase, q)
        x, z, phase = self._qubit_image(0, k)
        u, v, second = self._qubit_image(1, k)
        return _SIGNS[(phase + second + 2 * _ones(z & u) + 1 - _ones((x ^ u) & (z ^ v))) & 3]

    def __iadd__(self, other):
        """The direct sum in place: the qudits of `other` are added after those of self."""
        made = self.__add__(other)
        if made is NotImplemented:
            return made
        self._set(*made._strings())
        return self

    @classmethod
    def from_state_vector(cls, state_vector, *, dimension: int = 2, endian: str):
        """
        A tableau U with U|0...0> the state, up to a global phase.  Which of them is not fixed.

        Args:
            state_vector (array-like): q^n amplitudes.  Their common factor does not matter.
            dimension (int): q.
            endian (str): "little" has qudit 0 as the least significant digit of the index, "big" as the most.

        Raises:
            ValueError: If it is not a stabilizer state.
        """
        return cls.from_stabilizers(_stabilizers_of(state_vector, check_dimension(dimension), endian))


def _stabilizers_of(state_vector, q, endian) -> PauliString:
    """n independent stabilizers of a state vector."""
    if endian not in ("big", "little"):
        raise ValueError("endian must be 'big' or 'little'.")
    psi = np.asarray(state_vector, dtype=complex)
    n = 0
    while q ** n < psi.size:
        n += 1
    refusal = ValueError(f"the vector is not a stabilizer state of qudits of dimension {q}.")
    if psi.ndim != 1 or q ** n != psi.size:
        raise ValueError(f"a state vector has a length that is a power of {q}, not shape {psi.shape}.")
    order = 4 if q == 2 else q
    tolerance = min(1e-4, 1 / order)
    size = np.abs(psi)
    largest = size.max()
    if not (largest > 0 and np.isfinite(largest)):
        raise refusal
    support = np.flatnonzero(size > largest / 2)
    if (np.abs(size[support] / largest - 1) > tolerance).any() or (size > tolerance * largest).sum() != len(support):
        raise refusal

    # The support must be x0 + V for a subspace V.  basis: the rows of V in reduced echelon form.
    strides = q ** np.arange(n, dtype=np.int64)[::-1 if endian == "big" else 1]
    digits = support[:, None] // strides % q
    x0 = digits[0]
    rest = (digits - x0) % q
    pivots, basis = [], np.zeros((0, n), dtype=np.int64)
    for column in range(n):
        rows = np.flatnonzero(rest[:, column])
        if not len(rows):
            continue
        row = rest[rows[0]] * pow(int(rest[rows[0], column]), -1, q) % q
        rest = (rest - rest[:, column:column + 1] * row) % q
        basis = np.concatenate([(basis - basis[:, column:column + 1] * row) % q, row[None]])
        pivots.append(column)
    k = len(pivots)
    if len(support) != q ** k:
        raise refusal

    def powers(ratios):
        found = np.rint(np.angle(ratios) * order / (2 * np.pi)).astype(np.int64) % order
        if (np.abs(ratios - np.exp(2j * np.pi * found / order)) > tolerance).any():
            raise refusal
        return found

    x, z = np.zeros((2, n, n), dtype=np.int64)
    phase = np.zeros(n, dtype=np.int64)
    # Z^w for the w with w . v = 0 on V, with the phase that the offset x0 asks for.
    free = np.setdiff1d(np.arange(n), pivots)
    z[np.arange(n - k), free] = 1
    z[:n - k, pivots] = -basis[:, free].T % q
    phase[:n - k] = -(z[:n - k] * x0 % q).sum(axis=1) % q * (order // q)
    # For each v of the basis zeta^p X^v Z^u, so that psi(y + v) = zeta^p w^(u . y) psi(y).
    values = psi[support]
    for at, v in enumerate(basis, n - k):
        moved = psi[((digits + v) % q) @ strides]
        ratios = moved / values
        x[at] = v
        # u on the pivots, from the points x0 + basis vector.
        near = ((x0 + basis) % q) @ strides
        turned = ((x0 + basis + v) % q) @ strides
        step = powers(psi[turned] / psi[near] / ratios[0]) // (order // q) if k else np.zeros(0, dtype=np.int64)
        z[at, pivots] = step
        linear = (digits @ z[at]) % q * (order // q)
        found = powers(ratios * np.exp(-2j * np.pi * linear / order))
        if (found != found[0]).any():
            raise refusal
        phase[at] = found[0]
    return PauliString(x, z, q, phase)


def set_state_from_state_vector(state, state_vector, *, endian: str) -> None:
    """
    Puts a stabilizer state vector into an ExtendedTableau, as Stim's TableauSimulator method of this name does:
    the number of qudits becomes that of the vector.

    Args:
        state (ExtendedTableau): Changed in place, and left as it is on an error.
        state_vector, endian: As for CliffordTableau.from_state_vector.  The dimension is that of the state.
    """
    from ._clifford_tableau import CliffordTableau

    made = CliffordTableau.from_state_vector(state_vector, dimension=state.dimension, endian=endian)
    new = made.to_state()
    state.num_qudits = new.num_qudits
    for name in ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector"):
        setattr(state, name, getattr(new, name))
