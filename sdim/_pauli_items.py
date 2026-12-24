"""
The operators of sdim._pauli_string.PauliString that read and set qudits, multiply by phases and read a matrix.

Names that Stim's PauliString has mean the same here.  At q = 2 a qubit's Pauli is Stim's code 0, 1, 2 or 3 for
I, X, Y and Z.  At odd q there are q^2 Paulis with no order of letters, so a qudit's Pauli is its label (x, z).

A phase is a complex number that is a power of zeta (zeta = i at q = 2 and w = exp(2 pi i / q) at odd q).  As in
Stim, a number of type int that is not negative means that many copies of the string instead.
"""

from __future__ import annotations

import cmath
import numbers

import numpy as np

# The attributes that hold a string, see sdim._pauli_string.  Anything else in its __dict__ is a subclass's own.
_OWN = ("dimension", "phase", "_ints", "_words", "_labels_shape", "_letters")
_CODE = np.array([0, 3, 1, 2], dtype=np.int64)          # by 2 x + z
_CODE_X, _CODE_Z = np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])
_LETTER_LABELS = {"I": (0, 0), "_": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}


def phase_exponent(value, order: int) -> int:
    """The k with value = exp(2 pi i k / order)."""
    value = complex(value)
    k = round(cmath.phase(value) / (2 * cmath.pi) * order) % order if cmath.isfinite(value) else 0
    if not abs(value - cmath.exp(2j * cmath.pi * k / order)) < 1e-12:
        raise ValueError(f"{value} is not a power of {'i' if order == 4 else f'exp(2 pi i / {order})'}.")
    return k


class PauliItems:
    """A base of PauliString.  It holds nothing."""

    # ----------------------------------------------------------------------------------------
    # One qudit and slices

    def _getitem_python(self, index):
        """The Pauli of one qudit (see the module), or a slice of the qudits as a string with no phase."""
        self._single("indexing by qudit")
        if isinstance(index, (bool, np.bool_)):
            raise TypeError(f"a qudit index is an int or a slice, not {index!r}.")
        x, z = self.x[index], self.z[index]
        if isinstance(index, slice):
            return self.weyl(x, z, self.dimension)
        if x.ndim:
            raise TypeError(f"a qudit index is an int or a slice, not {index!r}.")
        return int(_CODE[2 * x + z]) if self.dimension == 2 else (int(x), int(z))

    def _setitem_python(self, index, value):
        """
        Sets the Pauli of one qudit, or of a slice.  value is a letter of "I_XYZ", a label (x, z), at q = 2 a code,
        or for a slice a string of that many qudits, whose phase is ignored.  The sign in front of the letters, the
        weyl_phase, stays.  The string changes, so it must not be the key of a set or dict.
        """
        self._single("setting a qudit")
        if isinstance(index, (bool, np.bool_)):
            raise TypeError(f"a qudit index is an int or a slice, not {index!r}.")
        q = self.dimension
        if isinstance(index, (int, np.integer)) and not isinstance(value, PauliItems) and self._in_extension:
            label, n = _label(value, q), len(self)
            if not -n <= index < n:
                raise IndexError(f"qudit {index} is not one of {n}.")
            self._set_in_base(int(index), label)    # which takes a label of two ints
            return
        if q == 2 and isinstance(index, (int, np.integer)) and not isinstance(value, PauliItems):
            self._set_qubit(index, *_label(value, q))
            return
        x, z = self.x.copy(), self.z.copy()
        if isinstance(index, (int, np.integer)):
            if isinstance(value, PauliItems):
                raise ValueError("one qudit takes a Pauli, not a string.")
            a, b = _label(value, q)
            # Only this qudit's part of the phase changes, and Python's ints cannot overflow.
            half = 1 if q == 2 else (q + 1) // 2
            change = (a * b - int(x[index]) * int(z[index])) * half
            x[index], z[index] = a, b
            self._take(self._of(x, z, np.int64((int(self.phase) + change) % self.phase_order), q))
            return
        if not isinstance(index, slice):
            raise TypeError(f"a qudit index is an int or a slice, not {index!r}.")
        if isinstance(value, PauliItems):
            count = len(range(len(self))[index])
            if value.dimension != q or value.shape or len(value) != count:
                raise ValueError(f"the slice takes a string of {count} qudits of dimension {q}.")
            x[index], z[index] = value.x, value.z
        else:
            x[index], z[index] = _label(value, q)
        self._take(self.weyl(x, z, q, self.weyl_phase))

    def _set_qubit(self, index, a, b):
        """One qubit on the rows of bits.  The rows are copied, which other strings may share."""
        n = self._labels_shape[-1]
        if not -n <= index < n:
            raise IndexError(f"qudit {index} is not one of {n}.")
        word, bit = divmod(int(index) % n, 64)
        x, z = (row.copy() for row in self._as_words())
        was = (int(x[word]) >> bit & 1) & (int(z[word]) >> bit & 1)
        mask = np.uint64(1 << bit)
        for row, one in ((x, a), (z, b)):
            row[word] = row[word] | mask if one else row[word] & ~mask
            row.flags.writeable = False
        self._set_phase(int(self.phase) + (a & b) - was)
        self._ints, self._words = None, (x, z)

    def _set_phase(self, phase):
        """A new phase for this string.  The old array, which other strings may share, stays."""
        made = np.array(phase % self.phase_order, dtype=np.int64)
        self._thaw()
        made.flags.writeable = False
        self.__dict__["phase"], self._letters = made, None

    @classmethod
    def from_codes(cls, codes, dimension: int = 2, phase=0):
        """
        The string, or array of strings, with these Paulis: at q = 2 the codes 0 to 3 (shape (..., n)), at odd q
        the labels (shape (..., n, 2)).  phase is the weyl_phase.
        """
        codes = np.asarray(codes)
        if codes.size and codes.dtype.kind not in "iu":
            raise ValueError(f"codes must hold integers, not {codes.dtype}.")
        if dimension == 2:
            if codes.size and (codes.min() < 0 or codes.max() > 3):
                raise ValueError("a code is 0, 1, 2 or 3 for I, X, Y or Z.")
            codes = codes.astype(np.int64)
            x, z = _CODE_X[codes], _CODE_Z[codes]
        else:
            if codes.ndim < 2 or codes.shape[-1] != 2:
                raise ValueError(f"at dimension {dimension} the codes are labels of shape (..., n, 2), "
                                 f"not {codes.shape}.")
            x, z = codes[..., 0], codes[..., 1]
        return cls.weyl(x, z, dimension, phase)

    # ----------------------------------------------------------------------------------------
    # Phases, copies and the operators in place

    def _scaled(self, value):
        """self * value for a phase or a number of copies, NotImplemented for anything else."""
        if not isinstance(value, numbers.Complex):
            return NotImplemented
        order = self.phase_order
        if isinstance(value, (int, np.integer)) and value >= 0:
            copies = int(value)
            tiles = (*(1,) * len(self.shape), copies)
            phase = self.phase * (copies % order) % order
            return self._of(np.tile(self.x, tiles), np.tile(self.z, tiles), phase, self.dimension)
        return self.times_phase(phase_exponent(value, order))

    def __rmul__(self, value):
        return self._scaled(value)

    def __truediv__(self, value):
        """The string divided by a phase."""
        if not isinstance(value, numbers.Complex):
            return NotImplemented
        return self.times_phase(-phase_exponent(value, self.phase_order))

    def _take(self, other):
        other._thaw()
        self._thaw()
        self.__dict__.update((name, other.__dict__[name]) for name in _OWN)

    def _in_place(self, made):
        """
        A single string changes, as in Stim.  An array is not changed (the images of a tableau are such arrays):
        the name is bound to the new one.
        """
        if made is NotImplemented or self.shape or made.shape:
            return made
        self._take(made)
        return self

    def _imul_python(self, other):
        return self._in_place(self._mul_python(other))

    def __itruediv__(self, value):
        if self.shape or not isinstance(value, numbers.Complex):
            return self._in_place(self.__truediv__(value))
        self._set_phase(int(self.phase) - phase_exponent(value, self.phase_order))
        return self

    def __iadd__(self, other):
        return self._in_place(self.__add__(other))

    def extended_product(self, other):
        """(1, self * other), as in Stim 1.16: the product has the whole phase."""
        return 1 + 0j, self * other

    # ----------------------------------------------------------------------------------------
    # From a matrix

    @classmethod
    def from_unitary_matrix(cls, matrix, *, dimension: int = 2, endian: str = "little", unsigned: bool = False):
        """
        The string with this matrix, which may have up to 4096 rows.

        Args:
            matrix (array-like): q^n by q^n.
            dimension (int): q.
            endian (str): "little" has qudit 0 as the last tensor factor, "big" as the first.
            unsigned (bool): Accept any factor of absolute value 1, and return the string with weyl_phase 0.

        Raises:
            ValueError: If it is not the matrix of a Pauli string.
        """
        q = cls.identity(0, dimension).dimension        # checks q
        matrix = np.asarray(matrix, dtype=complex)
        size = len(matrix) if matrix.ndim == 2 else 0
        n = 0
        while q ** n < size:
            n += 1
        if endian not in ("big", "little"):
            raise ValueError("endian must be 'big' or 'little'.")
        refusal = ValueError(f"the matrix is not that of a Pauli string of dimension {q}.")
        if matrix.shape != (size, size) or q ** n != size:
            raise refusal
        if size > 4096:
            raise ValueError(f"a matrix of {size} rows is too large.")
        strides = q ** np.arange(n)[::-1 if endian == "big" else 1]
        row = int(np.argmax(np.abs(matrix[:, 0])))
        x = row // strides % q
        value = matrix[row, 0]
        if not abs(abs(value) - 1) < 1e-6:
            raise refusal
        # Column e_j has its entry at the row of x + e_j, and it is w^z_j times that of column 0.
        ratios = matrix[row + ((x + 1) % q - x) * strides, strides] / value
        z = np.rint(np.angle(ratios) * q / (2 * np.pi)).astype(np.int64) % q
        if unsigned:
            made = cls.weyl(x, z, q)
        else:
            order = 4 if q == 2 else q
            made = cls(x, z, q, int(np.rint(np.angle(value) * order / (2 * np.pi))) % order)
        expected = made.to_unitary_matrix(endian=endian)
        if unsigned:
            expected = expected * (value / expected[row, 0])
        if not np.allclose(matrix, expected, rtol=0, atol=1e-6):
            raise refusal
        return made


def _label(value, q):
    """(x, z) of a letter, a label or at q = 2 a code."""
    if isinstance(value, str):
        if value in _LETTER_LABELS:
            return _LETTER_LABELS[value]
    elif isinstance(value, (int, np.integer)):
        if q == 2 and 0 <= value <= 3:
            return int(_CODE_X[value]), int(_CODE_Z[value])
    else:
        pair = np.asarray(value)
        if pair.shape == (2,) and pair.dtype.kind in "iu":
            return int(pair[0]) % q, int(pair[1]) % q
    what = "a letter of I_XYZ, a label (x, z) or a code 0 to 3" if q == 2 else "a letter of I_XYZ or a label (x, z)"
    raise ValueError(f"a Pauli is {what}, not {value!r}.")
