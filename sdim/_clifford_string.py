"""
One Clifford operation for each of n qudits, at every prime q.

Names that Stim's CliffordString has mean the same here.  The operation on a qudit is a matrix [[a, b], [c, d]] of
SL(2, Z_q) and two phases r, s:

    U X U^dagger = w^r W(a, c)        U Z U^dagger = w^s W(b, d)

with W the Weyl operator of sdim._pauli_string (at q = 2 w = -1 and W(x, z) are the letters X, Y and Z).  A string
holds these six numbers, the "parts", in one of three forms:

    q = 2   six rows of bits (6, ceil(n / 64)), with zeros after bit n
    q = 3   one byte per qudit, a place among the 216 operations
    q > 3   int64 (6, n)

The products of the three forms are in native/src/clifford_string.cpp, and here in NumPy with the same values.
"""

from __future__ import annotations

import functools
import operator
import re

import numpy as np

from . import _backend
from ._clifford_tableau import CliffordTableau
from ._pauli_rows import _pack, _unpack
from ._pauli_string import PauliString, check_dimension
from .circuit import Circuit

# Stim's names of the operations on a qubit, in its order, with the images of X and Z.
_NAMES = {name: (x, z) for name, x, z in (entry.split() for entry in (
    "I +X +Z", "X +X -Z", "Y -X -Z", "Z -X +Z", "H_XY +Y -Z", "S +Y +Z", "S_DAG -Y +Z", "H_NXY -Y -Z", "H +Z +X",
    "SQRT_Y_DAG +Z -X", "H_NXZ -Z -X", "SQRT_Y -Z +X", "H_YZ -X +Y", "H_NYZ -X -Y", "SQRT_X +X -Y", "SQRT_X_DAG +X +Y",
    "C_XYZ +Y +X", "C_XYNZ +Y -X", "C_NXYZ -Y -X", "C_XNYZ -Y +X", "C_ZYX +Z +Y", "C_ZNYX +Z -Y", "C_NZYX -Z -Y",
    "C_ZYNX -Z +Y"))}
_LETTERS = {"X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
_OTHER_NAMES = {"H_XZ": "H", "SQRT_Z": "S", "SQRT_Z_DAG": "S_DAG", "P": "S", "P_INV": "S_DAG", "H_INV": "H",
                "X_INV": "X", "Z_INV": "Z"}
_GATES = ("X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV")
_SKIPPED = ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE")


@functools.lru_cache(maxsize=64)
def _named(q: int) -> dict:
    """The operations with a name as {name: (a, b, c, d, r, s)}."""
    if q == 2:
        return {name: (_LETTERS[x[1]][0], _LETTERS[z[1]][0], _LETTERS[x[1]][1], _LETTERS[z[1]][1],
                       int(x[0] == "-"), int(z[0] == "-")) for name, (x, z) in _NAMES.items()}
    made = {"I": (1, 0, 0, 1, 0, 0)}
    for name in _GATES:
        circuit = Circuit(1, q)
        circuit.add_gate(name, 0)
        made[name] = _part_of(CliffordTableau.from_circuit(circuit))
    return made


@functools.lru_cache(maxsize=1024)
def _operation(part: tuple, q: int):
    """The tableau on one qudit with these parts, to be copied."""
    a, b, c, d, r, s = part
    unit = 2 if q == 2 else 1
    return CliffordTableau._of(PauliString.weyl([[a]], [[c]], q, [r * unit]),
                               PauliString.weyl([[b]], [[d]], q, [s * unit]))


def _part_of(tableau) -> tuple:
    """(a, b, c, d, r, s) of a tableau on one qudit."""
    xs, zs = tableau.xs, tableau.zs
    unit = 2 if tableau.dimension == 2 else 1
    return (int(xs.x[0, 0]), int(zs.x[0, 0]), int(xs.z[0, 0]), int(zs.z[0, 0]), int(xs.weyl_phase[0]) // unit,
            int(zs.weyl_phase[0]) // unit)


# --------------------------------------------------------------------------------------------
# The group, on parts: int64 arrays with the rows a, b, c, d, r, s.


def _y_phase(a, b, c, d, q):
    """
    What conjugation adds to the phase of W(1, 1) beyond r + s: nothing at odd q, where Weyl operators go to Weyl
    operators with phases that are linear in the labels.  At q = 2 it is the sign from i X Z.
    """
    return (b | c) & ((a ^ d) ^ 1) if q == 2 else 0


def _image(part, x, z, q):
    """U W(x, z) U^dagger as (x', z', phase), for labels in [0, q) that broadcast with the part."""
    a, b, c, d, r, s = part
    phase = (r * x % q + s * z % q) % q
    if q == 2:
        phase = phase ^ (x & z & _y_phase(a, b, c, d, q))
    return (a * x % q + b * z % q) % q, (c * x % q + d * z % q) % q, phase


def _compose(first, second, q):
    """The parts of the operator product first * second."""
    a, b, c, d, r, s = second
    xa, xc, xr = _image(first, a, c, q)
    zb, zd, zr = _image(first, b, d, q)
    return np.stack(np.broadcast_arrays(xa, zb, xc, zd, (xr + r) % q, (zr + s) % q))


def _inverse(part, q):
    a, b, c, d = part[:4]
    none = np.zeros_like(a)
    back = np.stack([d, -b % q, -c % q, a, none, none])
    # part * back has the labels of I, so its phases are the ones that back must take away.
    both = _then(part, back, q) if q > 3 else _compose(part, back, q)
    back[4:] = -both[4:] % q
    return back


def _inverses_mod(values, q):
    """1 / v mod q for nonzero v, by Fermat."""
    made, power, exponent = np.ones_like(values), values, q - 2
    while exponent:
        if exponent & 1:
            made = made * power % q
        power, exponent = power * power % q, exponent >> 1
    return made


def _random_parts(n, q, rng):
    """n uniform parts: a uniform nonzero first column, and a uniform one of the q second columns with det 1."""
    a, c = np.divmod(rng.integers(1, q * q, size=n), q)
    free = rng.integers(q, size=n)
    nonzero = a != 0
    b = np.where(nonzero, free, -_inverses_mod(np.where(c != 0, c, 1), q) % q)
    d = np.where(nonzero, (1 + b * c % q) % q * _inverses_mod(np.where(nonzero, a, 1), q) % q, free)
    r, s = rng.integers(q, size=(2, n))
    return np.stack([a, b, c, d, r, s])


def _numbers(parts, q):
    """One int per operation, different for different ones, for q <= 3 below q^6."""
    made = parts[5]
    for row in parts[4::-1]:
        made = made * q + row
    return made


@functools.lru_cache(maxsize=1)
def _codes3():
    """q = 3: (parts of the 216 codes, code of each number, the table of products, the inverses)."""
    q = 3
    every = np.indices((q,) * 6, dtype=np.int64).reshape(6, -1)[::-1]
    a, b, c, d = every[:4]
    parts = every[:, (a * d - b * c) % q == 1]
    code = np.zeros(q ** 6, dtype=np.uint8)
    code[_numbers(parts, q)] = np.arange(parts.shape[1])
    products = code[_numbers(_compose(parts[:, :, None], parts[:, None, :], q), q)].reshape(-1)
    return parts, code, products, code[_numbers(_inverse(parts, q), q)]


@functools.lru_cache(maxsize=1)
def _qubit_parts():
    """The 24 operations on a qubit, uint8 (6, 24), in the order of _NAMES."""
    return np.array(list(_named(2).values()), dtype=np.uint8).T


def _identity(n, q):
    if q == 2:
        data = np.zeros((6, (n + 63) // 64), dtype=np.uint64)
        data[0] = data[3] = ~np.uint64(0)
        if n % 64:
            data[[0, 3], -1] = (1 << n % 64) - 1
        return data
    parts = np.zeros((6, n), dtype=np.int64)
    parts[0] = parts[3] = 1
    return _encode(parts, q)


def _encode(parts, q):
    """The form that a string holds, from parts (6, n)."""
    if q == 2:
        data = np.empty((6, (parts.shape[1] + 63) // 64), dtype=np.uint64)
        _pack(parts.astype(np.uint8), data)
        return data
    if q == 3:
        return _codes3()[1][_numbers(parts, q)]
    return np.ascontiguousarray(parts, dtype=np.int64)


def _decode(data, n, q):
    if q == 2:
        return _unpack(data, n).astype(np.int64)
    if q == 3:
        return _codes3()[0][:, data]
    return data


def _then(first, second, q):
    """The data of the operator product first * second, of strings of one length."""
    module = _backend._native()
    if q == 2:
        if module is not None:
            out = np.empty_like(first)
            module.clifford_then_qubits(first, second, out)
            return out
        a, b, c, d, r, s = first
        e, h, i, j, t, u = second
        y = (b | c) & ~(a ^ d)
        return np.stack([(a & e) ^ (b & i), (a & h) ^ (b & j), (c & e) ^ (d & i), (c & h) ^ (d & j),
                         t ^ (r & e) ^ (s & i) ^ (y & e & i), u ^ (r & h) ^ (s & j) ^ (y & h & j)])
    if q == 3:
        table = _codes3()[2]
        if module is None:
            return table[first.astype(np.intp) * 216 + second]
        out = np.empty_like(first)
        module.clifford_then_codes(first, second, table, out)
        return out
    if module is None:
        return _compose(first, second, q)
    out = np.empty_like(first)
    module.clifford_then_mod(first, second, q, out)
    return out


class _PlainCore:
    """What the extension's CliffordCore does, for the way without it."""

    def __len__(self) -> int:
        return self._n

    def __mul__(self, other):
        return self._mul_python(other)

    def __imul__(self, other):
        return self._imul_python(other)

    def __eq__(self, other):
        if not isinstance(other, CliffordString):
            return NotImplemented
        return (self.dimension == other.dimension and self._n == other._n
                and np.array_equal(self._data, other._data))

    def __setitem__(self, index, value) -> None:
        self._setitem_python(index, value)

    def copy(self):
        return self._of(self._data.copy(), self._n, self.dimension)

    def inverse(self):
        """The inverse of each operation."""
        return self._inverse_python()

    def __pow__(self, exponent):
        """The power of each operation, for negative exponents a power of its inverse."""
        return self._pow_python(exponent)

    def _part(self, k):
        """(a, b, c, d, r, s) of operation k, in range, at q != 3."""
        if self.dimension == 2:
            return [int(word) >> (k & 63) & 1 for word in self._data[:, k >> 6].tolist()]
        return self._data[:, k].tolist()

    def _state(self):
        return None

    def _forget(self):
        pass


# Chosen once: a string cannot change its base class.
_native = _backend._native()
_Core = getattr(_native, "CliffordCore", _PlainCore)


class _Held:
    """An attribute of a string that the extension may hold alone."""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, string, owner=None):
        if string is None:
            return self
        state = string._state()
        if state is None:
            raise AttributeError("this CliffordString was not made.")
        string.__dict__["dimension"], string.__dict__["_n"] = state
        return string.__dict__[self.name]


class _Fixed(_Held):
    """The dimension, which only this module writes, into the string's __dict__."""

    def __get__(self, string, owner=None):
        if string is None:
            return self
        made = string.__dict__.get(self.name)
        return made if made is not None else super().__get__(string, owner)

    def __set__(self, string, value):
        raise AttributeError("a CliffordString's dimension cannot be assigned; make a new string.")


class CliffordString(_Core):
    """
    n Clifford operations, one for each qudit, each up to its global phase.

    Attributes:
        dimension (int): q.
        xs, zs (PauliString): Arrays of n strings on one qudit, the images of X and of Z under each operation.
    """

    def __init__(self, operations, dimension: int = 2):
        """
        Args:
            operations: An int for that many identities, a text of names with commas between them, a CliffordString, a
                PauliString, a Circuit of gates on one qudit each, or a sequence of names and of CliffordTableaus on
                one qudit.  Names are I and those of sdim's gates, and at q = 2 also those of Stim.
            dimension (int): q.  A string, a circuit and a tableau have their own.
        """
        if isinstance(operations, CliffordString):
            self._set(operations._data.copy(), len(operations), operations.dimension)
        elif isinstance(operations, PauliString):
            operations._single("CliffordString")
            q, x, z = operations.dimension, operations.x, operations.z
            one, none = np.ones_like(x), np.zeros_like(x)
            # X^x Z^z takes X to w^z X and Z to w^-x Z.
            self._from_parts(np.stack([one, none, none, one, z, -x % q]), q)
        elif isinstance(operations, Circuit):
            self._from_parts(_of_circuit(operations), operations.dimension)
        elif isinstance(operations, (int, np.integer)):
            q, n = check_dimension(dimension), int(operations)
            if n < 0:
                raise ValueError(f"a length cannot be {n}.")
            self._set(_identity(n, q), n, q)
        else:
            if isinstance(operations, str):
                operations = operations.split(",") if operations.strip() else []
            operations = list(operations)
            if operations and isinstance(operations[0], CliffordTableau):
                dimension = operations[0].dimension
            q = check_dimension(dimension)
            self._from_parts(_of_items(operations, q), q)

    # The operators *, *=, ==, len, c[k] = name, copy and inverse are those of the base class.  In the extension it
    # holds the data and calls the methods _..._python here for what it does not take.
    dimension, _n = _Fixed(), _Held()

    @property
    def _data(self) -> np.ndarray:
        made = self.__dict__.get("_array")
        if made is None:
            made = self.__dict__["_array"] = self._view()
        return made

    @_data.setter
    def _data(self, data):
        self._forget()
        self.__dict__["_array"] = data

    def _for_core(self):
        if _native is not None:
            if not _native.clifford_names:
                _native.clifford_names.update(
                    (name, sum(bit << row for row, bit in enumerate(part))) for name, part in _named(2).items())
                _native.clifford_codes3.update(
                    (name, int(_codes3()[1][_numbers(np.array(part), 3)])) for name, part in _named(3).items())
            if self.dimension == 3:
                _native.clifford_tables(*_codes3()[2:])
        return self.dimension, self._n, self._data

    def __reduce__(self):
        own = {name: value for name, value in self.__dict__.items() if name not in ("dimension", "_n", "_array")}
        return type(self)._of, (self._data.copy(), self._n, self.dimension), own or None

    def _set(self, data, n, q):
        self.__dict__["dimension"], self.__dict__["_n"], self._data = q, n, data

    def _from_parts(self, parts, q):
        self._set(_encode(parts, q), parts.shape[1], q)

    @classmethod
    def _of(cls, data, n, q):
        made = cls.__new__(cls)
        made._set(data, n, q)
        return made

    @classmethod
    def _of_parts(cls, parts, q):
        return cls._of(_encode(parts, q), parts.shape[1], q)

    def _parts(self):
        """(a, b, c, d, r, s) of all operations, int64 (6, n), not to be written to."""
        return _decode(self._data, self._n, self.dimension)

    def _images_of_generator(self, k):
        """The images of X (k = 0) or Z (k = 1) as an array of strings on one qudit."""
        a, b, c, d, r, s = self._parts()
        x, z, phase = (a, c, r) if k == 0 else (b, d, s)
        return PauliString.weyl(x[:, None], z[:, None], self.dimension, phase * (2 if self.dimension == 2 else 1))

    @property
    def xs(self) -> PauliString:
        """The images of X under each operation, strings on one qudit."""
        return self._images_of_generator(0)

    @property
    def zs(self) -> PauliString:
        return self._images_of_generator(1)

    @classmethod
    def random(cls, num_qudits: int, dimension: int = 2, *, rng=None) -> CliffordString:
        """Uniform operations, independent of each other."""
        q, rng = check_dimension(dimension), np.random.default_rng(rng)
        if q == 3:
            return cls._of(rng.integers(216, size=num_qudits, dtype=np.uint8), num_qudits, q)
        if q == 2:
            parts = _qubit_parts().take(rng.integers(24, size=num_qudits, dtype=np.uint8), axis=1)
            data = np.empty((6, (num_qudits + 63) // 64), dtype=np.uint64)
            _pack(parts, data)
            return cls._of(data, num_qudits, q)
        return cls._of(_random_parts(num_qudits, q, rng), num_qudits, q)

    @classmethod
    def all_cliffords_string(cls, dimension: int = 2) -> CliffordString:
        """Every operation on one qudit once, q^3 (q^2 - 1) of them, at q = 2 in the order of Stim."""
        if dimension == 2:
            return cls(_NAMES)
        parts = list(CliffordTableau.iter_all(1, dimension))
        return cls(parts, dimension)

    # ----------------------------------------------------------------------------------------
    # As a sequence

    __hash__ = None

    def __getitem__(self, index):
        """A CliffordTableau on one qudit for an int, and a CliffordString for a slice."""
        q = self.dimension
        if isinstance(index, slice):
            if q > 2:
                data = self._data[..., index].copy()
                return self._of(data, data.shape[-1], q)
            return self._of_parts(self._parts()[:, index], q)
        return _operation(tuple(self._one_part(self._index(index))), q).copy()

    def _one_part(self, k):
        if self.dimension == 3:
            return _codes3()[0][:, self._data[k]].tolist()
        return self._part(k)

    def _index(self, index) -> int:
        index = operator.index(index)
        if not -self._n <= index < self._n:
            raise IndexError(f"there is no operation {index} among {self._n}.")
        return index % self._n

    def _setitem_python(self, index, value) -> None:
        """Sets one operation, or those of a slice, to one name or tableau for all or to a string of as many."""
        q = self.dimension
        single = not isinstance(index, slice)
        if isinstance(value, str) or isinstance(value, CliffordTableau):
            part = _one(value, q)
            if single:
                k = self._index(index)
                if q == 2:
                    word, bit = k >> 6, np.uint64(1 << (k & 63))
                    for row, one in enumerate(part):
                        self._data[row, word] = self._data[row, word] | bit if one else self._data[row, word] & ~bit
                elif q == 3:
                    self._data[k] = _codes3()[1][_numbers(np.array(part), q)]
                else:
                    self._data[:, k] = part
                return
            count = len(range(self._n)[index])
            new = np.repeat(np.array(part, dtype=np.int64)[:, None], count, axis=1)
        elif isinstance(value, (CliffordString, PauliString)):
            made = value if isinstance(value, CliffordString) else CliffordString(value)
            count = 1 if single else len(range(self._n)[index])
            if made.dimension != q:
                raise ValueError(f"the operations have dimension {q}, not {made.dimension}.")
            if len(made) != count:
                raise ValueError(f"{count} operations cannot be set to {len(made)}.")
            new = made._parts()
        else:
            raise TypeError(f"an operation is a name, a tableau or a string, not {type(value).__name__}.")
        parts = self._parts().copy()
        parts[:, np.arange(self._n)[index] if not single else [self._index(index)]] = new
        self._data = _encode(parts, q)

    def __add__(self, other) -> CliffordString:
        """The operations of self and then those of other, on the qudits after."""
        if not isinstance(other, CliffordString):
            return NotImplemented
        return self._joined([self, other])

    @classmethod
    def _joined(cls, strings):
        q = strings[0].dimension
        if any(string.dimension != q for string in strings):
            raise ValueError("the strings have different dimensions.")
        n = sum(map(len, strings))
        if q > 2:
            return cls._of(np.concatenate([string._data for string in strings], axis=-1), n, q)
        bits = np.concatenate([_unpack(string._data, len(string)) for string in strings], axis=1)
        return cls._of(_encode(bits, q), n, q)

    # ----------------------------------------------------------------------------------------
    # As operations

    def then(self, second: CliffordString) -> CliffordString:
        """On each qudit the operation of self and then the one of second."""
        self._match(second)
        return second * self

    def _match(self, other):
        if self.dimension != other.dimension or self._n != other._n:
            raise ValueError(f"{self._n} operations of dimension {self.dimension} and {len(other)} of dimension "
                             f"{other.dimension} do not go together.")

    def _mul_python(self, other) -> CliffordString:
        """With a CliffordString the operator products, self after other, and with an int that many repetitions."""
        if type(other) is CliffordString or isinstance(other, CliffordString):
            self._match(other)
            return self._of(_then(self._data, other._data, self.dimension), self._n, self.dimension)
        if isinstance(other, (int, np.integer)):
            if other < 0:
                raise ValueError(f"a string cannot be repeated {other} times.")
            return self._joined([self] * other) if other else self[:0]
        return NotImplemented

    def __rmul__(self, times) -> CliffordString:
        return self * times if isinstance(times, (int, np.integer)) else NotImplemented

    def __iadd__(self, other):
        return self._become(self + other) if isinstance(other, CliffordString) else NotImplemented

    def _imul_python(self, other):
        made = self._mul_python(other)
        return made if made is NotImplemented else self._become(made)

    def __ipow__(self, exponent):
        return self._become(self ** exponent)

    def _become(self, other):
        self._set(other._data.copy(), other._n, other.dimension)
        return self

    def _inverse_python(self) -> CliffordString:
        q, data = self.dimension, self._data
        if q == 2:
            a, b, c, d, r, s = data
            y = (b | c) & ~(a ^ d)
            made = np.stack([d, b, c, a, (r & d) ^ (s & c) ^ (y & d & c), (r & b) ^ (s & a) ^ (y & b & a)])
        else:
            made = _codes3()[3][data] if q == 3 else _inverse(data, q)
        return self._of(made, self._n, q)

    def _pow_python(self, exponent: int) -> CliffordString:
        exponent, q = operator.index(exponent), self.dimension
        base = self if exponent >= 0 else self.inverse()
        # The order of each operation divides that of the group, and at q = 2 and 3 it divides 12 and 72.
        order = 12 if q == 2 else 72 if q == 3 else q ** 3 * (q * q - 1)
        exponent = abs(exponent) % order
        if not exponent:
            return CliffordString(self._n, q)
        made = None
        while exponent:
            if exponent & 1:
                made = base.copy() if made is None else made.then(base)
            exponent >>= 1
            if exponent:
                base = base.then(base)
        return made

    def __call__(self, strings: PauliString) -> PauliString:
        """U P U^dagger for a string or an array of them, and U all operations together."""
        if strings.dimension != self.dimension or strings.num_qudits != self._n:
            raise ValueError(f"{self._n} operations of dimension {self.dimension} do not act on strings of "
                             f"{strings.num_qudits} qudits of dimension {strings.dimension}.")
        q = self.dimension
        x, z, phase = _image(self._parts(), strings.x, strings.z, q)
        made = PauliString._of(x, z, np.zeros(strings.shape, dtype=np.int64), q)
        unit = 2 if q == 2 else 1
        return made.times_phase(made._weyl_offset() + strings.weyl_phase + unit * (phase.sum(axis=-1) % q))

    def _outputs(self, x, z):
        """The images of W(x, z) as one Weyl operator over all qudits, and the power of w that each has too."""
        q = self.dimension
        if q == 2:
            a, b, c, d, r, s = self._data
            if x and z:
                labels, signs = (a ^ b, c ^ d), r ^ s ^ ((b | c) & ~(a ^ d))
            else:
                labels, signs = ((a.copy(), c.copy()), r) if x else ((b.copy(), d.copy()), s)
            bare = PauliString._of_words(*labels, np.int64(0), self._n)
            return (PauliString._of_words(*bare._as_words(), bare._weyl_offset(), self._n, 2, np.int64(0)),
                    _unpack(signs, self._n).astype(np.int64))
        a, c, phase = _image(self._parts(), x, z, q)
        return PauliString.weyl(a, c, q), np.array(np.broadcast_to(phase, (self._n,)), dtype=np.int64)

    def x_outputs(self) -> tuple:
        """The images of X on every qudit, as a PauliString without a phase and an int64 array of powers of w."""
        return self._outputs(1, 0)

    def y_outputs(self) -> tuple:
        """`x_outputs` for the Weyl operator of X and Z, which is Y at q = 2."""
        return self._outputs(1, 1)

    def z_outputs(self) -> tuple:
        """`x_outputs` for Z."""
        return self._outputs(0, 1)

    def to_tableau(self) -> CliffordTableau:
        """All operations as one on n qudits."""
        n, q = self._n, self.dimension
        if not n:
            return CliffordTableau(0, q)
        a, b, c, d, r, s = self._parts()
        unit = 2 if q == 2 else 1
        return CliffordTableau._of(*(PauliString.weyl(np.diag(x), np.diag(z), q, phase * unit)
                                     for x, z, phase in ((a, c, r), (b, d, s))))

    def to_circuit(self) -> Circuit:
        """A circuit with these operations."""
        return self.to_tableau().to_circuit()

    # ----------------------------------------------------------------------------------------
    # As text

    def names(self) -> list:
        """The name of each operation, or the images of X and Z for one that has none, which is only so at odd q."""
        q, data = self.dimension, self._data
        if q == 2:
            data = _numbers(self._parts(), q)
            different, where = np.unique(data, return_inverse=True)
            columns = different[None] >> np.arange(6)[:, None] & 1
        elif q == 3:
            different, where = np.unique(data, return_inverse=True)
            columns = _codes3()[0][:, different]
        else:
            columns, where = np.unique(data, axis=1, return_inverse=True)
        names = {part: name for name, part in reversed(_named(q).items())}
        made = []
        for part in map(tuple, columns.T.tolist()):
            a, b, c, d, r, s = part
            unit = 2 if q == 2 else 1
            made.append(names.get(part) or "(X -> {}; Z -> {})".format(
                PauliString.weyl([a], [c], q, r * unit), PauliString.weyl([b], [d], q, s * unit)))
        return np.array(made, dtype=object)[where.reshape(-1)].tolist()

    def __str__(self) -> str:
        return ",".join(self.names())

    def __repr__(self) -> str:
        dimension = "" if self.dimension == 2 else f", dimension={self.dimension}"
        return f'CliffordString("{self}"{dimension})'


def _of_circuit(circuit):
    for op in circuit.operations:
        if op.gate_name not in ("I", "MUL", *_GATES, *_SKIPPED):
            raise ValueError(f"{op.gate_name} is not a Clifford gate on one qudit.")
    tableau = CliffordTableau.from_circuit(circuit)
    xs, zs = tableau.xs, tableau.zs
    unit = 2 if tableau.dimension == 2 else 1
    return np.stack([np.diagonal(xs.x), np.diagonal(zs.x), np.diagonal(xs.z), np.diagonal(zs.z),
                     xs.weyl_phase // unit, zs.weyl_phase // unit])


def _one(item, q: int) -> tuple:
    if isinstance(item, CliffordTableau):
        if len(item) != 1 or item.dimension != q:
            raise ValueError(f"an operation acts on one qudit of dimension {q}, not on {len(item)} of dimension "
                             f"{item.dimension}.")
        return _part_of(item)
    if not isinstance(item, str):
        raise TypeError(f"an operation is a name or a tableau, not {type(item).__name__}.")
    named = _named(q)
    if item in named:
        return named[item]
    # The form of an operation without a name, "(X -> w^2*X0*Z0^2; Z -> Y0)".
    match = re.fullmatch(r"\s*\(X -> ([^;]*); Z -> ([^)]*)\)\s*", item)
    if match:
        x, z = (PauliString.from_text(text, q, 1) for text in match.groups())
        det = int(x.x[0]) * int(z.z[0]) - int(z.x[0]) * int(x.z[0])
        if det % q != 1 or (q == 2 and (x.weyl_phase & 1 or z.weyl_phase & 1)):
            raise ValueError(f"{item.strip()!r} has images that no Clifford operation has.")
        unit = 2 if q == 2 else 1
        return (int(x.x[0]), int(z.x[0]), int(x.z[0]), int(z.z[0]), int(x.weyl_phase) // unit,
                int(z.weyl_phase) // unit)
    name = item.strip().upper()
    if q == 2:
        name = _OTHER_NAMES.get(name, name)
    if name not in named:
        raise ValueError(f"{item.strip()!r} is not the name of a Clifford gate on one qudit of dimension {q}.")
    return named[name]


def _of_items(items, q):
    """The parts of a list of names and tableaus."""
    if not items:
        return np.zeros((6, 0), dtype=np.int64)
    if all(type(item) is str for item in items):
        # Each different name is read once.
        place = {name: k for k, name in enumerate(dict.fromkeys(items))}
        parts = np.array([_one(name, q) for name in place], dtype=np.int64).T
        return parts[:, np.fromiter(map(place.__getitem__, items), np.intp, len(items))]
    return np.array([_one(item, q) for item in items], dtype=np.int64).T
