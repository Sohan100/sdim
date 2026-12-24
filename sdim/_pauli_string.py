"""
Pauli strings of n qudits with their phases, one or an array of them, at every prime q.

A string is zeta^phase X^x[0] Z^z[0] (x) X^x[1] Z^z[1] (x) ..., with zeta = i at q = 2 and
zeta = w = exp(2 pi i / q) at odd q, as in sdim's tableaus.  The text and `weyl_phase` count from the
Weyl operator of the label instead, W(x, z) = i^(x z) X^x Z^z at q = 2 and w^(x z / 2) X^x Z^z at odd q.
At q = 2 these are the letters X, Y and Z, so the signs are Stim's.  At every q, W^q = 1.

Names that Stim's PauliString has mean the same here.
"""

from __future__ import annotations

import itertools
import re

import numpy as np

from . import _backend
from ._pauli_direct import through_once
from ._pauli_items import _OWN, PauliItems
from ._pauli_rows import _pack, _state_type, _unpack, run_rows
from ._pauli_run import PauliRun
from ._primes import isprime
from .gatedata import parse_pauli_product

_LETTERS = "_XZY"
_SIGNS = {"": 0, "+": 0, "-": 2, "i": 1, "+i": 1, "-i": 3}
_SIGN_TEXT = ("+", "+i", "-", "-i")
# NumPy before 2 has no popcount, and then q = 2 goes by the int64 arrays without the extension.
_POPCOUNT = getattr(np, "bitwise_count", None)
# Below this many qubits, packing two strings that have only int64 arrays costs more than the arithmetic on those.
_BITS_FROM = 256
# The phases of a single string at q = 2, shared by the strings that have them.
_PHASES = tuple(np.array(k, dtype=np.int64) for k in range(4))
for _phase in _PHASES:
    _phase.flags.writeable = False
del _phase


class _PlainCore:
    """What the extension's PauliCore does for a single string, for the way without it."""

    def __len__(self) -> int:
        """The number of qudits, as in Stim.  For the number of strings see `shape`."""
        return self._labels_shape[-1]

    def __mul__(self, other):
        return self._mul_python(other)

    def __imul__(self, other):
        return self._imul_python(other)

    def __eq__(self, other):
        return self._eq_python(other) if isinstance(other, PauliString) else NotImplemented

    def __getitem__(self, index):
        return self._getitem_python(index)

    def __setitem__(self, index, value):
        self._setitem_python(index, value)

    def commutes(self, other):
        """Whether the two commute, string by string."""
        return self._commutes_python(other)

    @property
    def dimension(self) -> int:
        return self.__dict__["dimension"]

    @dimension.setter
    def dimension(self, value):
        raise AttributeError("a PauliString's dimension cannot be assigned; make a new string.")

    @property
    def phase(self) -> np.ndarray:
        return self.__dict__["phase"]

    @phase.setter
    def phase(self, value):
        raise AttributeError("a PauliString's phase cannot be assigned; use p *= -1 or p /= 1j, or p.times_phase(k).")

    def _state(self):
        return None

    def _forget(self):
        pass

    _dense = None


# Chosen once: a string cannot change its base class.
_native = _backend._native()
_Core = getattr(_native, "PauliCore", _PlainCore)
del _native


class _Held:
    """An attribute of a string that the extension may hold alone: it is read from there when first asked for."""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, string, owner=None):
        if string is None:
            return self
        string._fill()
        return string.__dict__[self.name]


def check_dimension(q) -> int:
    given = q
    try:
        q = int(q)
    except OverflowError:       # infinity
        q = None
    if q != given:
        raise ValueError(f"the dimension must be an integer, not {given}.")
    if not (2 <= q < 2 ** 31 and isprime(q)):
        raise ValueError(f"Pauli strings need a prime dimension below 2**31 here, not {q}.")
    return q


def dot(a, b, q: int):
    """Sums of a * b mod q over the last axis, for entries in [0, q)."""
    return (a * b % q).sum(axis=-1) % q


def matmul(a, b, q: int):
    """a @ b mod q, for int64 matrices with entries in [0, q)."""
    largest = a.shape[-1] * (q - 1) ** 2
    if largest < 2 ** 53:
        kind = np.float32 if largest < 2 ** 24 else np.float64
        return (a.astype(kind) @ b.astype(kind)).astype(np.int64) % q
    # Halves of b keep each sum below 2**63.
    return ((a @ (b >> 16)) % q * (2 ** 16 % q) + a @ (b & 0xFFFF)) % q


def _integers(values, name):
    given, values = values, np.asarray(values)
    if values.dtype.kind == "f" and values.size and not isinstance(given, (np.ndarray, np.generic, float)):
        values = np.asarray(given, dtype=object)        # NumPy makes floats of a list like [2**64 - 1, 1]
    if values.dtype.kind not in "iub" and not (values.size == 0 or values.dtype == object):
        raise ValueError(f"{name} must hold integers, not {values.dtype}.")
    if values.dtype == object:
        for v in values.flat:
            if not isinstance(v, (int, np.integer, np.bool_)):
                raise ValueError(f"{name} must hold integers, not {v!r}.")
    return values


def _reduce(values, q, name):
    values = _integers(values, name)
    if values.dtype in (object, np.uint64):
        return np.asarray(values % q).astype(np.int64)      # one Python integer has no astype
    return values.astype(np.int64) % q


class PauliString(_Core, PauliItems):
    """
    One Pauli string (x and z of shape (n,)) or an array of them (shape (..., n)).

    `*`, `**`, `commutes` and the rest go string by string, with NumPy's broadcasting, so that one string can
    be multiplied into many.  Only item assignment and the operators in place (see sdim._pauli_items) change a
    single string.

    Attributes:
        dimension (int): q.
        x, z (np.ndarray): int64 in [0, q), read-only, of shape (..., n).
        phase (np.ndarray): int64 of shape (...), the exponent of zeta in [0, phase_order).
    """

    __array_ufunc__ = None      # so that an array on the left asks for __rmul__
    _in_extension = _Core is not _PlainCore

    # The operators *, *=, ==, len, p[k], p[k] = v and commutes are those of the base class, which takes single strings in
    # the extension and calls the methods _..._python here for the rest.
    # `dimension` and `phase` are properties of the base class, which refuse assignment.
    _ints, _words, _labels_shape, _letters = (_Held() for _ in range(4))

    def __init__(self, x, z, dimension: int = 2, phase=0):
        """
        Args:
            x, z (array-like): The exponents, any integers, of the same shape (..., n).
            dimension (int): The prime q, below 2**31.
            phase (array-like): The exponents of zeta in front of X^x Z^z, broadcast to shape (...).
        """
        q = check_dimension(dimension)
        x, z = _reduce(x, q, "x"), _reduce(z, q, "z")
        if x.shape != z.shape or x.ndim == 0:
            raise ValueError(f"x and z must have the same shape (..., n), not {x.shape} and {z.shape}.")
        order = 4 if q == 2 else q
        phase = np.broadcast_to(_reduce(phase, order, "phase"), x.shape[:-1])
        self._forget()      # __init__ may be called again
        self._set(x, z, phase, q)

    # A string is `dimension`, `phase`, `_labels_shape` and its labels, as `_ints` (x and z) or `_words` (the form of
    # _of_words).  Each of these two is made from the other when it is first read, and depends on the labels only.
    # `_letters` is None or weyl_phase, so it depends on the labels and on `phase`.  Who makes a string from the
    # attributes of another must drop it when either changes.  _set, _of_words and times_phase make strings, and all
    # others go through them.
    def _set_in_base(self, index, label):
        _Core.__setitem__(self, index, label)

    def _fill(self):
        """The attributes of a string that the extension holds."""
        state = self._state()
        if state is None:
            raise AttributeError("this PauliString was not made.")
        q, n, phase, x, z = state
        words = tuple(np.frombuffer(part, dtype=_state_type(q)) for part in (x, z))
        phase = _PHASES[phase] if q == 2 else np.array(phase, dtype=np.int64)
        phase.flags.writeable = False
        for name, value in (("dimension", q), ("phase", phase), ("_ints", None), ("_words", words),
                            ("_labels_shape", (n,)), ("_letters", None)):
            self.__dict__.setdefault(name, value)

    def _thaw(self):
        """The attributes become the only place of the string, before Python changes them."""
        if "phase" not in self.__dict__:
            self._fill()
        self._forget()

    def _for_core(self):
        """What the extension holds of a single string, None for an array of them."""
        if len(self._labels_shape) != 1:
            return None
        q = self.dimension
        words = (np.ascontiguousarray(part, dtype=_state_type(q)) for part in self._as_words())
        return q, self._labels_shape[0], int(self.phase), *words

    def __reduce__(self):
        own = {name: value for name, value in self.__dict__.items() if name not in _OWN}
        parts = np.array(self.x), np.array(self.z), np.array(self.phase), self.dimension
        return type(self)._of, parts, own or None

    def _set(self, x, z, phase, q):
        # Into __dict__ directly, which is quicker than through the class, and `dimension` and `phase` refuse.
        x, z, phase = x.view(), z.view(), np.asarray(phase).view()
        made = self.__dict__
        made["dimension"], made["phase"], made["_labels_shape"] = q, phase, x.shape
        made["_ints"], made["_words"], made["_letters"] = (x, z), None, None
        x.flags.writeable = z.flags.writeable = phase.flags.writeable = False

    @classmethod
    def _of(cls, x, z, phase, q):
        """From reduced int64 arrays."""
        made = cls.__new__(cls)
        made._set(x, z, phase, q)
        return made

    @classmethod
    def _of_words(cls, x, z, phase, n, q=2, letters=None):
        """
        From the arrays of sdim._pauli_rows.run_rows, of shape (..., ceil(n / 64)) and uint64 for the bits at q = 2,
        else (..., n) of the smallest type.  x and z are made when they are read.
        letters is weyl_phase, if it is known.
        """
        made = cls.__new__(cls)
        phase = np.asarray(phase, dtype=np.int64).view()
        into = made.__dict__
        into["dimension"], into["phase"], into["_labels_shape"] = q, phase, (*phase.shape, n)
        into["_ints"], into["_words"], into["_letters"] = None, (x, z), letters
        for part in (x, z, phase):
            part.flags.writeable = False
        return made

    def _as_words(self):
        """(x, z) in the form that _of_words takes, at q = 2 as rows of bits."""
        if self._words is None:
            q, (*shape, n) = self.dimension, self._labels_shape
            module = _backend._native() if q == 2 and not shape else None
            if module is not None:
                words = np.empty((2, (n + 63) // 64), dtype=np.uint64)
                module.pauli_bits_pack(*self._ints, words)
                words.flags.writeable = False
                self._words = words[0], words[1]
                return self._words
            words = np.empty((2, *shape, (n + 63) // 64 if q == 2 else n), dtype=_state_type(q))
            for part, row in zip(self._ints, words):
                if q == 2:
                    _pack(part.astype(np.uint8), row)
                else:
                    row[...] = part
            words.flags.writeable = False
            self._words = words[0], words[1]
        return self._words

    def _labels(self):
        if self._ints is None and self.dimension == 2 and len(self._labels_shape) == 1:
            module = _backend._native()
            if module is not None:
                made = np.empty(self._labels_shape[0], dtype=np.int64), np.empty(self._labels_shape[0], dtype=np.int64)
                for row, part in zip(self._words, made):
                    module.pauli_bits_unpack(row, part)
                    part.flags.writeable = False
                self._ints = made
        if self._ints is None:
            self._ints = tuple((_unpack(part, self._labels_shape[-1]) if self.dimension == 2 else part).astype(np.int64)
                               for part in self._words)
            for part in self._ints:
                part.flags.writeable = False
        return self._ints

    @property
    def x(self) -> np.ndarray:
        return self._labels()[0]

    @x.setter
    def x(self, value):
        raise AttributeError("a PauliString's x cannot be assigned; use p[k] = v or make a new string.")

    @property
    def z(self) -> np.ndarray:
        return self._labels()[1]

    @z.setter
    def z(self, value):
        raise AttributeError("a PauliString's z cannot be assigned; use p[k] = v or make a new string.")

    # ----------------------------------------------------------------------------------------
    # Making strings

    @classmethod
    def identity(cls, num_qudits: int, dimension: int = 2, shape: tuple = ()) -> PauliString:
        zeros = np.zeros((*shape, num_qudits), dtype=np.int64)
        return cls(zeros, zeros, dimension)

    @classmethod
    def weyl(cls, x, z, dimension: int = 2, phase=0) -> PauliString:
        """w^phase W(x, z), at q = 2 i^phase times the product of the letters X, Y and Z."""
        bare = cls(x, z, dimension)
        return cls(bare.x, bare.z, dimension, _reduce(phase, bare.phase_order, "phase") + bare._weyl_offset())

    @classmethod
    def from_factors(cls, factors, dimension: int = 2, num_qudits: int | None = None, phase: int = 0) -> PauliString:
        """
        w^phase W for the factors {qudit: (x, z)}, on num_qudits qudits, by default up to the last one named.
        At q = 2 a phase of 1 is a minus sign.
        """
        q = check_dimension(dimension)
        n = 1 + max(factors, default=-1) if num_qudits is None else num_qudits
        wrong = [k for k in factors if not 0 <= k < n]
        if wrong:
            raise ValueError(f"qudit {wrong[0]} is not one of {n}.")
        x, z = np.zeros((2, n), dtype=np.int64)
        for qudit, (a, b) in factors.items():
            x[qudit], z[qudit] = _reduce((a, b), q, f"the factor of qudit {qudit}")
        return cls.weyl(x, z, q, int(phase) % q * (2 if q == 2 else 1))

    @classmethod
    def iter_all(cls, num_qudits: int, dimension: int = 2, *, min_weight: int = 0, max_weight: int | None = None,
                 allowed=None):
        """
        The Weyl operators on n qudits, one at a time, by weight, then by their qudits, then by their factors.

        Args:
            num_qudits, dimension (int): n and q.
            min_weight, max_weight (int): On how many qudits a string is not the identity, both included.
            allowed (sequence of (int, int)): The factors (x, z) that a string may have on a qudit, and their order.
                At q = 2 also a text such as "XZ", as in Stim.  By default all, X, Y and then Z at q = 2.
        """
        q, n = check_dimension(dimension), num_qudits
        letters = {"X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
        if allowed is None:
            allowed = letters.values() if q == 2 else (pair for pair in itertools.product(range(q), repeat=2) if any(pair))
        elif isinstance(allowed, str):
            if q != 2 or set(allowed) - set(letters):
                raise ValueError(f"a text names the letters X, Y and Z at dimension 2, not {allowed!r} at {q}.")
            allowed = [pair for letter, pair in letters.items() if letter in allowed]
        factors = [(int(x) % q, int(z) % q) for x, z in allowed]
        if (0, 0) in factors or len(set(factors)) != len(factors):
            raise ValueError("each allowed factor must be there once, and none may be the identity.")
        last = n if max_weight is None else min(max_weight, n)
        return (cls.from_factors(dict(zip(qudits, chosen)), q, n) for weight in range(max(min_weight, 0), last + 1)
                for qudits in itertools.combinations(range(n), weight)
                for chosen in itertools.product(factors, repeat=weight))

    @classmethod
    def random(cls, num_qudits: int, dimension: int = 2, shape: tuple = (), *, rng=None) -> PauliString:
        """Uniform strings with an eigenvalue 1: uniform labels, and w^k or at q = 2 a sign in front of W."""
        rng = np.random.default_rng(rng)
        q = check_dimension(dimension)
        x, z = rng.integers(q, size=(2, *shape, num_qudits))
        return cls.weyl(x, z, q, rng.integers(q, size=shape) * (2 if q == 2 else 1))

    @classmethod
    def from_text(cls, text, dimension: int = 2, num_qudits: int | None = None) -> PauliString:
        """
        Reads what str() writes.

        At q = 2 Stim's dense form, a sign (+, -, i, +i or -i) and a letter I, _, X, Y or Z for each qubit.  At
        every q the form of the TPP and SPP gates (see gatedata.parse_pauli_product), such as X0*Z3^2, after an
        optional power of w, as in w^2*X0*Z3^2 (at q = 2 a sign).  The powers count from the Weyl operator.
        "1" and "I" are the identity.

        Args:
            text (str or sequence of str): One string, or many for an array of them.
            dimension (int): q.
            num_qudits (int): The length.  By default that of the dense form or the last qudit named.  An array
                gets the length of its longest string.
        """
        q = check_dimension(dimension)
        if not isinstance(text, str):
            strings = [cls.from_text(t, q, num_qudits) for t in text]
            return cls.stack(strings, dimension=q, num_qudits=num_qudits)
        body, phase = text.strip(), 0
        if q == 2:
            if num_qudits is None and cls._dense is not None:
                made = cls._dense(cls, body)
                if made is not None:
                    return made
            match = re.match(r"[+-]?i?", body)
            phase, body = _SIGNS[match[0]], body[match.end():].lstrip()
            body = body.removeprefix("*").lstrip()
        match = re.match(r"w(?:\s*\^\s*(-?\d+))?\s*(?:\*\s*|$)", body)
        if match:
            phase += int(match[1] or 1) * (2 if q == 2 else 1)
            body = body[match.end():].lstrip()
        if q == 2 and re.fullmatch(r"[IXYZ_]*", body):
            codes = [_LETTERS.index(letter.replace("I", "_")) for letter in body]
            n = len(codes) if num_qudits is None else num_qudits
            if len(codes) > n:
                raise ValueError(f"{text!r} has {len(codes)} qudits, more than {n}.")
            codes = np.array(codes + [0] * (n - len(codes)), dtype=np.int64)
            return cls.weyl(codes & 1, codes >> 1, 2, phase)
        if body in ("", "1", "I"):
            return cls.weyl(*np.zeros((2, num_qudits or 0), dtype=np.int64), q, phase)
        product = parse_pauli_product(body, q, num_qudits)
        factors = {qudit: (a, b) for qudit, a, b in product.factors}
        return cls.from_factors(factors, q, num_qudits).times_phase(phase + 2 * bool(product.negated))

    @classmethod
    def stack(cls, strings, *, dimension: int | None = None, num_qudits: int | None = None) -> PauliString:
        """An array of single strings, the shorter ones with the identity at the end."""
        strings = list(strings)
        dimensions = {s.dimension for s in strings} | ({dimension} if dimension else set())
        if len(dimensions) != 1:
            raise ValueError(f"The strings need one dimension, not {sorted(dimensions)}.")
        if any(s.x.ndim != 1 for s in strings):
            raise ValueError("stack takes single strings.")
        q = dimensions.pop()
        n = max([len(s) for s in strings], default=num_qudits or 0)
        x, z = np.zeros((2, len(strings), n), dtype=np.int64)
        for k, s in enumerate(strings):
            x[k, :len(s)], z[k, :len(s)] = s.x, s.z
        return cls._of(x, z, np.array([int(s.phase) for s in strings], dtype=np.int64), q)

    # ----------------------------------------------------------------------------------------
    # Reading strings

    @property
    def num_qudits(self) -> int:
        return self._labels_shape[-1]

    @property
    def shape(self) -> tuple:
        """The shape of the array of strings, () for a single one."""
        return self._labels_shape[:-1]

    @property
    def phase_order(self) -> int:
        """zeta^phase_order = 1: 4 at q = 2 and q at odd q."""
        return 4 if self.dimension == 2 else self.dimension

    def _weyl_offset(self):
        q = self.dimension
        if q == 2 and self._ints is None and hasattr(np, "bitwise_count"):
            return np.bitwise_count(self._words[0] & self._words[1]).sum(axis=-1, dtype=np.int64) & 3
        if q == 2:
            return (self.x & self.z).sum(axis=-1) & 3
        return dot(self.x, self.z, q) * ((q + 1) // 2) % q

    @property
    def weyl_phase(self) -> np.ndarray:
        """The exponent of zeta in front of the Weyl operator, at q = 2 of i in front of the letters."""
        if self._letters is not None:
            return self._letters.copy()[()]
        return (self.phase - self._weyl_offset()) % self.phase_order

    @property
    def exponent(self):
        """
        The k in [0, q) with w^k in front of the Weyl operator, at q = 2 of -1 in front of the letters.  This is
        the phase of from_factors.  A string with an imaginary sign has none and raises a ValueError.
        """
        phase = self.weyl_phase
        if self.dimension == 2:
            if (phase & 1).any():
                raise ValueError("a string with the sign i or -i has no exponent of -1.")
            phase = phase // 2
        return phase[()]

    @property
    def factors(self) -> dict:
        """{qudit: (x, z)} on the qudits where a single string is not the identity."""
        return {k: (int(self.x[k]), int(self.z[k])) for k in self.pauli_indices()}

    @property
    def sign(self):
        """zeta^weyl_phase as a complex number (or an array of them), at q = 2 Stim's sign."""
        value = np.exp(2j * np.pi * self.weyl_phase / self.phase_order)
        return np.array([1, 1j, -1, -1j])[self.weyl_phase][()] if self.dimension == 2 else value[()]

    @property
    def weight(self):
        """On how many qudits a string is not the identity."""
        if self._ints is None and self.dimension == 2 and _POPCOUNT is not None:
            return _POPCOUNT(self._words[0] | self._words[1]).sum(axis=-1, dtype=np.int64)[()]
        return ((self.x | self.z) != 0).sum(axis=-1)[()]

    def pauli_indices(self) -> list:
        """The qudits on which a single string is not the identity."""
        self._single("pauli_indices")
        return np.flatnonzero(self.x | self.z).tolist()

    @property
    def is_hermitian(self):
        """Whether a string is its own adjoint.  At odd q only the identity is."""
        if self.dimension == 2:
            return (self.weyl_phase & 1) == 0
        return (self.weight == 0) & (self.phase == 0)

    def _single(self, what):
        if self.shape:
            raise ValueError(f"{what} takes a single string, and this is an array of shape {self.shape}.")

    def row(self, index) -> PauliString:
        """The string, or strings, at an index of the array."""
        if not self.shape:
            raise IndexError("a single string has no rows.")
        index = index if isinstance(index, tuple) else (index,)
        phase = self.phase[index]
        if self._ints is None:
            return self._of_words(*(np.ascontiguousarray(part[(*index, Ellipsis, slice(None))]) for part in self._words),
                                  phase, len(self), self.dimension,
                                  None if self._letters is None else np.asarray(self._letters[index]))
        x = self.x[(*index, Ellipsis, slice(None))]
        return self._of(x, self.z[(*index, Ellipsis, slice(None))], phase, self.dimension)

    def __iter__(self):
        """The strings of an array.  (A single string is not a sequence of its qudits.)"""
        if not self.shape:
            raise TypeError("a single PauliString is not iterable; use its x and z.")
        return (self.row(k) for k in range(self.shape[0]))

    def _text(self):
        phase, q = int(self.weyl_phase), self.dimension
        if q == 2:
            return _SIGN_TEXT[phase] + "".join(_LETTERS[a + 2 * b] for a, b in zip(self.x.tolist(), self.z.tolist()))
        factors = [f"w^{phase}"] if phase else []
        for qudit, (a, b) in self.factors.items():
            for letter, power in (("Y", a),) if a == b else (("X", a), ("Z", b)):
                if power:
                    factors.append(f"{letter}{qudit}" + (f"^{power}" if power != 1 else ""))
        return "*".join(factors) or "1"

    def __str__(self) -> str:
        """The form that from_text reads, one line per string."""
        return "\n".join(map(str, self)) if self.shape else self._text()

    def __repr__(self) -> str:
        if self.shape:
            return f"<PauliString array of shape {self.shape}, {len(self)} qudits of dimension {self.dimension}>"
        return f"PauliString.from_text({self._text()!r}, {self.dimension}, {len(self)})"

    def _eq_python(self, other):
        """Whether all strings are equal, with their phases."""
        if not isinstance(other, PauliString):
            return NotImplemented
        if self._words is not None and other._words is not None:
            return (self.dimension == other.dimension and self._labels_shape == other._labels_shape
                    and np.array_equal(self.phase, other.phase)
                    and all(map(np.array_equal, self._words, other._words)))
        return (self.dimension == other.dimension and np.array_equal(self.x, other.x)
                and np.array_equal(self.z, other.z) and np.array_equal(self.phase, other.phase))

    def __hash__(self):
        return hash((self.dimension, self.x.shape, self.x.tobytes(), self.z.tobytes(), self.phase.tobytes()))

    # ----------------------------------------------------------------------------------------
    # Algebra

    def _match(self, other):
        if self.dimension != other.dimension or len(self) != len(other):
            raise ValueError(f"strings of {len(self)} qudits of dimension {self.dimension} and of {len(other)} "
                             f"of dimension {other.dimension} do not go together.")

    def _mul_python(self, other) -> PauliString:
        """The operator product, with its phase.  With a number, see sdim._pauli_items."""
        if not isinstance(other, PauliString):
            return self._scaled(other)
        self._match(other)
        q, order = self.dimension, self.phase_order
        if q == 2:
            made = self._product_of_bits(other)
            if made is not None:
                return made
        phase = self.phase + other.phase + order // q * dot(self.z, other.x, q)
        x, z = (self.x + other.x) % q, (self.z + other.z) % q
        return self._of(x, z, phase % order, q)

    def _bits_of_both(self, other):
        """
        (the kernels or None, x, z of self, x, z of other) as rows of bits at q = 2, or None where the int64 arrays
        are the way: without the extension, if a string has no bits yet.
        """
        ours, theirs = self._words, other._words
        if ours is None and theirs is None and self._labels_shape[-1] < _BITS_FROM:
            return None
        module = _backend._native()
        if module is None and (_POPCOUNT is None or ours is None or theirs is None):
            return None
        return module, *(self._words or self._as_words()), *(other._words or other._as_words())

    def _product_of_bits(self, other):
        bits = self._bits_of_both(other)
        if bits is None:
            return None
        _, x1, z1, x2, z2 = bits
        if _POPCOUNT is None:
            return None
        phase = (self.phase + other.phase + 2 * _POPCOUNT(z1 & x2).sum(axis=-1, dtype=np.int64)) % 4
        return self._of_words(np.asarray(x1 ^ x2), np.asarray(z1 ^ z2), phase, self._labels_shape[-1])

    def times_phase(self, exponent) -> PauliString:
        """zeta^exponent times each string."""
        phase = (self.phase + _reduce(exponent, self.phase_order, "exponent")) % self.phase_order    # fills __dict__
        if "phase" not in self.__dict__:
            self._fill()
        if phase.shape == self.shape:
            made = PauliString.__new__(PauliString)
            made.__dict__.update(self.__dict__, phase=np.asarray(phase), _letters=None)
            made.phase.flags.writeable = False
            return made
        shape = (*phase.shape, len(self))
        return self._of(np.broadcast_to(self.x, shape), np.broadcast_to(self.z, shape), phase, self.dimension)

    def __neg__(self) -> PauliString:
        if self.dimension != 2:
            raise ValueError("-1 is not a power of w at odd q; use times_phase.")
        return self.times_phase(2)

    def __pow__(self, exponent) -> PauliString:
        """The power, for any integer or an array of them that broadcasts to `shape`."""
        q, order = self.dimension, self.phase_order
        # (X^x Z^z)^m = w^(m (m - 1) / 2 x z) X^(m x) Z^(m z), which has the period `order` in m.
        m = _reduce(exponent, order, "exponent")
        pairs = m * (m - 1) // 2 % q
        phase = (m * self.phase + order // q * (pairs * dot(self.x, self.z, q) % q)) % order
        m = (m % q)[..., None]
        return self._of(self.x * m % q, self.z * m % q, phase, q)

    def inverse(self) -> PauliString:
        """The inverse, which is the adjoint."""
        return self ** -1

    def commutator(self, other: PauliString):
        """The c in [0, q) with self * other = w^c other * self."""
        self._match(other)
        q = self.dimension
        bits = self._bits_of_both(other) if q == 2 else None
        if bits is not None:
            module, x1, z1, x2, z2 = bits
            if module is not None and x1.ndim == 1 and x2.ndim == 1:
                return np.int64(module.pauli_bits_commutator(x1, z1, x2, z2))
            if _POPCOUNT is not None:
                return (_POPCOUNT((z1 & x2) ^ (x1 & z2)).sum(axis=-1, dtype=np.int64) & 1)[()]
        return ((dot(self.z, other.x, q) - dot(self.x, other.z, q)) % q)[()]

    def _commutes_python(self, other: PauliString):
        return self.commutator(other) == 0

    def commutators(self, other: PauliString | None = None) -> np.ndarray:
        """The matrix of `commutator` of every string of one array with every string of another, or of itself."""
        other = self if other is None else other
        self._match(other)
        if len(self.shape) != 1 or len(other.shape) != 1:
            raise ValueError("commutators takes arrays of strings with one axis.")
        q = self.dimension
        return (matmul(self.z, other.x.T, q) - matmul(self.x, other.z.T, q)) % q

    def product(self) -> PauliString:
        """The product of all strings of an array with one axis, the first one on the left."""
        if len(self.shape) != 1:
            raise ValueError("product takes an array of strings with one axis.")
        q, order = self.dimension, self.phase_order
        before = np.zeros_like(self.z)
        before[1:] = np.cumsum(self.z, axis=0)[:-1] % q
        phase = self.phase.sum() + order // q * dot(before, self.x, q).sum()
        return self._of(self.x.sum(axis=0) % q, self.z.sum(axis=0) % q, np.int64(phase % order), q)

    def __add__(self, other) -> PauliString:
        """The tensor product, `other` on the qudits after those of self, as in Stim."""
        if not isinstance(other, PauliString):
            return NotImplemented
        if self.dimension != other.dimension:
            raise ValueError(f"strings of dimension {self.dimension} and {other.dimension} do not go together.")
        phase = (self.phase + other.phase) % self.phase_order
        parts = [np.concatenate([np.broadcast_to(a, (*phase.shape, a.shape[-1])) for a in pair], axis=-1)
                 for pair in ((self.x, other.x), (self.z, other.z))]
        return self._of(*parts, phase, self.dimension)

    def _through(self, circuit, inverse):
        n, q = len(self), self.dimension
        if self.phase.size == 1 and circuit.num_qudits == n and circuit.dimension == q:
            # A circuit that is used once needs no PauliRun.
            x, z, phase, letters = through_once(circuit, *(part.reshape(-1) for part in self._as_words()),
                                       int(self.phase.reshape(-1)[0]), inverse)
            phase = np.full(self.shape, phase, dtype=np.int64)
            letters = None if letters is None else np.full(self.shape, letters, dtype=np.int64)
        else:
            run = circuit if isinstance(circuit, PauliRun) else PauliRun(circuit)
            if run.num_qudits != n or run.dimension != q:
                raise ValueError(f"a circuit of {run.num_qudits} qudits of dimension {run.dimension} does not act on "
                                 f"strings of {n} of dimension {q}.")
            x, z = (part.reshape(self.phase.size, part.shape[-1]).copy() for part in self._as_words())
            phase = self.phase.reshape(-1).astype(np.uint8 if q == 2 else np.int64)
            letters = np.empty(len(phase), dtype=np.int64)
            letters = letters.reshape(self.shape) if run_rows(run, x, z, phase, inverse=inverse, letters=letters) else None
        x, z = (part.reshape(*self.shape, part.shape[-1]) for part in (x, z))
        return self._of_words(x, z, phase.reshape(self.shape), n, q, letters)

    def after(self, circuit) -> PauliString:
        """U P U^dagger for the Clifford circuit U (a Circuit, or a PauliRun of one)."""
        return self._through(circuit, False)

    def before(self, circuit) -> PauliString:
        """U^dagger P U, the string in front of the circuit that becomes P after it."""
        return self._through(circuit, True)

    def to_unitary_matrix(self, *, endian: str) -> np.ndarray:
        """The matrix of a single short string.  endian "big" has qudit 0 as the first tensor factor, "little" last."""
        self._single("to_unitary_matrix")
        if endian not in ("big", "little"):
            raise ValueError("endian must be 'big' or 'little'.")
        q, n = self.dimension, len(self)
        if q ** n > 4096:
            raise ValueError(f"a matrix of {q}^{n} rows is too large.")
        k = np.arange(q)
        matrix = np.exp(2j * np.pi * int(self.phase) / self.phase_order) * np.ones((1, 1))
        for a, b in zip(self.x.tolist(), self.z.tolist()):
            one = np.zeros((q, q), dtype=complex)
            one[(k + a) % q, k] = np.exp(2j * np.pi * (b * k % q) / q)
            matrix = np.kron(matrix, one) if endian == "big" else np.kron(one, matrix)
        return matrix
