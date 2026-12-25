"""
Pauli strings of n qudits with their phases, one or an array of them, at every prime q.

A string is zeta^phase X^x[0] Z^z[0] (x) X^x[1] Z^z[1] (x) ..., with zeta = i at q = 2 and
zeta = w = exp(2 pi i / q) at odd q, as in sdim's tableaus.  The text and `weyl_phase` count from the
Weyl operator of the label instead, W(x, z) = i^(x z) X^x Z^z at q = 2 and w^(x z / 2) X^x Z^z at odd q.
At q = 2 these are the letters X, Y and Z, so the signs are Stim's.  At every q, W^q = 1.

Names that Stim's PauliString has mean the same here.
"""

from __future__ import annotations

import copyreg
import itertools
import re

import numpy as np

from . import _backend
from ._pauli_direct import through_once
from ._pauli_items import PauliItems
from ._pauli_rows import _pack, _state_type, _unpack, run_rows
from ._pauli_run import PauliRun
from ._primes import isprime
from .gatedata import parse_pauli_product
from ._arrays import same_array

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


class _Value:
    """
    What a string is: dimension, phase, shape (that of x), its labels as `ints` (x and z, int64) or `words` (the form
    of _of_words), and `letters`, which is None or weyl_phase.  Strings may share one, so none of this changes: a
    write makes a new _Value.  Only `ints` and `words` are made from each other when first read, and then stored.
    """

    __slots__ = ("dimension", "phase", "shape", "ints", "words", "letters")

    def __init__(self, dimension, phase, shape, ints, words, letters=None):
        self.dimension, self.phase, self.shape = dimension, phase, shape
        self.ints, self.words, self.letters = ints, words, letters

    def as_words(self):
        """(x, z) in the form that _of_words takes, at q = 2 as rows of bits."""
        if self.words is None:
            q, (*shape, n) = self.dimension, self.shape
            module = _backend._native() if q == 2 and not shape else None
            if module is not None:
                words = np.empty((2, (n + 63) // 64), dtype=np.uint64)
                module.pauli_bits_pack(*self.ints, words)
            else:
                words = np.empty((2, *shape, (n + 63) // 64 if q == 2 else n), dtype=_state_type(q))
                for part, row in zip(self.ints, words):
                    if q == 2:
                        _pack(part.astype(np.uint8), row)
                    else:
                        row[...] = part
            words.flags.writeable = False
            self.words = words[0], words[1]
        return self.words

    def labels(self):
        """(x, z) as int64."""
        if self.ints is None:
            q, n = self.dimension, self.shape[-1]
            module = _backend._native() if q == 2 and len(self.shape) == 1 else None
            if module is not None:
                made = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
                for row, part in zip(self.words, made):
                    module.pauli_bits_unpack(row, part)
            else:
                made = tuple((_unpack(part, n) if q == 2 else part).astype(np.int64) for part in self.words)
            for part in made:
                part.flags.writeable = False
            self.ints = made
        return self.ints

    @property
    def x(self):
        return self.labels()[0]

    @property
    def z(self):
        return self.labels()[1]

    @property
    def phase_order(self):
        return 4 if self.dimension == 2 else self.dimension

    def weyl_offset(self):
        q = self.dimension
        if q == 2 and self.ints is None and _POPCOUNT is not None:
            return _POPCOUNT(self.words[0] & self.words[1]).sum(axis=-1, dtype=np.int64) & 3
        x, z = self.labels()
        if q == 2:
            return (x & z).sum(axis=-1) & 3
        return dot(x, z, q) * ((q + 1) // 2) % q

    def weyl_phase(self):
        if self.letters is not None:
            return self.letters.copy()[()]
        return (self.phase - self.weyl_offset()) % (4 if self.dimension == 2 else self.dimension)


class _PlainCore:
    """
    What the extension's PauliCore does, for the way without it.  A string is the _Value under "_value" in its
    __dict__.  A read takes it once and a write puts a new one there, so that a string is never half written.
    """

    def _read(self):
        try:
            return self.__dict__["_value"]
        except KeyError:
            raise AttributeError("this PauliString was not made.") from None

    def _put(self, value):
        self.__dict__["_value"] = value

    def _replace(self, old, value):
        """
        Puts value in place if old is still there.  Without the extension, two writers at the same moment may still
        lose one of the two writes, but the string is always one of the values as a whole.
        """
        if self.__dict__.get("_value") is not old:
            return False
        self.__dict__["_value"] = value
        return True

    def _weyl(self):
        return None

    def _add_phase(self, exponent):
        return False

    def _held(self):
        return False

    def __len__(self) -> int:
        """The number of qudits, as in Stim.  For the number of strings see `shape`."""
        return self._read().shape[-1]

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
        return self._read().dimension

    @dimension.setter
    def dimension(self, value):
        raise AttributeError("a PauliString's dimension cannot be assigned; make a new string.")

    @property
    def phase(self) -> np.ndarray:
        return self._read().phase

    @phase.setter
    def phase(self, value):
        raise AttributeError("a PauliString's phase cannot be assigned; use p *= -1 or p /= 1j, or p.times_phase(k).")

    _dense = None


# Chosen once: a string cannot change its base class.
_native = _backend._native()
_Core = getattr(_native, "PauliCore", _PlainCore)
del _native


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
    if values.dtype == object:
        return np.asarray(values % q).astype(np.int64)      # one Python integer has no astype
    if values.dtype == np.uint64:
        return np.asarray(values % np.uint64(q)).astype(np.int64)   # NumPy before 2 makes a float of uint64 % int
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
        self._set(x, z, phase, q)

    # A string is one _Value, which the base class keeps: `_read()` gives it and `_put(value)` replaces it.  A method
    # that needs more than one part of a string takes the value once.  _set, _of_words and times_phase make strings,
    # and all others go through them.
    # A method that reads more than one part of a string takes its value once, so that what it gives is of one string
    # also while another thread writes.  Code outside takes `_now()`.
    def _now(self):
        """A single string as it is now, which no write changes; an array of strings as it is."""
        return self if self.shape else PauliString._holding(self._read())

    def _value_and_weyl(self):
        """The value and its weyl_phase, which the extension computes quickly while it holds that value."""
        v = self._read()
        made = self._weyl()
        if made is not None and self._read() is v:      # no write came between
            return v, np.int64(made)
        return v, v.weyl_phase()

    def _set_in_base(self, index, label):
        _Core.__setitem__(self, index, label)

    @staticmethod
    def _phase_of(q, phase):
        """The phase array of a string that the extension holds."""
        if q == 2:
            return _PHASES[phase]
        made = np.array(phase, dtype=np.int64)
        made.flags.writeable = False
        return made

    @staticmethod
    def _value_of(q, n, phase, x, z):
        """The value of a string that the extension holds, from bytes of its words."""
        words = tuple(np.frombuffer(part, dtype=_state_type(q)) for part in (x, z))
        return _Value(q, PauliString._phase_of(q, phase), (n,), None, words)

    def __reduce__(self):
        v = self._read()
        x, z = v.labels()
        parts = np.array(x), np.array(z), np.array(v.phase), v.dimension
        # A subclass's own attributes, those of __dict__ and those in slots, as object.__reduce__ gives them.
        own = {name: value for name, value in dict(self.__dict__).items() if name != "_value"} or None
        slots = {name: getattr(self, name) for name in copyreg._slotnames(type(self)) if hasattr(self, name)}
        return type(self)._of, parts, (own, slots) if slots else own

    def _set(self, x, z, phase, q):
        x, z, phase = x.view(), z.view(), np.asarray(phase).view()
        x.flags.writeable = z.flags.writeable = phase.flags.writeable = False
        self._put(_Value(q, phase, x.shape, (x, z), None, None))

    @classmethod
    def _holding(cls, value):
        """A new string of this value, without __new__ and __init__ of a subclass, which may need arguments."""
        made = _Core.__new__(cls)
        made.__dict__["_value"] = value
        return made

    @classmethod
    def _of(cls, x, z, phase, q):
        """From reduced int64 arrays."""
        x, z, phase = x.view(), z.view(), np.asarray(phase).view()
        x.flags.writeable = z.flags.writeable = phase.flags.writeable = False
        # Without __new__ and __init__ of a subclass, which may need arguments.
        made = _Core.__new__(cls)
        made.__dict__["_value"] = _Value(q, phase, x.shape, (x, z), None, None)
        return made

    @classmethod
    def _of_words(cls, x, z, phase, n, q=2, letters=None):
        """
        From the arrays of sdim._pauli_rows.run_rows, of shape (..., ceil(n / 64)) and uint64 for the bits at q = 2,
        else (..., n) of the smallest type.  x and z are made when they are read.
        letters is weyl_phase, if it is known.
        """
        phase = np.asarray(phase, dtype=np.int64).view()
        for part in (x, z, phase):
            part.flags.writeable = False
        made = _Core.__new__(cls)
        made.__dict__["_value"] = _Value(q, phase, (*phase.shape, n), None, (x, z), letters)
        return made

    def _as_words(self):
        """(x, z) in the form that _of_words takes, at q = 2 as rows of bits."""
        return self._read().as_words()

    def _labels(self):
        return self._read().labels()

    @property
    def _ints(self):
        """x and z as int64, or None while the string has not made them."""
        return self._read().ints

    @property
    def x(self) -> np.ndarray:
        return self._read().labels()[0]

    @x.setter
    def x(self, value):
        raise AttributeError("a PauliString's x cannot be assigned; use p[k] = v or make a new string.")

    @property
    def z(self) -> np.ndarray:
        return self._read().labels()[1]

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
        read = {}                       # a string that is there again is not read again
        strings = [read[id(s)] if id(s) in read else read.setdefault(id(s), s._read()) for s in strings]
        dimensions = {s.dimension for s in strings} | ({dimension} if dimension else set())
        if len(dimensions) != 1:
            raise ValueError(f"The strings need one dimension, not {sorted(dimensions)}.")
        if any(s.x.ndim != 1 for s in strings):
            raise ValueError("stack takes single strings.")
        q = dimensions.pop()
        n = max([s.shape[-1] for s in strings], default=num_qudits or 0)
        x, z = np.zeros((2, len(strings), n), dtype=np.int64)
        for k, s in enumerate(strings):
            x[k, :s.shape[-1]], z[k, :s.shape[-1]] = s.x, s.z
        return cls._of(x, z, np.array([int(s.phase) for s in strings], dtype=np.int64), q)

    # ----------------------------------------------------------------------------------------
    # Reading strings

    @property
    def num_qudits(self) -> int:
        return len(self)

    @property
    def shape(self) -> tuple:
        """The shape of the array of strings, () for a single one."""
        if self._held():        # without making a value of it
            return ()
        return self._read().shape[:-1]

    @property
    def phase_order(self) -> int:
        """zeta^phase_order = 1: 4 at q = 2 and q at odd q."""
        return 4 if self.dimension == 2 else self.dimension

    def _weyl_offset(self):
        return self._read().weyl_offset()

    @property
    def weyl_phase(self) -> np.ndarray:
        """The exponent of zeta in front of the Weyl operator, at q = 2 of i in front of the letters."""
        made = self._weyl()         # of a held string, without a value of the whole of it
        return self._read().weyl_phase() if made is None else np.int64(made)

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
        self._single("factors")
        x, z = self._labels()
        return {k: (int(x[k]), int(z[k])) for k in np.flatnonzero(x | z).tolist()}

    @property
    def sign(self):
        """zeta^weyl_phase as a complex number (or an array of them), at q = 2 Stim's sign."""
        phase, q = self.weyl_phase, self.dimension
        return np.array([1, 1j, -1, -1j])[phase][()] if q == 2 else np.exp(2j * np.pi * phase / q)[()]

    @property
    def weight(self):
        """On how many qudits a string is not the identity."""
        v = self._read()
        if v.ints is None and v.dimension == 2 and _POPCOUNT is not None:
            return _POPCOUNT(v.words[0] | v.words[1]).sum(axis=-1, dtype=np.int64)[()]
        x, z = v.labels()
        return ((x | z) != 0).sum(axis=-1)[()]

    def pauli_indices(self) -> list:
        """The qudits on which a single string is not the identity."""
        self._single("pauli_indices")
        x, z = self._labels()
        return np.flatnonzero(x | z).tolist()

    @property
    def is_hermitian(self):
        """Whether a string is its own adjoint.  At odd q only the identity is."""
        if self.dimension == 2:
            return (self.weyl_phase & 1) == 0
        v = self._read()
        return ((v.x | v.z) == 0).all(axis=-1)[()] & (v.phase == 0)

    def _single(self, what):
        if self.shape:
            raise ValueError(f"{what} takes a single string, and this is an array of shape {self.shape}.")

    def row(self, index) -> PauliString:
        """The string, or strings, at an index of the array."""
        v = self._read()
        if len(v.shape) == 1:
            raise IndexError("a single string has no rows.")
        index = index if isinstance(index, tuple) else (index,)
        phase = v.phase[index]
        if v.ints is None:
            return self._of_words(*(np.ascontiguousarray(part[(*index, Ellipsis, slice(None))]) for part in v.words),
                                  phase, v.shape[-1], v.dimension,
                                  None if v.letters is None else np.asarray(v.letters[index]))
        x, z = (part[(*index, Ellipsis, slice(None))] for part in v.ints)
        return self._of(x, z, phase, v.dimension)

    def __iter__(self):
        """The strings of an array.  (A single string is not a sequence of its qudits.)"""
        if not self.shape:
            raise TypeError("a single PauliString is not iterable; use its x and z.")
        return (self.row(k) for k in range(self.shape[0]))

    def _text(self, v=None):
        v = self._read() if v is None else v
        phase, q = int(v.weyl_phase()), v.dimension
        x, z = v.labels()
        if q == 2:
            return _SIGN_TEXT[phase] + "".join(_LETTERS[a + 2 * b] for a, b in zip(x.tolist(), z.tolist()))
        factors = [f"w^{phase}"] if phase else []
        for qudit in np.flatnonzero(x | z).tolist():
            a, b = int(x[qudit]), int(z[qudit])
            for letter, power in (("Y", a),) if a == b else (("X", a), ("Z", b)):
                if power:
                    factors.append(f"{letter}{qudit}" + (f"^{power}" if power != 1 else ""))
        return "*".join(factors) or "1"

    def __str__(self) -> str:
        """The form that from_text reads, one line per string."""
        return "\n".join(map(str, self)) if self.shape else self._text()

    def __repr__(self) -> str:
        v = self._read()
        shape, n = v.shape[:-1], v.shape[-1]
        if shape:
            return f"<PauliString array of shape {shape}, {n} qudits of dimension {v.dimension}>"
        return f"PauliString.from_text({self._text(v)!r}, {v.dimension}, {n})"

    def _eq_python(self, other):
        """Whether all strings are equal, with their phases."""
        if not isinstance(other, PauliString):
            return NotImplemented
        a = self._read()
        b = a if other is self else other._read()
        if a.words is not None and b.words is not None:
            return (a.dimension == b.dimension and a.shape == b.shape and same_array(a.phase, b.phase)
                    and all(map(same_array, a.words, b.words)))
        return (a.dimension == b.dimension and all(map(same_array, a.labels(), b.labels()))
                and same_array(a.phase, b.phase))

    def __hash__(self):
        v = self._read()
        x, z = v.labels()
        return hash((v.dimension, x.shape, x.tobytes(), z.tobytes(), v.phase.tobytes()))

    # ----------------------------------------------------------------------------------------
    # Algebra

    def _match(self, other):
        """The values of the two, one value where other is self."""
        a = self._read()
        b = a if other is self else other._read()
        if a.dimension != b.dimension or a.shape[-1] != b.shape[-1]:
            raise ValueError(f"strings of {a.shape[-1]} qudits of dimension {a.dimension} and of {b.shape[-1]} "
                             f"of dimension {b.dimension} do not go together.")
        return a, b

    def _mul_python(self, other) -> PauliString:
        """The operator product, with its phase.  With a number, see sdim._pauli_items."""
        if not isinstance(other, PauliString):
            return self._scaled(other)
        a, b = self._match(other)
        q, order = a.dimension, a.phase_order
        if q == 2:
            made = self._product_of_bits(a, b)
            if made is not None:
                return made
        phase = a.phase + b.phase + order // q * dot(a.z, b.x, q)
        x, z = (a.x + b.x) % q, (a.z + b.z) % q
        return self._of(x, z, phase % order, q)

    @staticmethod
    def _bits_of_both(a, b):
        """
        (the kernels or None, x, z of a, x, z of b) as rows of bits at q = 2, or None where the int64 arrays
        are the way: without the extension, if a string has no bits yet.
        """
        if a.words is None and b.words is None and a.shape[-1] < _BITS_FROM:
            return None
        module = _backend._native()
        if module is None and (_POPCOUNT is None or a.words is None or b.words is None):
            return None
        return module, *a.as_words(), *b.as_words()

    def _product_of_bits(self, a, b):
        bits = self._bits_of_both(a, b)
        if bits is None:
            return None
        _, x1, z1, x2, z2 = bits
        if _POPCOUNT is None:
            return None
        phase = (a.phase + b.phase + 2 * _POPCOUNT(z1 & x2).sum(axis=-1, dtype=np.int64)) % 4
        return self._of_words(np.asarray(x1 ^ x2), np.asarray(z1 ^ z2), phase, a.shape[-1])

    def times_phase(self, exponent) -> PauliString:
        """zeta^exponent times each string."""
        v = self._read()
        order = 4 if v.dimension == 2 else v.dimension
        phase = (v.phase + _reduce(exponent, order, "exponent")) % order
        if phase.shape == v.shape[:-1]:
            phase = np.asarray(phase)
            phase.flags.writeable = False
            made = _Core.__new__(PauliString)
            made.__dict__["_value"] = _Value(v.dimension, phase, v.shape, v.ints, v.words, None)
            return made
        shape = (*phase.shape, v.shape[-1])
        x, z = (np.broadcast_to(part, shape) for part in v.labels())
        return self._of(x, z, phase, v.dimension)

    def __neg__(self) -> PauliString:
        if self.dimension != 2:
            raise ValueError("-1 is not a power of w at odd q; use times_phase.")
        return self.times_phase(2)

    def __pow__(self, exponent) -> PauliString:
        """The power, for any integer or an array of them that broadcasts to `shape`."""
        v = self._read()
        q, order = v.dimension, v.phase_order
        # (X^x Z^z)^m = w^(m (m - 1) / 2 x z) X^(m x) Z^(m z), which has the period `order` in m.
        m = _reduce(exponent, order, "exponent")
        pairs = m * (m - 1) // 2 % q
        phase = (m * v.phase + order // q * (pairs * dot(v.x, v.z, q) % q)) % order
        m = (m % q)[..., None]
        return self._of(v.x * m % q, v.z * m % q, phase, q)

    def inverse(self) -> PauliString:
        """The inverse, which is the adjoint."""
        return self ** -1

    def commutator(self, other: PauliString):
        """The c in [0, q) with self * other = w^c other * self."""
        a, b = self._match(other)
        q = a.dimension
        bits = self._bits_of_both(a, b) if q == 2 else None
        if bits is not None:
            module, x1, z1, x2, z2 = bits
            if module is not None and x1.ndim == 1 and x2.ndim == 1:
                return np.int64(module.pauli_bits_commutator(x1, z1, x2, z2))
            if _POPCOUNT is not None:
                return (_POPCOUNT((z1 & x2) ^ (x1 & z2)).sum(axis=-1, dtype=np.int64) & 1)[()]
        return ((dot(a.z, b.x, q) - dot(a.x, b.z, q)) % q)[()]

    def _commutes_python(self, other: PauliString):
        return self.commutator(other) == 0

    def commutators(self, other: PauliString | None = None) -> np.ndarray:
        """The matrix of `commutator` of every string of one array with every string of another, or of itself."""
        other = self if other is None else other
        a, b = self._match(other)
        if len(a.shape) != 2 or len(b.shape) != 2:
            raise ValueError("commutators takes arrays of strings with one axis.")
        q = a.dimension
        return (matmul(a.z, b.x.T, q) - matmul(a.x, b.z.T, q)) % q

    def product(self) -> PauliString:
        """The product of all strings of an array with one axis, the first one on the left."""
        v = self._read()
        if len(v.shape) != 2:
            raise ValueError("product takes an array of strings with one axis.")
        q, order = v.dimension, v.phase_order
        before = np.zeros_like(v.z)
        before[1:] = np.cumsum(v.z, axis=0)[:-1] % q
        phase = v.phase.sum() + order // q * dot(before, v.x, q).sum()
        return self._of(v.x.sum(axis=0) % q, v.z.sum(axis=0) % q, np.int64(phase % order), q)

    def __add__(self, other) -> PauliString:
        """The tensor product, `other` on the qudits after those of self, as in Stim."""
        if not isinstance(other, PauliString):
            return NotImplemented
        a = self._read()
        b = a if other is self else other._read()
        if a.dimension != b.dimension:
            raise ValueError(f"strings of dimension {a.dimension} and {b.dimension} do not go together.")
        phase = (a.phase + b.phase) % a.phase_order
        parts = [np.concatenate([np.broadcast_to(one, (*phase.shape, one.shape[-1])) for one in two], axis=-1)
                 for two in ((a.x, b.x), (a.z, b.z))]
        return self._of(*parts, phase, a.dimension)

    def _through(self, circuit, inverse):
        v = self._read()
        shape, n, q = v.shape[:-1], v.shape[-1], v.dimension
        if v.phase.size == 1 and circuit.num_qudits == n and circuit.dimension == q:
            # A circuit that is used once needs no PauliRun.
            x, z, phase, letters = through_once(circuit, *(part.reshape(-1) for part in v.as_words()),
                                       int(v.phase.reshape(-1)[0]), inverse)
            phase = np.full(shape, phase, dtype=np.int64)
            letters = None if letters is None else np.full(shape, letters, dtype=np.int64)
        else:
            run = circuit if isinstance(circuit, PauliRun) else PauliRun(circuit)
            if run.num_qudits != n or run.dimension != q:
                raise ValueError(f"a circuit of {run.num_qudits} qudits of dimension {run.dimension} does not act on "
                                 f"strings of {n} of dimension {q}.")
            x, z = (part.reshape(v.phase.size, part.shape[-1]).copy() for part in v.as_words())
            phase = v.phase.reshape(-1).astype(np.uint8 if q == 2 else np.int64)
            letters = np.empty(len(phase), dtype=np.int64)
            letters = letters.reshape(shape) if run_rows(run, x, z, phase, inverse=inverse, letters=letters) else None
        x, z = (part.reshape(*shape, part.shape[-1]) for part in (x, z))
        return self._of_words(x, z, phase.reshape(shape), n, q, letters)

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
        v = self._read()
        q, n = v.dimension, v.shape[-1]
        if q ** n > 4096:
            raise ValueError(f"a matrix of {q}^{n} rows is too large.")
        k = np.arange(q, dtype=np.int64)
        matrix = np.exp(2j * np.pi * int(v.phase) / v.phase_order) * np.ones((1, 1))
        for a, b in zip(v.x.tolist(), v.z.tolist()):
            one = np.zeros((q, q), dtype=complex)
            one[(k + a) % q, k] = np.exp(2j * np.pi * (b * k % q) / q)
            matrix = np.kron(matrix, one) if endian == "big" else np.kron(one, matrix)
        return matrix
