"""
One Pauli string through a Clifford circuit: U P U^dagger or U^dagger P U, with its phase, at every
prime q.

`PauliRun` packs the gates of a circuit into one array of 64-bit words, once, and then takes any
number of strings through it.  A string costs one step per word and no memory but its own.

A string is zeta^phase X^x[0] Z^z[0] (x) X^x[1] Z^z[1] (x) ..., with zeta = i at q = 2 and
zeta = exp(2 pi i / q) at odd q.  This is how sdim's tableaus store a generator.

The words
---------
* q = 2.  The one-qubit gates in front of a CNOT are multiplied together, and a word holds the product
  on each of its two qubits: class of a (5 bits), class of b (5), a (27), b (27).  There are 24
  classes, the one-qubit Cliffords up to a global phase.  CZ and SWAP are written with CNOTs.  What is
  left at the end of the circuit is one class per qubit, `last`.  The string is a byte x + 2 z per
  qubit, and a word is one lookup in a table of 16 bytes per pair of classes.
* q > 2.  A word is one gate: its number (4 bits), a (30) and b (30).  For MUL, b is a row of
  `scalars`, the scalar and its inverse.  The string is a pair of uint32 per qudit, and no step
  depends on the size of q.

sdim._native has the same kernels (native/src/pauli_run.cpp), with equal words and results.
"""

from __future__ import annotations

import functools

import numpy as np

from . import _backend
from .circuit import operations_of
from ._lazy_jit import _kernel
from ._pauli_direct import store_words
from ._primes import isprime

# The gates of a circuit by id (see sdim.gatedata): 1 to 13 are X, X_INV, Z, Z_INV, H, H_INV, P, P_INV,
# CNOT, CNOT_INV, CZ, CZ_INV, SWAP, and 22 is MUL.  Their number in a word at q > 2 is the id - 1, and 13 for MUL.
_MUL = 22
_SKIPPED = (0, 19, 20, 21, 34, 35)      # I and the annotations
_GATE_IDS = 36
_DECISION, _PAULI_EXPECTATION = 35, 40
# Words of zeros after the last one, which the native kernel's prefetches may read.
PADDING = 16
MAX_QUBITS = 1 << 27
MAX_QUDITS = 1 << 30

_U4, _U5, _U10, _U34, _U37 = (np.uint64(v) for v in (4, 5, 10, 34, 37))
_M4, _M10, _M27, _M30 = (np.uint64(v) for v in (15, 1023, (1 << 27) - 1, (1 << 30) - 1))


# --------------------------------------------------------------------------
# The tables at q = 2


# What a gate does to the state s = x + 2 z of its qubit, as new state + 4 * phase, for s = 0 .. 3.
_ONE_QUBIT = {
    1: (0, 1, 2 + 8, 3 + 8),            # X
    3: (0, 1 + 8, 2, 3 + 8),            # Z
    5: (0, 2, 1, 3 + 8),                # H
    7: (0, 3 + 4, 2, 1 + 4),            # P
    8: (0, 3 + 12, 2, 1 + 12),          # P_INV
}
_ONE_QUBIT[2], _ONE_QUBIT[4], _ONE_QUBIT[6] = _ONE_QUBIT[1], _ONE_QUBIT[3], _ONE_QUBIT[5]
_H = 5


@functools.lru_cache(maxsize=1)
def _qubit_tables():
    """
    (compose, table, table_inv, last, last_inv), all uint8.

    compose[g, c] is the class of gate id g after class c.  table[(c_a + 32 c_b) * 16 + s_a + 4 s_b]
    is the new s_a + 4 s_b + 16 * phase after the classes and then CNOT a b, and table_inv undoes it.
    last[4 c + s] is the new s + 4 * phase after class c, and last_inv undoes it.
    """
    module = _backend._native()
    if module is None:
        result = _make_qubit_tables()
    else:
        compose, *rest = module.pauli_class_tables()
        result = compose.reshape(_GATE_IDS, 32), *rest
    for array in result:
        array.flags.writeable = False
    return result


def _make_qubit_tables():
    def after(first, second):
        return tuple((second[t & 3] & 3) | (((t >> 2) + (second[t & 3] >> 2)) & 3) << 2 for t in first)

    classes = [(0, 1, 2, 3)]
    index = {classes[0]: 0}
    compose = np.zeros((_GATE_IDS, 32), dtype=np.uint8)
    for c, action in enumerate(classes):            # grows while it runs
        for g in sorted(_ONE_QUBIT):
            image = after(action, _ONE_QUBIT[g])
            if image not in index:
                index[image] = len(classes)
                classes.append(image)
            compose[g, c] = index[image]
    actions = np.array(classes, dtype=np.int64)
    k = len(classes)
    last, last_inv = np.zeros((32, 4), dtype=np.uint8), np.zeros((32, 4), dtype=np.uint8)
    last[:k] = actions
    rows = np.arange(k)[:, None]
    last_inv[rows, actions & 3] = np.arange(4) | (-(actions >> 2) & 3) << 2

    # By c_b, c_a, s_b, s_a.
    a, b = actions[None, :, None, :], actions[:, None, :, None]
    xa, za, xb, zb = a & 1, a >> 1 & 1, b & 1, b >> 1 & 1
    phase = ((a >> 2) + (b >> 2)) & 3
    new = xa | (za ^ zb) << 1 | (xb ^ xa) << 2 | zb << 3
    table = np.zeros((32, 32, 16), dtype=np.uint8)
    table[:k, :k] = (new | phase << 4).reshape(k, k, 16)
    table_inv = np.zeros((32, 32, 16), dtype=np.uint8)
    old = np.broadcast_to(np.arange(16), (k, k, 16))
    cb, ca = np.ogrid[:k, :k]
    table_inv[cb[..., None], ca[..., None], new.reshape(k, k, 16)] = old | (-phase.reshape(k, k, 16) & 3) << 4
    return compose, table.reshape(-1), table_inv.reshape(-1), last.reshape(-1), last_inv.reshape(-1)


# --------------------------------------------------------------------------
# Packing


@_kernel
def _pack_qubits(ends, gates, qudits, targets, n, compose, words, last):
    """
    Fills words and last (zeros) for q = 2.  Returns the number of words, or -1 - i when operation i
    has an index outside [-n, n) or the same qubit twice.
    """
    count = 0
    start = 0
    for row in range(ends.shape[0]):
        g = gates[row]
        end = ends[row]
        if g == 22 or g == 0 or g > 13:
            start = end
            continue
        for i in range(start, end):
            a = qudits[i]
            if a < 0:
                a += n
            if a < 0 or a >= n:
                return -1 - i
            if g < 9:
                last[a] = compose[g, last[a]]
                continue
            b = targets[i]
            if b < 0:
                b += n
            if b < 0 or b >= n or a == b:
                return -1 - i
            if g == 11 or g == 12:
                last[b] = compose[5, last[b]]
            for turn in range(3 if g == 13 else 1):
                words[count] = (np.uint64(last[a]) | np.uint64(last[b]) << _U5 | np.uint64(a) << _U10
                                | np.uint64(b) << _U37)
                count += 1
                last[a] = 0
                last[b] = 0
                a, b = b, a
            if g == 11 or g == 12:
                last[a] = compose[5, 0]     # a and b were exchanged after the word
        start = end
    return count


@_kernel
def _pack_qudits(ends, gates, qudits, targets, rows, n, words):
    """_pack_qubits for q > 2.  rows[r] is the row of `scalars` of row r, a MUL."""
    count = 0
    start = 0
    for row in range(ends.shape[0]):
        g = gates[row]
        end = ends[row]
        if g == 0 or (g > 13 and g != 22):
            start = end
            continue
        for i in range(start, end):
            a = qudits[i]
            if a < 0:
                a += n
            if a < 0 or a >= n:
                return -1 - i
            b = a
            if g == 22:
                b = rows[row]
            elif g >= 9:
                b = targets[i]
                if b < 0:
                    b += n
                if b < 0 or b >= n or a == b:
                    return -1 - i
            words[count] = np.uint64(13 if g == 22 else g - 1) | np.uint64(a) << _U4 | np.uint64(b) << _U34
            count += 1
        start = end
    return count


# --------------------------------------------------------------------------
# Running


@_kernel
def _run_qubits(words, count, last, table, last_table, state, inverse):
    """
    Takes state (one byte x + 2 z per qubit) through the words and returns the phase it gains, mod 4.
    With inverse, backwards, and table and last_table are the inverse ones.
    """
    phase = 0
    if inverse:
        for a in range(state.shape[0]):
            t = np.int64(last_table[4 * np.int64(last[a]) + state[a]])
            state[a] = t & 3
            phase += t >> 2
    for i in range(count):
        w = words[count - 1 - i if inverse else i]
        a = np.int64((w >> _U10) & _M27)
        b = np.int64(w >> _U37)
        t = np.int64(table[(np.int64(w & _M10) << 4) + 4 * np.int64(state[b]) + state[a]])
        state[a] = t & 3
        state[b] = (t >> 2) & 3
        phase += t >> 4
    if not inverse:
        for a in range(state.shape[0]):
            t = np.int64(last_table[4 * np.int64(last[a]) + state[a]])
            state[a] = t & 3
            phase += t >> 2
    return phase & 3


@_kernel
def _run_qudits(words, count, scalars, state, q, inverse):
    """
    Takes state ((n, 2) uint32, x and z) through the words and returns the phase it gains, mod q.
    With inverse, backwards and through the inverse gates.
    """
    # The phases to add and to subtract, as sums of low and high halves.
    low0 = high0 = low1 = high1 = 0
    for i in range(count):
        w = words[count - 1 - i if inverse else i]
        g = np.int64(w & _M4)
        a = np.int64((w >> _U4) & _M30)
        b = np.int64(w >> _U34)
        x = np.int64(state[a, 0])
        z = np.int64(state[a, 1])
        minus = g & 1
        if inverse:
            minus ^= 1
        p = 0
        if g < 2:                       # X: phase -z
            p = z
            minus ^= 1
        elif g < 4:                     # Z: phase x
            p = x
        elif g < 6:                     # H: (x, z) -> (-z, x), phase -x z, and its inverse
            p = x * z
            if minus:
                state[a, 0] = z
                state[a, 1] = q - x if x else 0
            else:
                state[a, 0] = q - z if z else 0
                state[a, 1] = x
            minus = 1
        elif g < 8:                     # P: z + x, phase x (x - 1) / 2
            p = x * (x - 1) // 2
            z = z - x if minus else z + x - q
            state[a, 1] = z + q if z < 0 else z
        elif g < 10:                    # CNOT: x_b + x_a, z_a - z_b
            xb = np.int64(state[b, 0])
            zb = np.int64(state[b, 1])
            if minus:
                xb -= x
                z += zb - q
            else:
                xb += x - q
                z -= zb
            state[b, 0] = xb + q if xb < 0 else xb
            state[a, 1] = z + q if z < 0 else z
        elif g < 12:                    # CZ: z_a + x_b, z_b + x_a, phase x_a x_b
            xb = np.int64(state[b, 0])
            zb = np.int64(state[b, 1])
            p = x * xb
            if minus:
                z -= xb
                zb -= x
            else:
                z += xb - q
                zb += x - q
            state[a, 1] = z + q if z < 0 else z
            state[b, 1] = zb + q if zb < 0 else zb
        elif g == 12:                   # SWAP
            state[a, 0] = state[b, 0]
            state[a, 1] = state[b, 1]
            state[b, 0] = x
            state[b, 1] = z
        else:                           # MUL: c x, z / c
            c = scalars[b, 1 if inverse else 0]
            d = scalars[b, 0 if inverse else 1]
            state[a, 0] = x * c % q
            state[a, 1] = z * d % q
        if minus:
            low1 += p & 0xFFFFFFFF
            high1 += p >> 32
        else:
            low0 += p & 0xFFFFFFFF
            high0 += p >> 32
        if (i & 0xFFFFF) == 0xFFFFF:
            low0 %= q
            high0 %= q
            low1 %= q
            high1 %= q
    unit = (1 << 32) % q
    return (high0 % q * unit % q + low0 % q - high1 % q * unit % q - low1 % q) % q


# --------------------------------------------------------------------------
# The class


def _with_known_annotations(gates):
    """The gate ids with PAULI_EXPECTATION, which lies past the kernels' tables, as DECISION: both do nothing."""
    declared = gates == _PAULI_EXPECTATION
    return np.where(declared, _DECISION, gates) if declared.any() else gates


def _operations(circuit):
    """(ends, gate ids, qudits, targets) as int64 arrays, one end and id per row, and row -> params."""
    operations = operations_of(circuit)
    if _backend.is_store(operations):
        arrays = operations.block_arrays()
        if arrays is not None:
            ends, gates, _, params, _, qudits, targets, _ = arrays
            return ends, _with_known_annotations(gates), qudits, targets, params.__getitem__
    operations = circuit.operations
    size = len(operations)
    gates = np.fromiter((op.gate_id for op in operations), np.int64, size)
    qudits = np.fromiter((op.qudit_index or 0 for op in operations), np.int64, size)
    targets = np.fromiter((op.target_index or 0 for op in operations), np.int64, size)
    return (np.arange(1, size + 1, dtype=np.int64), _with_known_annotations(gates), qudits, targets,
            lambda i: operations[i].params)


def mul_scalar(params, q: int) -> int:
    """The scalar of a MUL mod q, from its parameters."""
    value = (params or {}).get("a", (params or {}).get("scalar"))
    if value is None:
        raise ValueError("Multiplication gate requires an 'a' parameter.")
    scalar = int(value) % q
    if scalar == 0:
        raise ValueError(f"Scalar {scalar} is not coprime with the dimension {q}.")
    return scalar


class PauliRun:
    """
    The gates of a circuit, packed for one Pauli string at a time (see the module docstring).

    Attributes:
        num_qudits, dimension (int): Those of the circuit.
        phase_order (int): The phases are mod this number, 4 at q = 2 and q at odd q.
        words (np.ndarray): uint64, `count` words and PADDING zeros.
        last (np.ndarray): At q = 2, the class of each qubit after the words (uint8), else None.
        scalars (np.ndarray): At q > 2, (scalar, inverse) of each MUL (int64), else None.
    """

    def __init__(self, circuit, *, backend: str = "auto"):
        """
        Args:
            circuit (Circuit): A circuit of Clifford gates.  DETECTOR, LOGICAL_OBSERVABLE, TICK and the other
                annotations are skipped.  The circuit is read once, and later changes to it have no effect.
            backend (str): "auto", "native" or "numba" (see sdim._backend).  The results are equal.

        Raises:
            ValueError: If the dimension is not a prime below 2**31, the circuit has a measurement, a
                reset, noise or a gate that the tableau cannot run, a qudit index is out of range, or
                there are more than MAX_QUBITS qubits (MAX_QUDITS qudits at q > 2).
        """
        n, q = self._start(int(circuit.num_qudits), int(circuit.dimension), backend)
        made = store_words(circuit, n, q, backend)
        if made is not None:
            self.words, self.count, self.last, self.scalars = made
            return
        self._pack(*_operations(circuit), circuit)

    def _start(self, n, q, backend):
        if not (q == 2 or 2 < q < 2 ** 31 and isprime(q)):
            raise ValueError(f"A Pauli string needs a prime dimension below 2**31 here, not {q}.")
        limit = MAX_QUBITS if q == 2 else MAX_QUDITS
        if n > limit:
            raise ValueError(f"A Pauli string can have at most {limit} qudits at dimension {q}, not {n}.")
        self.num_qudits, self.dimension = n, q
        self.phase_order = 4 if q == 2 else q
        self._backend = backend
        return n, q

    @classmethod
    def _of_gates(cls, n, q, gates, qudits, targets):
        """From int64 arrays of gate ids 1 to 13 and of valid qudits, one gate each, without a Circuit."""
        made = object.__new__(cls)
        made._start(n, q, "auto")
        made._pack(np.arange(1, len(gates) + 1, dtype=np.int64), gates, qudits, targets, None, None)
        return made

    def _pack(self, ends, gates, qudits, targets, params, circuit):
        """words, count, last and scalars from the arrays of _operations."""
        n, q = self.num_qudits, self.dimension
        self._check_gates(gates, circuit)
        sizes = np.diff(ends, prepend=np.int64(0))
        kernels = self._kernels()
        self.last = self.scalars = None
        if q == 2:
            capacity = int(sizes[(gates >= 9) & (gates <= 12)].sum() + 3 * sizes[gates == 13].sum())
            self.words = np.zeros(capacity + PADDING, dtype=np.uint64)
            self.last = np.zeros(n, dtype=np.uint8)
            for row in np.flatnonzero(gates == _MUL):
                mul_scalar(params(int(row)), q)
            count = kernels[0](ends, gates, qudits, targets, n, _qubit_tables()[0], self.words, self.last)
        else:
            capacity = int(sizes[((gates >= 1) & (gates <= 13)) | (gates == _MUL)].sum())
            self.words = np.zeros(capacity + PADDING, dtype=np.uint64)
            rows = np.zeros(len(gates), dtype=np.int64)
            pairs = {}
            for row in np.flatnonzero(gates == _MUL):
                rows[row] = pairs.setdefault(mul_scalar(params(int(row)), q), len(pairs))
            self.scalars = np.array([(c, pow(c, -1, q)) for c in pairs], dtype=np.int64).reshape(-1, 2)
            count = kernels[1](ends, gates, qudits, targets, rows, n, self.words)
        if count < 0:
            i = -1 - count
            row = int(np.searchsorted(ends, i, side="right"))
            pair = f" and {int(targets[i])}" if 9 <= gates[row] <= 13 else ""
            raise ValueError(f"Operation {i} ({circuit.gate_data.get_gate_name(int(gates[row]))}) acts on qudit "
                             f"{int(qudits[i])}{pair}, which a circuit of {n} qudits does not allow.")
        self.count = int(count)

    @staticmethod
    def _check_gates(gates, circuit):
        allowed = np.zeros(_GATE_IDS, dtype=bool)
        allowed[1:14] = True
        allowed[[*_SKIPPED, _MUL]] = True
        known = (gates >= 0) & (gates < _GATE_IDS)
        bad = ~(known & allowed[np.where(known, gates, 0)])
        if bad.any():
            row = int(np.argmax(bad))
            name = circuit.gate_data.get_gate_name(int(gates[row]))
            raise ValueError(f"A Pauli string can only go through Clifford gates, and the circuit has {name}.")

    def _kernels(self):
        module = _backend._choose(self._backend)
        if module is None:
            return _pack_qubits, _pack_qudits, _run_qubits, _run_qudits
        return module.pauli_pack_qubits, module.pauli_pack_qudits, module.pauli_run_qubits, module.pauli_run_qudits

    def run(self, state: np.ndarray, *, inverse: bool = False) -> int:
        """
        Takes a string through the circuit in place and returns the phase it gains.

        Args:
            state (np.ndarray): C-contiguous.  At q = 2 uint8 of shape (n,), x + 2 z, else uint32 of shape
                (n, 2), x and z.  All reduced mod q, which is not checked here.
            inverse (bool): U^dagger P U instead of U P U^dagger.

        Returns:
            int: The phase to add, in [0, phase_order).
        """
        n, q = self.num_qudits, self.dimension
        shape, dtype = ((n,), np.uint8) if q == 2 else ((n, 2), np.uint32)
        if (type(state) is not np.ndarray or state.shape != shape or state.dtype != dtype
                or not state.flags.c_contiguous or not state.flags.writeable):
            raise ValueError(f"state must be a writeable C-contiguous {dtype.__name__} array of shape {shape}.")
        kernels = self._kernels()
        if q == 2:
            _, table, table_inv, last, last_inv = _qubit_tables()
            tables = (table_inv, last_inv) if inverse else (table, last)
            return int(kernels[2](self.words, self.count, self.last, *tables, state, inverse))
        return int(kernels[3](self.words, self.count, self.scalars, state, q, inverse))

    def _conjugate(self, x, z, phase, inverse):
        n, q = self.num_qudits, self.dimension
        x, z = np.asarray(x), np.asarray(z)
        for name, part in (("x", x), ("z", z)):
            whole = part.dtype.kind in "iub" or (
                part.dtype == object and all(isinstance(v, (int, np.integer, np.bool_)) for v in part.flat))
            if part.shape != (n,) or not whole:
                raise ValueError(f"{name} must hold {n} integers.")
        # Python integers beyond 64 bits come as objects.
        x, z = ((part % q).astype(np.int64) if part.dtype == object else part for part in (x, z))
        if q == 2:
            state = (x & 1).astype(np.uint8) | (z & 1).astype(np.uint8) << 1
        else:
            state = np.empty((n, 2), dtype=np.uint32)
            state[:, 0] = x.astype(np.int64) % q if x.dtype != np.uint64 else x % np.uint64(q)
            state[:, 1] = z.astype(np.int64) % q if z.dtype != np.uint64 else z % np.uint64(q)
        phase = (int(phase) + self.run(state, inverse=inverse)) % self.phase_order
        if q == 2:
            return (state & 1).astype(np.int64), (state >> 1).astype(np.int64), phase
        return state[:, 0].astype(np.int64), state[:, 1].astype(np.int64), phase

    def after(self, x, z, phase: int = 0) -> tuple:
        """
        (x, z, phase) of U P U^dagger, for the string P = zeta^phase X^x Z^z in front of the circuit U.

        Args:
            x, z (array-like): The exponents of each qudit, any integers.
            phase (int): The exponent of zeta.

        Returns:
            tuple: x and z as int64 arrays in [0, q), and phase in [0, phase_order).
        """
        return self._conjugate(x, z, phase, False)

    def before(self, x, z, phase: int = 0) -> tuple:
        """(x, z, phase) of U^dagger P U, the string in front of the circuit that becomes P after it."""
        return self._conjugate(x, z, phase, True)
