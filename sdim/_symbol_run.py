"""
One run of a Clifford circuit with its random outcomes kept as symbols, and shots from it.

Every record of a noiseless circuit is an affine form mod q in the records that are random:

    record r = constant[r] + sum of coef[k] * u[symbol[k]] for k in start[r] .. start[r + 1]

The symbols u[0], u[1], ... are independent and uniform in [0, q), and each is a random record,
in the order of the records.  random[r] is the symbol of record r, or -1 when the records before it
fix it.  `SymbolRun` finds the forms in one run, and `sample` draws the symbols and adds up the forms.
The symbols of the shots are the fills of docs/design/measurement-records.md, so that the shots are those that
`sdim._measurement_records` has under the same key.
sdim/tableau/SYMBOLIC.md has the method.

sdim._native has the same kernels (native/src/symbol_run.cpp and symbol_shots.cpp), with equal results.
Its columns are packed and sparse, those of the numba kernel here are plain arrays of 4 n^2 entries.
"""

from __future__ import annotations

from math import ceil

import numpy as np

from . import _backend
from ._lazy_jit import _kernel, thread_count
from ._pauli_direct import _store
from ._pauli_run import _MUL, _SKIPPED, _GATE_IDS, _operations, mul_scalar
from ._primes import isprime
from ._signals import raised_by_signal_handler, whole_tuple
from .circuit import operations_of
from .gatedata import IDENTITY_ERROR_IDS, SKIPPED_ANNOTATION_IDS, feedback_label

_M, _M_X, _RESET, _N1, _N2, _FEEDBACK = 14, 15, 16, 17, 18, 33
# Shots per block, which shares its generators.
BLOCK = 512
_SHOTS_END = 2 ** 63 - BLOCK
# A run with fewer qudits has no work that is worth a second thread (native/threads-in-one-run.md).
_THREADS_FROM = 750
# With fewer qudits the column shot, which takes the random outcomes as values, is faster than a run with symbols.
_SYMBOLS_FROM = 256

# one_shot keeps the forms at this call, if they have at most so many terms.  A term takes 4 bytes at q = 2 and 8
# above, and a gate of the circuit takes at least 16.
_KEEP_FROM = 4
_KEPT_TERMS = 1 << 16
_KEPT_TERMS_PER_GATE = 4
# If they have more, call _FRAME_FROM makes a frame at q = 2.  It stops after the time of _FRAME_SHOTS shots, and knows then how
# many shots the whole frame takes, about.  The call with that number makes it, 2 _FRAME_FROM at the earliest, so that the
# frame takes about as long as the calls before it.  A frame may keep _FRAME_BYTES, or twice the arrays of the circuit, or
# n^2 / 2 bytes up to _FRAME_MOST: the full tableau of a run takes about as much at each call.
_FRAME_FROM = 8
_FRAME_SHOTS = 4
_FRAME_BYTES = 1 << 22
_FRAME_MOST = 1 << 26
_ERRORS = ("", "acts on qudit {a}{b}, which a circuit of {n} qudits does not allow",
           "acts on qudit {a} twice", "reads a record that is not there yet")


class TooManyTerms(ValueError):
    """The records of a run have more terms than its caller allows."""


# --------------------------------------------------------------------------
# The run.  Column d is a[d] and b[d], the exponents of X and Z, with its phase kappa[d]: of i at q = 2, and
# that of the Weyl operator at odd q.  slot[a] is the column of Z_a and slot[n + a] that of X_a.


@_kernel
def _inverse(a, q):
    t, new_t, r, new_r = 0, 1, q, a
    while new_r != 0:
        k = r // new_r
        t, new_t = new_t, t - k * new_t
        r, new_r = new_r, r - k * new_r
    return t % q


@_kernel
def _add_row(d, s, c, q):
    """d += c s mod q."""
    if c == 1:
        for i in range(d.shape[0]):
            v = np.int64(d[i]) + np.int64(s[i])
            d[i] = v - q if v >= q else v
    elif c == q - 1:
        for i in range(d.shape[0]):
            v = np.int64(d[i]) - np.int64(s[i])
            d[i] = v + q if v < 0 else v
    elif c != 0:
        for i in range(d.shape[0]):
            if s[i] != 0:
                d[i] = (np.int64(d[i]) + c * np.int64(s[i])) % q


@_kernel
def _parity(a, b):
    t = np.uint8(0)
    for i in range(a.shape[0]):
        t ^= np.uint8(a[i] & b[i])
    return np.int64(t)


@_kernel
def _multiply(a, b, kappa, d, e, minus, q):
    """Column d times column e or its inverse."""
    if q == 2:
        kappa[d] = (kappa[d] + kappa[e] + 2 * _parity(b[d], a[e])) & 3
    else:
        kappa[d] = (kappa[d] - kappa[e] if minus else kappa[d] + kappa[e]) % q
    c = q - 1 if minus else 1
    _add_row(a[d], a[e], c, q)
    _add_row(b[d], b[e], c, q)


@_kernel
def _power(a, b, kappa, d, c, q):
    if c == 1:
        return
    kappa[d] = kappa[d] * c % q
    for i in range(a.shape[1]):
        a[d, i] = np.int64(a[d, i]) * c % q
        b[d, i] = np.int64(b[d, i]) * c % q


@_kernel
def _add_forms(forms, constants, column, c, row, constant, q):
    """f += c * (row, constant) * column."""
    for i in range(column.shape[0]):
        if column[i] != 0:
            by = c * np.int64(column[i]) % q
            _add_row(forms[i], row, by, q)
            constants[i] = (constants[i] + by * constant) % q


@_kernel
def _collapse(a, b, kappa, forms, constants, column, partner, p, s, work, q):
    """The outcome of the column becomes the symbol s, with row p as the pivot."""
    n = a.shape[1]
    g = np.int64(a[column, p])
    to_one = _inverse(g, q)
    minus = q - to_one
    from_a, from_b = work[0], work[1]
    for i in range(n):
        from_a[i] = a[column, i]
        from_b[i] = b[column, i]
    turn = np.int64(from_b[p])
    from_a[p] = 0
    from_b[p] = 0
    own = 0
    if q == 2:
        own = _parity(from_a, from_b)
        turn ^= own
    row = forms[p].copy()
    _add_forms(forms, constants, from_a, minus, row, constants[p], q)
    for d in range(2 * n):
        w = minus if d == partner else 0
        at = np.int64(a[d, p])
        if at == 0 and b[d, p] == 0 and w == 0:
            continue
        if at != 0:
            if q == 2:
                kappa[d] = (kappa[d] + 2 * (_parity(from_b, a[d]) ^ own ^ w) + 3 * turn) & 3
            by = at * minus % q
            _add_row(a[d], from_a, by, q)
            _add_row(b[d], from_b, by, q)
        a[d, p] = w
        b[d, p] = (q - at) % q
    for j in range(forms.shape[1]):
        forms[p, j] = 0
    forms[p, s] = minus
    constants[p] = to_one * (kappa[column] >> 1 if q == 2 else kappa[column]) % q


@_kernel
def _repack(forms, names, used, extra):
    """
    The first `used` columns of the forms without those that are zero, and with zero columns for the symbols of
    extra, which ascend as the names do.  Returns (forms, names, used), at most half full.
    """
    n = forms.shape[0]
    filled = np.zeros(used, dtype=np.bool_)
    for i in range(n):
        for j in range(used):
            filled[j] |= forms[i, j] != 0
    room = 64
    while room < 2 * (filled.sum() + extra.shape[0]):
        room *= 2
    made = np.zeros((n, room), dtype=forms.dtype)
    called = np.zeros(room, dtype=np.int32)
    count = j = k = 0
    while j < used or k < extra.shape[0]:
        if k == extra.shape[0] or (j < used and names[j] < extra[k]):
            if filled[j]:
                called[count] = names[j]
                made[:, count] = forms[:, j]
                count += 1
            j += 1
            continue
        called[count] = extra[k]
        if j < used and names[j] == extra[k]:
            made[:, count] = forms[:, j]
            j += 1
        k += 1
        count += 1
    return made, called, count


@_kernel
def _run(ends, gates, qudits, targets, first, second, n, q, resets, a, b, records, most_terms):
    """
    Runs the circuit on the columns a and b, zeros of shape (2 n, n).  records is the number of M, M_X and
    RESET.  Returns (error, operation, constant, start, symbol, coef, random), with arrays that may be longer.
    """
    constant = np.zeros(records, dtype=np.int64)
    start = np.zeros(records + 1, dtype=np.int64)
    random = np.full(records, -1, dtype=np.int32)
    measured = np.zeros(records, dtype=np.int64)
    symbol = np.zeros(64, dtype=np.int32)
    coef = np.zeros(64, dtype=np.int64)
    hidden = np.zeros(records + 1, dtype=np.bool_)
    count = numbered = symbols = 0
    any_hidden = False
    kappa = np.zeros(2 * n, dtype=np.int64)
    slot = np.arange(2 * n)
    constants = np.zeros(n, dtype=np.int64)
    work = np.zeros((2, n), dtype=a.dtype)
    # Column j of the forms is symbol names[j], in ascending order, for j < used.  When the columns are full, those
    # that no form needs any more go, so that a step does not take longer with the number of rounds.
    forms = np.zeros((n, 64), dtype=a.dtype)
    names = np.zeros(64, dtype=np.int32)
    used = 0
    outcome = np.zeros(64, dtype=a.dtype)
    for i in range(n):
        b[i, i] = 1
        a[n + i, i] = 1
    begin = 0
    for row in range(ends.shape[0]):
        g = gates[row]
        end = ends[row]
        if not (1 <= g <= 16 or g == 22 or g == 33):
            begin = end
            continue
        for i in range(begin, end):
            z = qudits[i]
            if z < 0:
                z += n
            if z < 0 or z >= n:
                return 1, i, constant, start, symbol, coef, random, 0, 0
            x = n + z
            t = 0
            if 9 <= g <= 13:
                t = targets[i]
                if t < 0:
                    t += n
                if t < 0 or t >= n:
                    return 1, i, constant, start, symbol, coef, random, 0, 0
                if t == z:
                    return 2, i, constant, start, symbol, coef, random, 0, 0
            if g <= 4:
                d = slot[z] if g <= 2 else slot[x]
                by = 1 if g == 1 or g == 4 else q - 1
                kappa[d] = (kappa[d] + 2) & 3 if q == 2 else (kappa[d] + by) % q
            elif g <= 6 or g == 15:
                slot[z], slot[x] = slot[x], slot[z]
                if q != 2:
                    _power(a, b, kappa, slot[x] if g == 5 else slot[z], q - 1, q)
            elif g <= 8:
                d = slot[x]
                _multiply(a, b, kappa, d, slot[z], g == 7, q)
                if q == 2:
                    kappa[d] = (kappa[d] + (3 if g == 7 else 1)) & 3
                else:
                    kappa[d] = (kappa[d] + ((q + 1) // 2 if g == 7 else (q - 1) // 2)) % q
            elif g <= 10:
                _multiply(a, b, kappa, slot[t], slot[z], g == 10, q)
                _multiply(a, b, kappa, slot[x], slot[n + t], g == 9, q)
            elif g <= 12:
                _multiply(a, b, kappa, slot[x], slot[t], g == 11, q)
                _multiply(a, b, kappa, slot[n + t], slot[z], g == 11, q)
            elif g == 13:
                slot[z], slot[t] = slot[t], slot[z]
                slot[x], slot[n + t] = slot[n + t], slot[x]
            elif g == 22:
                if q != 2:
                    _power(a, b, kappa, slot[z], first[row], q)
                    _power(a, b, kappa, slot[x], second[row], q)
            elif g == 33:
                k = targets[i]
                if k < 0 or k >= numbered:
                    return 3, i, constant, start, symbol, coef, random, 0, 0
                lo, hi = start[measured[k]], start[measured[k] + 1]
                for again in range(2):
                    outcome[:] = 0
                    j = 0
                    for at in range(lo, hi):
                        while j < used and names[j] < symbol[at]:
                            j += 1
                        if j == used or names[j] != symbol[at]:
                            break
                        outcome[j] = coef[at]
                    else:
                        break
                    forms, names, used = _repack(forms, names, used, symbol[lo:hi])
                    outcome = np.zeros(forms.shape[1], dtype=a.dtype)
                value = constant[measured[k]]
                _add_forms(forms, constants, a[slot[x]], first[row], outcome, value, q)
                _add_forms(forms, constants, a[slot[z]], second[row], outcome, value, q)
            if not 14 <= g <= 16:
                continue

            # The measurement of Z.
            keep = g != 16 or resets
            if used == forms.shape[1]:
                forms, names, used = _repack(forms, names, used, symbol[:0])
                outcome = np.zeros(forms.shape[1], dtype=a.dtype)
            d = slot[z]
            p = 0
            while p < n and a[d, p] == 0:
                p += 1
            new = -1
            if p < n:
                new = symbols
                hidden[new] = not keep
                any_hidden |= not keep
                symbols += 1
                names[used] = new
                used += 1
                _collapse(a, b, kappa, forms, constants, d, slot[x], p, used - 1, work, q)
            else:
                value = kappa[d] >> 1 if q == 2 else kappa[d]
                outcome[:] = 0
                for j in range(n):
                    if b[d, j] != 0:
                        by = np.int64(b[d, j])
                        _add_row(outcome, forms[j], by, q)
                        value = (value + by * constants[j]) % q
                if keep and any_hidden:
                    h = -1
                    for j in range(used):
                        if outcome[j] != 0 and hidden[names[j]]:
                            h = j
                    if h >= 0:
                        # The hidden symbol h becomes h + (new - outcome) / c everywhere.
                        new = symbols
                        symbols += 1
                        names[used] = new
                        used += 1
                        by = _inverse(np.int64(outcome[h]), q)
                        for j in range(n):
                            v = np.int64(forms[j, h])
                            if v != 0:
                                v = v * by % q
                                _add_row(forms[j], outcome, q - v, q)
                                forms[j, used - 1] = v
                                constants[j] = (constants[j] - v * value) % q
            if new >= 0:
                outcome[:] = 0
                outcome[used - 1] = 1
                value = 0
            if keep:
                constant[count] = value
                random[count] = new
                terms = start[count]
                if terms + used > symbol.shape[0]:
                    size = 2 * (terms + used)
                    more = np.zeros(size, dtype=np.int32)
                    more[:terms] = symbol[:terms]
                    symbol = more
                    many = np.zeros(size, dtype=np.int64)
                    many[:terms] = coef[:terms]
                    coef = many
                for j in range(used):
                    if outcome[j] != 0:
                        symbol[terms] = names[j]
                        coef[terms] = outcome[j]
                        terms += 1
                if terms > most_terms:
                    return 4, i, constant, start, symbol, coef, random, 0, 0
                if g != 16:
                    measured[numbered] = count
                    numbered += 1
                count += 1
                start[count] = terms
            if g == 15:
                slot[z], slot[x] = slot[x], slot[z]
                if q != 2:
                    _power(a, b, kappa, slot[x], q - 1, q)
            elif g == 16:
                _add_forms(forms, constants, a[slot[x]], q - 1, outcome, value, q)
        begin = end
    if any_hidden:
        # The symbols that records are, in the order of these records.
        number = np.zeros(symbols, dtype=np.int32)
        seen = 0
        for j in range(symbols):
            number[j] = seen
            seen += not hidden[j]
        for j in range(start[count]):
            symbol[j] = number[symbol[j]]
        for j in range(count):
            if random[j] >= 0:
                random[j] = number[random[j]]
        symbols = seen
    return 0, 0, constant, start, symbol, coef, random, count, symbols


# --------------------------------------------------------------------------
# Shots.

def _shots(q, key, first, last, symbols, constant, start, symbol, coef, out, packed):
    """The numba twin of symbol_shots.cpp."""
    from ._measurement_records_kernel import _fills
    from .frame_packed import write

    for at in range(first // 64 * 64, last, BLOCK):
        lo, hi = max(first, at), min(last, at + BLOCK)
        groups = (hi - at + 63) // 64
        drawn = np.empty((symbols, groups if q == 2 else 64 * groups), dtype=np.uint64 if q == 2 else np.int64)
        _fills(*map(np.uint64, key), at // 64, np.full(symbols, q, dtype=np.int64), _digit_words(q), q, drawn)
        made = np.empty((len(constant), drawn.shape[1]), dtype=drawn.dtype)
        if q == 2:
            _bit_sums(constant, start, symbol, drawn, made)
            rows = np.empty((hi - at, out.shape[1]), dtype=out.dtype)
            write(made, made, 2, np.zeros(len(constant), dtype=np.int64), hi - at, rows, packed)
            out[lo - first:hi - first] = rows[lo - at:]
        else:
            _value_sums(constant, start, symbol, coef, drawn, q, made)
            out[lo - first:hi - first] = made[:, lo - at:hi - at].T


@_kernel(nogil=True)
def _bit_sums(constant, start, symbol, drawn, made):
    for r in range(made.shape[0]):
        made[r] = ~np.uint64(0) if constant[r] else np.uint64(0)
        for k in range(start[r], start[r + 1]):
            for w in range(made.shape[1]):
                made[r, w] ^= drawn[symbol[k], w]


@_kernel(nogil=True)
def _value_sums(constant, start, symbol, coef, drawn, q, made):
    for r in range(made.shape[0]):
        made[r] = constant[r]
        for k in range(start[r], start[r + 1]):
            _add_row(made[r], drawn[symbol[k]], coef[k], q)


def _digit_words(q):
    """The words that hold the values of a symbol for 64 shots."""
    from ._frame_draws import fill_words
    from ._poisson_plan import values_per_word

    return 1 if q == 2 else fill_words(values_per_word(q))


def stream_key(seed: int) -> tuple:
    """The two words that the generators of the shots start from, as sdim._measurement_records makes them."""
    module = _backend._native()
    if module is not None:
        return module.seed_stream_key(seed)
    from ._tasks import _stream_key

    return _stream_key(seed)


def circuit_arrays(circuit, *, noise: bool = True) -> tuple:
    """
    (ends, gates, qudits, targets, first, second) of a circuit as int64 arrays, for SymbolRun.  Row i has the
    operations ends[i - 1] .. ends[i].  The target of a FEEDBACK is its record, counted from the start.  first and
    second are the scalar of a MUL and its inverse, or the exponents of X and Z of a FEEDBACK.

    With noise=False, N1 and N2 count as I.  Otherwise they are refused, as other gates that do not fit.
    """
    q = int(circuit.dimension)
    ends, gates, qudits, targets, params = _operations(circuit)
    if len(gates) and gates.max() >= _GATE_IDS:       # annotations with a higher number do nothing, as an I
        gates = np.where(np.isin(gates, SKIPPED_ANNOTATION_IDS + IDENTITY_ERROR_IDS), 0, gates)
    special = _check_gates(gates, circuit, noise)
    first, second = np.zeros((2, len(gates)), dtype=np.int64)
    if not special:
        return ends, gates, qudits, targets, first, second
    sizes = np.diff(ends, prepend=np.int64(0))
    for row in np.flatnonzero(gates == _MUL):
        first[row] = mul_scalar(params(int(row)), q)
        second[row] = pow(int(first[row]), -1, q)
    rows = np.flatnonzero(gates == _FEEDBACK)
    if len(rows):
        targets = targets.copy()
        before = np.cumsum(np.where((gates == _M) | (gates == _M_X), sizes, 0))
        for row in rows:
            record = int(params(int(row))["rec"])
            targets[ends[row] - sizes[row]:ends[row]] = record + (before[row] if record < 0 else 0)
            first[row], second[row] = (v % q for v in feedback_label(params(int(row))["pauli"], q))
    if noise:
        return ends, gates, qudits, targets, first, second
    left = np.where((gates == _N1) | (gates == _N2), 0, gates)
    return ends, left, qudits, targets, first, second


class SymbolRun:
    """
    The records of a noiseless Clifford circuit as affine forms (see the module docstring).

    Attributes:
        num_qudits, dimension (int): Those of the circuit.
        num_records, num_symbols (int): How many records there are, and how many of them are random.
        constant (np.ndarray): int64, by record.
        start, symbol, coef (np.ndarray): The terms of record r are start[r] .. start[r + 1] (int64), by
            symbol (int32), with coefficients in [1, q) (int64).
        random (np.ndarray): int32, the symbol that record r is, or -1.
    """

    def __init__(self, circuit, *, resets: bool = True, backend: str = "auto"):
        """
        Args:
            circuit (Circuit): Clifford gates, M, M_X, RESET and FEEDBACK.  The annotations (DETECTOR, TICK, ...)
                are skipped.  The circuit is read once, and later changes to it have no effect.
            resets (bool): Whether a RESET leaves a record, as in `Program.sample_measurements`.  rec[k] of a
                FEEDBACK counts only M and M_X either way.
            backend (str): "auto", "native" or "numba" (see sdim._backend).  The results are equal.

        Raises:
            ValueError: If the dimension is not a prime below 2**31, the circuit has noise or a gate that is not
                Clifford, or an operation is on a qudit or a record that is not there.
        """
        n, q = int(circuit.num_qudits), int(circuit.dimension)
        self.num_qudits, self.dimension = n, q
        self._backend = backend
        self._fill(circuit_arrays(circuit), circuit.gate_data, resets)

    @classmethod
    def _of_arrays(cls, num_qudits, dimension, arrays, gate_data, *, resets=True, backend="auto",
                   most_terms=2 ** 62):
        """
        The run of a circuit that is given as the arrays of `circuit_arrays`.  Raises TooManyTerms once `symbol` would
        be longer than most_terms.
        """
        made = object.__new__(cls)
        made.num_qudits, made.dimension, made._backend = num_qudits, dimension, backend
        made._fill(arrays, gate_data, resets, most_terms)
        return made

    def _fill(self, fields, gate_data, resets, most_terms=2 ** 62):
        n, q, backend = self.num_qudits, self.dimension, self._backend
        # Every way to make a run comes through here.
        _check_dimension(q)
        ends, gates, qudits, targets = fields[:4]
        module = _backend._choose(backend)
        if module is not None:
            native = [np.ascontiguousarray(a, dtype=np.int64) for a in fields]
            threads = thread_count() if n >= _THREADS_FROM else 1
            error, where, *result = module.symbol_run(n, q, *native, bool(resets), _backend.native_isa(),
                                                      most_terms, threads)
        else:
            dtype = np.uint8 if q <= 256 else np.uint32
            a, b = np.zeros((2 * n, n), dtype=dtype), np.zeros((2 * n, n), dtype=dtype)
            sizes = np.diff(ends, prepend=np.int64(0))
            records = int(sizes[(gates >= _M) & (gates <= _RESET)].sum())
            error, where, *result, count, _ = whole_tuple(_run(*fields, n, q, bool(resets), a, b, records, most_terms))
            constant, start, symbol, coef, random = result
            terms = start[count]
            result = [v.copy() for v in (constant[:count], start[:count + 1], symbol[:terms], coef[:terms],
                                         random[:count])]
        if error == 4:
            raise TooManyTerms(f"The records of the circuit have more than {most_terms} terms.")
        if error:
            raise _error(error, where, fields, n, gate_data)
        self.constant, self.start, self.symbol, self._coef, self.random = result
        for array in result:
            array.flags.writeable = False
        self.num_records = len(self.constant)
        self.num_symbols = int(np.count_nonzero(self.random >= 0))

    @property
    def coef(self):
        # The C++ kernel leaves out the ones of q = 2, which take longer to write than many a run.
        if len(self._coef) != len(self.symbol):
            self._coef = np.ones(len(self.symbol), dtype=np.int64)
            self._coef.flags.writeable = False
        return self._coef

    @property
    def dtype(self):
        """The type of the shots: uint8 at q < 128, uint16 at q < 2**15, else uint32."""
        return _shot_dtype(self.dimension)

    def sample(self, shots: int, seed: int, *, first: int = 0, bit_packed: bool = False) -> np.ndarray:
        """
        Independent shots of all records.

        Args:
            shots (int): How many.
            seed (int): In [0, 2**64).  Shot s depends on the seed and s only.
            first (int): The first shot, so that parts of a run can be drawn apart.  first + shots is at most
                2**63 - 512.
            bit_packed (bool): At q = 2, eight records per byte, the first in the lowest bit.

        Returns:
            np.ndarray: Of shape (shots, num_records) and of `dtype`, or uint8 of shape
                (shots, ceil(num_records / 8)).
        """
        shots, first, seed = int(shots), int(first), int(seed)
        if shots < 0:
            raise ValueError("shots must not be negative.")
        _check_shots(seed, first, first + shots)
        if bit_packed and self.dimension != 2:
            raise ValueError("bit_packed needs dimension 2.")
        module, key = _backend._choose(self._backend), stream_key(seed)
        forms = self.constant, self.start, self.symbol, self._coef if module is not None else self.coef
        shape = shots, (self.num_records + 7) // 8 if bit_packed else self.num_records
        if module is not None:
            out = np.empty(shape, dtype=self.dtype)
            view = out.view(np.uint8) if out.size else np.empty((shots, shape[1] * out.itemsize), dtype=np.uint8)
            module.symbol_shots(self.dimension, *key, _digit_words(self.dimension), first, first + shots, self.num_symbols, *forms, view,
                                bool(bit_packed))
            return out
        out = np.zeros(shape, dtype=self.dtype)
        _shots(self.dimension, key, first, first + shots, self.num_symbols, *forms, out, bool(bit_packed))
        return out


def _check_shots(seed, first, last):
    """The shots first .. last of a seed.  A block of them ends below 2**63, so that its end is an int64."""
    if not 0 <= seed < 2 ** 64:
        raise ValueError("seed must be in [0, 2**64).")
    if first < 0 or last > _SHOTS_END:
        raise ValueError("The number of a shot must not be negative, and below 2**63 - 512.")


def _shot_dtype(q):
    return np.dtype(np.uint8 if q < 128 else np.uint16 if q < 2 ** 15 else np.uint32)


def _check_dimension(q):
    if not (2 <= q < 2 ** 31 and isprime(q)):
        raise ValueError(f"A run with symbols needs a prime dimension below 2**31, not {q}.")


def _error(error, where, fields, n, gate_data):
    """The ValueError for what the kernel says about operation `where`."""
    ends, gates, qudits, targets = fields[:4]
    row = int(np.searchsorted(ends, where, side="right"))
    pair = f" and {int(targets[where])}" if 9 <= gates[row] <= 13 else ""
    text = _ERRORS[error].format(a=int(qudits[where]), b=pair, n=n)
    return ValueError(f"Operation {where} ({gate_data.get_gate_name(int(gates[row]))}) {text}.")


def one_shot(circuit, seed: int, *, shot: int = 0, resets: bool = True, bit_packed: bool = False,
             backend: str = "auto") -> np.ndarray:
    """
    SymbolRun(circuit, resets=resets).sample(1, seed, first=shot), without the forms where the extension is
    there.  It takes less time and memory for a circuit whose records have many terms.

    The fourth call on a circuit that has not changed keeps the forms with it when they are small, and later calls
    take the shot from them.  For larger ones the eighth call at q = 2, or a later one if that takes long, keeps one shot and
    the Pauli strings that turn its random outcomes over, and later calls take the difference to that shot through the gates.
    """
    n, q, seed, shot = int(circuit.num_qudits), int(circuit.dimension), int(seed), int(shot)
    module = _backend._choose(backend)
    if module is None:
        return SymbolRun(circuit, resets=resets, backend=backend).sample(1, seed, first=shot, bit_packed=bit_packed)
    _check_shots(seed, shot, shot + 1)
    if bit_packed and q != 2:
        raise ValueError("bit_packed needs dimension 2.")
    store = operations_of(circuit)
    # None, 1 after a call, and then the circuit that later calls had, their number, the call that makes a frame or 0, and the
    # forms or None.  The version tells every change of a store but an added row, which the number of rows tells.
    # operations_of gives a list for a circuit with instructions that somebody else can change, and nothing is kept for one
    # with parameters.
    calls, frame_at, forms = _kept(store, n, q, resets)
    if forms is not None:
        return _as_shot(module.symbol_kept_shot(forms, seed, shot), q, bit_packed)
    if q != 2:
        _check_dimension(q)
    isa, store = _backend.native_isa(), _store(circuit, backend)[1]
    # The extension starts them only for a run with enough work to share.
    threads = thread_count() if n >= _THREADS_FROM else 1
    shown = None if store is None else module.symbol_values_of_store(store, n, q, bool(resets), isa, seed, shot,
                                                                     threads)
    if shown is None:
        fields = circuit_arrays(circuit)
        native = [np.ascontiguousarray(a, dtype=np.int64) for a in fields]
        error, where, shown, _ = module.symbol_values(n, q, *native, bool(resets), isa, seed, shot, threads)
        if error:
            raise _error(error, where, fields, n, circuit.gate_data)
    else:
        _note_shot(module, store, n, q, resets, calls, frame_at, isa, threads)
    return _as_shot(shown, q, bit_packed)


def shot_records(store, operations, seed: int):
    """
    The shot of one_shot(circuit, seed) as FlatRecords of sdim._native, which also have the flags, and the qudits by `operations`, the
    FlatOps of the circuit's store at a prime dimension.  It counts as a call of one_shot.  None for a circuit with noise.
    """
    module, isa, n, q = _backend._native(), _backend.native_isa(), operations.num_qudits, operations.dimension
    calls, frame_at, forms = _kept(store, n, q, True)
    if forms is not None:
        return module.flat_symbol_shot(operations, store, seed, isa, 1, forms)
    threads = thread_count() if n >= _THREADS_FROM else 1
    if n < _SYMBOLS_FROM and not operations.noise:
        records = module.flat_column_shot(operations, module._SymbolDraws(q, seed).next, isa)
    else:
        records = module.flat_symbol_shot(operations, store, seed, isa, threads, None)
    if records is not None:
        _note_shot(module, store, n, q, True, calls, frame_at, isa, threads)
    return records


def _kept(store, n, q, resets):
    """(calls, frame_at, forms) that the store has from earlier calls on the same circuit, else those before the first call."""
    kept = getattr(store, "shot_forms", None)
    if (kept is not None and kept != 1 and kept[:5] == (n, q, bool(resets), store.version, len(store.rows))
            and not store.pending and not store.folded):
        return kept[5:]
    return 0, _FRAME_FROM if q == 2 else 0, None


def _note_shot(module, store, n, q, resets, calls, frame_at, isa, threads):
    """Counts a call that ran the circuit, after `calls` others."""
    if store.shot_forms is None:
        store.shot_forms = 1
    elif calls < max(_KEEP_FROM, frame_at):
        _count_shot(module, store, (n, q, bool(resets), store.version, len(store.rows)), max(calls, 1) + 1, frame_at, isa, threads)


def _count_shot(module, store, key, calls, frame_at, isa, threads):
    """
    Notes that this is call number `calls` of one_shot on the circuit.  Call _KEEP_FROM keeps its forms, and if they are
    too large, call frame_at keeps what a Pauli frame needs, or finds out which later call does.
    """
    forms, (n, q, resets, _, size) = None, key
    try:
        if calls == _KEEP_FROM:
            most = max(_KEPT_TERMS, _KEPT_TERMS_PER_GATE * (len(store.qudits) >> 3))
            forms = module.symbol_kept_shots(store, n, q, resets, isa, most, threads)
        elif calls == frame_at:
            frame_at = 0        # without one, or without the memory for it, no other call tries again
            most = max(_FRAME_BYTES, 2 * (size + len(store.qudits) + len(store.targets)), min(n * n // 2, _FRAME_MOST))
            shots = _FRAME_SHOTS if calls == _FRAME_FROM else 2 * calls
            forms = module.symbol_kept_frame(store, n, resets, isa, most, shots, threads)
            if type(forms) is float:
                forms, frame_at = None, max(2 * calls, ceil(forms))
    except MemoryError as error:        # the shot is there, and later calls do without the forms
        if raised_by_signal_handler(error):
            raise
    store.shot_forms = *key, calls, frame_at, forms


def keep_forms(core, unread, calls: int):
    """
    What _count_shot keeps at call number `calls` for an object of the extension, from the `unread` of its store. The object asks for it
    before that call, and before the later one that is told to it here. The forms come from the object itself, unless threads can
    share the work, and a frame from arrays.
    """
    from ._circuit_object import arrays_of

    n, q, isa = core.num_qudits, core.dimension, _backend.native_isa()
    frame_at = calls if calls != _KEEP_FROM else _FRAME_FROM if q == 2 else 0
    threads = thread_count() if n >= _THREADS_FROM else 1
    if calls == _KEEP_FROM and threads == 1:
        try:
            forms = core.kept_shots(max(_KEPT_TERMS, _KEPT_TERMS_PER_GATE * core.totals()[0]), isa)
        except MemoryError as error:
            if raised_by_signal_handler(error):
                raise
            forms = None
        return core.keep_forms(forms, frame_at)
    store = arrays_of(unread) if core.worth_arrays(0, 1) else None
    if store is None:
        return core.keep_forms(None, 0)
    _count_shot(_backend._native(), store, (n, q, True, store.version, len(store.rows)), calls, frame_at, isa, threads)
    frame_at, forms = store.shot_forms[6:]
    core.keep_forms(forms, frame_at)


def _as_shot(shown, q, bit_packed):
    records = np.frombuffer(shown, dtype=np.uint8 if q < 128 else _shot_dtype(q))[None]
    return np.packbits(records, axis=1, bitorder="little") if bit_packed else records


def _gate_table():
    """By gate id: 0 for a gate that is refused, 1 for noise, 2 for MUL and FEEDBACK, 3 for every other one."""
    table = np.zeros(_GATE_IDS, dtype=np.int8)
    table[1:_RESET + 1] = 3
    table[list(_SKIPPED)] = 3
    table[[_N1, _N2]] = 1
    table[[_MUL, _FEEDBACK]] = 2
    return table


_GATE_TABLE = _gate_table()


def _check_gates(gates, circuit, noise):
    """Refuses the gates that do not fit.  Returns whether there is a MUL, a FEEDBACK or noise."""
    if not len(gates):
        return False
    if gates.min() < 0 or gates.max() >= _GATE_IDS:
        kinds = np.where((gates >= 0) & (gates < _GATE_IDS), _GATE_TABLE[np.clip(gates, 0, _GATE_IDS - 1)], 0)
    else:
        kinds = _GATE_TABLE[gates]
    if kinds.min() < (2 if noise else 1):
        name = circuit.gate_data.get_gate_name(int(gates[int(np.argmin(kinds != 0 if not noise else kinds >= 2))]))
        raise ValueError(f"A run with symbols takes noiseless Clifford circuits, and this one has {name}.")
    return kinds.min() < 3
