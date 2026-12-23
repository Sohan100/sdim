"""
A simulator of Pauli flips that keeps its state between calls, like `stim.FlipSimulator`.

Each instance holds, for each qudit, the powers (x, z) of the Pauli X^x Z^z by which it differs from
a noiseless reference run.  A measurement flip is what the instance's result adds, mod q, to the
reference result.
"""

from __future__ import annotations

import copy
import re
from types import SimpleNamespace

import numpy as np

from ._backend import compile_operations, is_store
from ._lazy_jit import _kernel
from ._pauli import Pauli
from ._primes import isprime
from ._program_arrays import program_arrays
from ._regions import _record_terms
from .circuit import Circuit
from .pauli_channel import parse_pauli_key

__all__ = ["FlipSimulator"]

_UNIFORM = -1       # a value of a noise table: uniform on 1 .. q - 1
_LETTERS = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1), "I": (0, 0), "_": (0, 0), "X": (1, 0), "Y": (1, 1),
            "Z": (0, 1)}


def _channel(op, q: int) -> tuple:
    """(probability, [(cumulative share, values)]) of a noise gate; no entries for uniform non-identity."""
    params = op.params or {}
    two = op.name == "N2"
    table = params.get("pauli_probs")
    if table:
        rows = [(float(p), [_UNIFORM if v == "*" else int(v) for v in
                            (key if isinstance(key, tuple) else parse_pauli_key(key, q, 2 if two else 1))])
                for key, p in table.items() if p]
    elif two and params.get("prob_dist") is not None:
        rows = [(float(p), [i // q ** 3 % q, i // q ** 2 % q, i // q % q, i % q])
                for i, p in enumerate(params["prob_dist"]) if p and i]
    else:
        probability = float(params.get("prob", 0.01))
        channel = None if two else params.get("noise_channel", params.get("channel", "d"))
        if channel == "f":
            return probability, [(1.0, [_UNIFORM, 0])]
        if channel == "p":
            return probability, [(1.0, [0, _UNIFORM])]
        if channel not in (None, "d"):
            raise ValueError(f"unknown noise channel {channel!r}")
        return probability, []
    total = sum(p for p, _ in rows)
    out, running = [], 0.0
    for p, values in rows:
        running += p / total
        out.append((running, values))
    return total, out


def _noise(circuit: Circuit, operations, gate: np.ndarray, qa, qb) -> tuple:
    """
    Arrays of the noise gates, in circuit order: the two qudits, the probability, the first and one
    past the last table row, and the rows with their cumulative shares.
    """
    q, n = int(circuit.dimension), circuit.num_qudits
    positions = np.flatnonzero((gate == 17) | (gate == 18))
    two = gate[positions] == 18
    wires = np.full((len(positions), 2), -1, np.int64)
    wires[:, 0] = qa[positions] % n
    wires[two, 1] = qb[positions][two] % n
    if is_store(operations):
        params = operations.params_at(positions)
    else:
        params = [operations[i].params for i in positions.tolist()]
    # Many gates have equal params: each kind is read once.
    number: dict = {}
    which = np.empty(len(params), np.int64)
    kinds: list = []
    for i, (pair, entry) in enumerate(zip(two.tolist(), params)):
        key = (pair, *[v if type(v) in (float, str) else id(v) for v in entry.values()], *entry)
        found = number.get(key)
        if found is None:
            found = number[key] = len(kinds)
            kinds.append(SimpleNamespace(name="N2" if pair else "N1", params=entry))
        which[i] = found
    made = np.zeros((len(kinds), 3))
    shares: list = []
    values: list = []
    for i, op in enumerate(kinds):
        chance, rows = _channel(op, q)
        made[i] = chance, len(shares), len(shares) + len(rows)
        for share, row in rows:
            shares.append(share)
            values.append(list(row) + [0] * (4 - len(row)))
    table = made[which]
    return (wires, table[:, 0], table[:, 1:].astype(np.int64), np.array(shares, np.float64),
            np.array(values, np.int64).reshape(-1, 4))


# A sum of terms such as "rec[-1] - 2*rec[3]": what nearly every detector expression is.
_TERM = r"(?:\d+\s*\*\s*)?rec\[\s*-?\d+\s*\]"
_SUM = re.compile(rf"\s*-?\s*{_TERM}(?:\s*[+-]\s*{_TERM})*\s*")
_PARTS = re.compile(r"([+-])?\s*(?:(\d+)\s*\*\s*)?rec\[\s*(-?\d+)\s*\]")


def _sums(operations, gate: np.ndarray, earlier: int, q: int):
    """
    (rows of (target, record, coefficient), detectors, observables) of a circuit whose expressions
    are all plain sums, records counted from `earlier` before it; else None.
    """
    positions = np.flatnonzero((gate == 19) | (gate == 20))
    if is_store(operations):
        params = operations.params_at(positions)
    else:
        params = [operations[i].params for i in positions.tolist()]
    records = (gate == 14) | (gate == 15)
    total = earlier + int(np.count_nonzero(records))
    observable = gate[positions] == 20
    num_detectors = int(np.count_nonzero(~observable))
    number: dict = {}
    try:
        which = np.fromiter((number.setdefault(entry["expr"], len(number)) for entry in params), np.int64, len(params))
    except (KeyError, TypeError):
        return None
    coefficients: list = []
    indices: list = []
    for expression in number:
        if not isinstance(expression, str) or not _SUM.fullmatch(expression):
            return None
        for sign, value, index in _PARTS.findall(expression):
            coefficients.append((-1 if sign == "-" else 1) * int(value or 1) % q)
            indices.append(int(index))
        number[expression] = len(indices)
    # The terms of expression e are those from ends[e - 1] to ends[e].
    ends = np.fromiter(number.values(), np.int64, len(number))
    sizes = np.diff(ends, prepend=0)[which]
    term = np.repeat((ends[which] - np.cumsum(sizes)), sizes) + np.arange(int(sizes.sum()))
    index = np.array(indices, np.int64)[term]
    record = np.where(index < 0, np.repeat(earlier + np.cumsum(records)[positions], sizes) + index, index)
    if np.any((record < 0) | (record >= total)):
        return None
    target = np.where(observable, num_detectors + np.cumsum(observable) - 1, np.cumsum(~observable) - 1)
    rows = np.stack((np.repeat(target, sizes), record, np.array(coefficients, np.int64)[term]), axis=1)
    return rows, num_detectors, len(positions) - num_detectors


@_kernel
def _add_up(q, rows, records, total):
    """total[target] += coefficient * records[record], mod q."""
    for i in range(rows.shape[0]):
        target, record, value = rows[i, 0], rows[i, 1], rows[i, 2]
        for s in range(total.shape[1]):
            total[target, s] = (total[target, s] + value * records[record, s]) % q


@_kernel
def _add_up_bits(rows, records, total):
    for i in range(rows.shape[0]):
        if rows[i, 2]:
            total[rows[i, 0]] ^= records[rows[i, 1]]


@_kernel
def _draw_fault(rng, q, two, start, stop, shares, values, out):
    """Fills out[:4] with the powers (x1, z1, x2, z2) of one fault that fired."""
    if start == stop:
        size = 4 if two else 2
        out[:] = 0
        while True:
            some = False
            for j in range(size):
                out[j] = rng.integers(0, q)
                some = some or out[j] != 0
            if some:
                return
    row = start
    if stop - start > 1:
        u = rng.random()
        while row < stop - 1 and u >= shares[row]:
            row += 1
    for j in range(4):
        v = values[row, j]
        out[j] = rng.integers(1, q) if v < 0 else v


@_kernel
def _next_fire(rng, probability, at):
    """The next instance at or after `at` that fires, by geometric skipping."""
    if probability >= 1.0:
        return at
    if probability <= 0.0:
        return 1 << 62
    step = np.floor(np.log1p(-rng.random()) / np.log1p(-probability))
    return at + int(min(step, 1e18))


@_kernel
def _run_bits(rng, shots, randomize, gate, qa, qb, x, z, flips, wires, probability, span, shares, values):
    """The gates at q = 2 on bit-packed instances: bit s % 64 of word s // 64 is instance s."""
    words = x.shape[1]
    one = np.uint64(1)
    powers = np.zeros(4, np.int64)
    record, noise = 0, 0
    for i in range(gate.shape[0]):
        g = gate[i]
        if g == 0 or g >= 19 or g <= 4:
            continue
        if g == 17 or g == 18:
            two = g == 18
            s = _next_fire(rng, probability[noise], 0)
            while s < shots:
                _draw_fault(rng, 2, two, span[noise, 0], span[noise, 1], shares, values, powers)
                w, bit = s >> 6, one << np.uint64(s & 63)
                for k in range(2 if two else 1):
                    a = wires[noise, k]
                    if powers[2 * k]:
                        x[a, w] ^= bit
                    if powers[2 * k + 1]:
                        z[a, w] ^= bit
                s = _next_fire(rng, probability[noise], s + 1)
            noise += 1
            continue
        a = qa[i]
        xa, za = x[a], z[a]
        if g <= 6:
            for w in range(words):
                xa[w], za[w] = za[w], xa[w]
        elif g <= 8:
            for w in range(words):
                za[w] ^= xa[w]
        elif g <= 10:
            xb, zb = x[qb[i]], z[qb[i]]
            for w in range(words):
                xb[w] ^= xa[w]
                za[w] ^= zb[w]
        elif g <= 12:
            xb, zb = x[qb[i]], z[qb[i]]
            for w in range(words):
                za[w] ^= xb[w]
                zb[w] ^= xa[w]
        elif g == 13:
            b = qb[i]
            for w in range(words):
                xa[w], x[b, w] = x[b, w], xa[w]
                za[w], z[b, w] = z[b, w], za[w]
        elif g == 14 or g == 15:
            seen, other = (xa, za) if g == 14 else (za, xa)
            for w in range(words):
                flips[record, w] = seen[w]
                if randomize:
                    other[w] ^= rng.integers(0, 1 << 63, dtype=np.uint64) ^ (rng.integers(0, 2, dtype=np.uint64) << np.uint64(63))
            record += 1
        elif g == 16:
            for w in range(words):
                xa[w] = 0
                # Z does nothing to |0>: without randomization it stays, as in Stim.
                if randomize:
                    za[w] = rng.integers(0, 1 << 63, dtype=np.uint64) ^ (rng.integers(0, 2, dtype=np.uint64) << np.uint64(63))


@_kernel
def _run_mod(rng, q, randomize, gate, qa, qb, scalar, x, z, flips, wires, probability, span, shares, values):
    """The gates at odd q: x[a, s] and z[a, s] are the powers of instance s."""
    shots = x.shape[1]
    powers = np.zeros(4, np.int64)
    record, noise = 0, 0
    for i in range(gate.shape[0]):
        g = gate[i]
        if g == 0 or (g >= 19 and g != 22) or g <= 4:
            continue
        if g == 17 or g == 18:
            two = g == 18
            s = _next_fire(rng, probability[noise], 0)
            while s < shots:
                _draw_fault(rng, q, two, span[noise, 0], span[noise, 1], shares, values, powers)
                for k in range(2 if two else 1):
                    a = wires[noise, k]
                    x[a, s] = (x[a, s] + powers[2 * k]) % q
                    z[a, s] = (z[a, s] + powers[2 * k + 1]) % q
                s = _next_fire(rng, probability[noise], s + 1)
            noise += 1
            continue
        a, b = qa[i], qb[i]
        if g == 5:
            for s in range(shots):
                x[a, s], z[a, s] = -z[a, s] % q, x[a, s]
        elif g == 6:
            for s in range(shots):
                x[a, s], z[a, s] = z[a, s], -x[a, s] % q
        elif g == 7:
            for s in range(shots):
                z[a, s] = (z[a, s] + x[a, s]) % q
        elif g == 8:
            for s in range(shots):
                z[a, s] = (z[a, s] - x[a, s]) % q
        elif g == 22:
            c = scalar[i]
            u, v, x0, x1 = q, c, 0, 1
            while v:
                quotient = u // v
                u, v = v, u - quotient * v
                x0, x1 = x1, x0 - quotient * x1
            inverse = x0 % q
            for s in range(shots):
                x[a, s] = x[a, s] * c % q
                z[a, s] = z[a, s] * inverse % q
        elif g <= 10:
            sign = 1 if g == 9 else -1
            for s in range(shots):
                x[b, s] = (x[b, s] + sign * x[a, s]) % q
                z[a, s] = (z[a, s] - sign * z[b, s]) % q
        elif g <= 12:
            sign = 1 if g == 11 else -1
            for s in range(shots):
                z[a, s] = (z[a, s] + sign * x[b, s]) % q
                z[b, s] = (z[b, s] + sign * x[a, s]) % q
        elif g == 13:
            for s in range(shots):
                x[a, s], x[b, s] = x[b, s], x[a, s]
                z[a, s], z[b, s] = z[b, s], z[a, s]
        elif g == 14 or g == 15:
            for s in range(shots):
                flips[record, s] = x[a, s] if g == 14 else z[a, s]
                if randomize:
                    if g == 14:
                        z[a, s] = (z[a, s] + rng.integers(0, q)) % q
                    else:
                        x[a, s] = (x[a, s] + rng.integers(0, q)) % q
            record += 1
        elif g == 16:
            for s in range(shots):
                x[a, s] = 0
                if randomize:
                    z[a, s] = rng.integers(0, q)


class FlipSimulator:
    """
    Many instances of the Pauli flips of a noisy Clifford circuit, run piece by piece.

    The methods and their arguments are those of `stim.FlipSimulator`.  Flips are bool at q = 2
    and int64 mod q otherwise.
    """

    def __init__(self, *, batch_size: int, disable_stabilizer_randomization: bool = False, num_qubits: int = 0,
                 seed=None, dimension: int = 2):
        """
        Args:
            batch_size (int): The number of instances.
            disable_stabilizer_randomization (bool): Leave out the random part that a preparation or
                a measurement puts on the Pauli that the state absorbs.
            num_qubits (int): Qudits to start with; more are added as circuits use them.
            seed: Anything `numpy.random.default_rng` takes.
            dimension (int): The prime q.
        """
        q = int(dimension)
        if not isprime(q):
            raise ValueError(f"the dimension must be prime, not {q}")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.dimension, self.batch_size = q, int(batch_size)
        self._randomize = not disable_stabilizer_randomization
        self._rng = np.random.default_rng(seed)
        self._x = np.zeros((0, self._width()), self._word())
        self._z = self._x.copy()
        self._grow(num_qubits)
        self.clear(keep_qudits=True)

    # ------------------------------------------------------------- storage

    def _width(self) -> int:
        return (self.batch_size + 63) // 64 if self.dimension == 2 else self.batch_size

    def _word(self):
        return np.uint64 if self.dimension == 2 else np.int64

    def _flip_type(self):
        return np.bool_ if self.dimension == 2 else np.int64

    def _uniform(self, shape) -> np.ndarray:
        if self.dimension == 2:
            return self._rng.integers(0, 1 << 64, shape, np.uint64)
        return self._rng.integers(0, self.dimension, shape, np.int64)

    def _grow(self, count: int) -> None:
        more = count - len(self._x)
        if more > 0:
            shape = (more, self._width())
            self._x = np.concatenate((self._x, np.zeros(shape, self._word())))
            fresh = self._uniform(shape) if self._randomize else np.zeros(shape, self._word())
            self._z = np.concatenate((self._z, fresh))

    def _packed(self, values: np.ndarray) -> np.ndarray:
        """(rows, batch_size) values as packed or plain rows."""
        if self.dimension != 2:
            return values
        padded = np.zeros((len(values), 64 * self._width()), np.bool_)
        padded[:, :self.batch_size] = values
        return np.packbits(padded, axis=1, bitorder="little").view("<u8")

    def _bits(self, words: np.ndarray) -> np.ndarray:
        """(rows, batch_size) values of packed or plain rows."""
        if self.dimension != 2:
            return words
        as_bytes = words.astype("<u8", copy=False).view(np.uint8)
        return np.unpackbits(as_bytes, axis=1, count=self.batch_size, bitorder="little").view(np.bool_)

    def clear(self, *, keep_qudits: bool = False) -> None:
        """Forgets every qudit, record, detector and observable."""
        if not keep_qudits:
            self._x = self._x[:0]
            self._z = self._z[:0]
        empty = np.zeros((0, self.batch_size), self._flip_type())
        self._records, self._detectors, self._observables = [empty], [empty], [empty]
        self.num_measurements = self.num_detectors = self.num_observables = 0

    def copy(self, *, copy_rng: bool = False, seed=None) -> "FlipSimulator":
        """A second simulator with the same state, and new randomness unless `copy_rng`."""
        out = copy.copy(self)
        out._x, out._z = self._x.copy(), self._z.copy()
        out._records = list(self._records)
        out._detectors, out._observables = list(self._detectors), list(self._observables)
        if copy_rng and seed is not None:
            raise ValueError("give copy_rng or a seed, not both")
        out._rng = copy.deepcopy(self._rng) if copy_rng else np.random.default_rng(seed)
        return out

    @property
    def num_qubits(self) -> int:
        return len(self._x)

    # ------------------------------------------------------------- running

    def do(self, obj: Circuit) -> None:
        """
        Runs a circuit on the current state.  Its records may refer to earlier ones.

        Args:
            obj (Circuit): A Clifford circuit of the simulator's dimension, with noise and annotations.
        """
        q = self.dimension
        if int(obj.dimension) != q:
            raise ValueError(f"the circuit has dimension {obj.dimension}, the simulator {q}")
        gate, qa, qb, scalar = program_arrays(obj, "FlipSimulator")
        operations = compile_operations(obj)
        noise = _noise(obj, operations, gate, qa, qb)
        self._grow(obj.num_qudits)
        count = int(np.count_nonzero((gate == 14) | (gate == 15)))
        flips = np.zeros((count, self._width()), self._word())
        if q == 2:
            _run_bits(self._rng, self.batch_size, self._randomize, gate, qa, qb, self._x, self._z, flips, *noise)
        else:
            _run_mod(self._rng, q, self._randomize, gate, qa, qb, scalar, self._x, self._z, flips, *noise)
        earlier = self.num_measurements
        self.append_measurement_flips(self._bits(flips))
        if np.any((gate == 19) | (gate == 20)):
            self._annotate(obj, operations, gate, earlier, flips)

    def _annotate(self, obj: Circuit, operations, gate: np.ndarray, earlier: int, flips: np.ndarray) -> None:
        """Appends the flips of the circuit's detectors and observables; `flips` are its own, as run."""
        q = self.dimension
        plain = _sums(operations, gate, earlier, q)
        if plain is None:
            plain = self._general_sums(obj, gate, earlier)
        rows, num_detectors, num_observables = plain
        # All the records, in the form of `flips`.
        if earlier and len(rows) and rows[:, 1].min() < earlier:
            records = self._packed(self.get_measurement_flips())
        else:
            records = np.concatenate((np.zeros((earlier, self._width()), self._word()), flips))
        total = np.zeros((num_detectors + num_observables, self._width()), self._word())
        if q == 2:
            _add_up_bits(rows, records, total)
        else:
            _add_up(q, rows, records, total)
        total = self._bits(total).astype(self._flip_type(), copy=False)
        self._detectors.append(total[:num_detectors])
        self._observables.append(total[num_detectors:])
        self.num_detectors += num_detectors
        self.num_observables += num_observables

    def _general_sums(self, obj: Circuit, gate: np.ndarray, earlier: int) -> tuple:
        """`_sums` for expressions that need evaluating."""
        # The circuit's records follow the earlier ones: put that many measurements in front.
        bare = copy.copy(obj)
        probe = Circuit(1, self.dimension)
        probe.add_gate("M", 0)
        positions = np.flatnonzero((gate == 14) | (gate == 15) | (gate == 19) | (gate == 20))
        operations = obj.operations
        bare.operations = [probe.operations[0]] * earlier + [operations[i] for i in positions.tolist()]
        terms, num_detectors, num_observables = _record_terms(bare)
        rows = [(target, record, value) for record, entries in terms.items() for target, value in entries]
        return np.array(rows, np.int64).reshape(-1, 3), num_detectors, num_observables

    def append_measurement_flips(self, measurement_flip_data) -> None:
        """Appends records, given as (count, batch_size) flips."""
        data = np.asarray(measurement_flip_data)
        if data.ndim != 2 or data.shape[1] != self.batch_size:
            raise ValueError(f"measurement flips must have the shape (count, {self.batch_size})")
        if self.dimension != 2:
            data = data % self.dimension
        self._records.append(data.astype(self._flip_type()))
        self.num_measurements += len(data)

    # ------------------------------------------------------------- errors by hand

    def _powers(self, pauli) -> tuple:
        if isinstance(pauli, tuple):
            x, z = pauli
            return int(x) % self.dimension, int(z) % self.dimension
        if pauli not in _LETTERS:
            raise ValueError(f"a Pauli is one of 0, 1, 2, 3, 'I', '_', 'X', 'Y', 'Z' or (x, z), not {pauli!r}")
        return _LETTERS[pauli]

    def set_pauli_flip(self, pauli, *, qubit_index: int, instance_index: int) -> None:
        """Sets the flip of one qudit in one instance."""
        x, z = self._powers(pauli)
        instance = range(self.batch_size)[instance_index]
        if qubit_index < 0:
            raise IndexError("qubit_index must not be negative")
        self._grow(qubit_index + 1)
        for array, value in ((self._x, x), (self._z, z)):
            if self.dimension == 2:
                bit = np.uint64(1) << np.uint64(instance % 64)
                word = array[qubit_index, instance // 64] & ~bit
                array[qubit_index, instance // 64] = word | (bit if value else np.uint64(0))
            else:
                array[qubit_index, instance] = value

    def broadcast_pauli_errors(self, *, pauli, mask, p: float = 1) -> None:
        """Multiplies `pauli` onto the (qudit, instance) places where `mask` is True, each with probability p."""
        x, z = self._powers(pauli)
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[1] != self.batch_size:
            raise ValueError(f"mask must be a bool array of shape (qubits, {self.batch_size})")
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")
        if p < 1:
            mask = mask & (self._rng.random(mask.shape) < p)
        self._grow(len(mask))
        for array, value in ((self._x, x), (self._z, z)):
            if not value:
                continue
            rows = array[:len(mask)]
            if self.dimension == 2:
                rows ^= self._packed(mask)
            else:
                rows[...] = (rows + value * mask) % self.dimension

    # ------------------------------------------------------------- reading

    def _select(self, parts: list, row, instance) -> np.ndarray:
        data = np.concatenate(parts) if len(parts) > 1 else parts[0]
        parts[:] = [data]
        if row is not None:
            data = data[row]
        if instance is not None:
            data = data[..., instance]
        return data.copy()

    def get_measurement_flips(self, *, record_index=None, instance_index=None) -> np.ndarray:
        """Flips of the records: (records, batch_size), less the axes whose index is given."""
        return self._select(self._records, record_index, instance_index)

    def get_detector_flips(self, *, detector_index=None, instance_index=None) -> np.ndarray:
        """Flips of the detectors, as `get_measurement_flips`."""
        return self._select(self._detectors, detector_index, instance_index)

    def get_observable_flips(self, *, observable_index=None, instance_index=None) -> np.ndarray:
        """Flips of the observables, as `get_measurement_flips`."""
        return self._select(self._observables, observable_index, instance_index)

    def peek_pauli_flips(self, *, instance_index=None):
        """
        The current flips as `Pauli`s: a list with one per instance, or the one of `instance_index`.
        """
        x, z = self._bits(self._x).astype(np.int64), self._bits(self._z).astype(np.int64)

        def pauli(s):
            return Pauli({a: (int(x[a, s]), int(z[a, s])) for a in np.flatnonzero(x[:, s] | z[:, s]).tolist()},
                         self.dimension)

        if instance_index is not None:
            return pauli(range(self.batch_size)[instance_index])
        return [pauli(s) for s in range(self.batch_size)]
