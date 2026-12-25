"""
A stabilizer state kept in a form that gives expectation values of Paulis quickly, and that gates change in place.

The rows go by qudit, as in the blocks of a tableau, and hold bits at q = 2 and the smallest unsigned integers that fit
at odd q.  We get <P> as follows:

1. The commutators of P with all stabilizers are a sum of rows, one or two for each qudit that P acts on.  If one of
   them isn't zero, <P> = 0.
2. The commutators with the destabilizers are the powers d_g of the stabilizers in P.
3. At odd q the phases w_g of the stabilizers count from their Weyl operators.  The stabilizers commute, so that the
   phases of their powers add up, and <P> = w^(w_P - sum_g d_g w_g).
4. At q = 2 we also need the sign of the product, the parity of the pairs g < h with a Z of g and an X of h on the same
   qubit.  A prefix sum over the bits of each row gives it.

For n qudits and a P on k of them, this takes O(k n) at odd q and O(n^2 / 64) at q = 2.  A gate takes O(n), or
O(n / 64) at q = 2, because it changes the rows of its qudits and the phases only.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import _backend, _clifford_tableau
from ._lazy_jit import _kernel
from ._pauli_run import PauliRun, _operations, mul_scalar
from ._pauli_rows import _state_type
from ._pauli_string import PauliString
from .circuit import Circuit
from .gatedata import GateData
from .tableau.tableau_prime import ExtendedTableau

_PAIRS = range(9, 14)
_MUL = 22
_SKIP = 0                   # the kind of the annotations, which do nothing
_ONE = np.uint64(1)


@_kernel
def _pack_qubits(blocks, phase, rows, phases):
    n = phase.shape[1]
    for part in range(4):
        for a in range(n):
            for g in range(n):
                rows[4 * a + part, g >> 6] |= np.uint64(blocks[part, a, g] & 1) << np.uint64(g & 63)
    for half in range(2):
        for g in range(n):
            for plane in range(2):
                phases[2 * half + plane, g >> 6] |= np.uint64(phase[half, g] >> plane & 1) << np.uint64(g & 63)


@_kernel
def _pack_qudits(blocks, phase, q, rows, phases):
    n = phase.shape[1]
    for part in range(4):
        for a in range(n):
            for g in range(n):
                rows[4 * a + part, g] = blocks[part, a, g] % q
    for half in range(2):
        for g in range(n):
            total = 0
            for a in range(n):
                total = (total + np.int64(rows[4 * a + 2 * half, g]) * np.int64(rows[4 * a + 2 * half + 1, g])) % q
            phases[half, g] = (phase[half, g] % q + (q - total) * ((q + 1) // 2)) % q


@_kernel
def _parity(word):
    for shift in (32, 16, 8, 4, 2, 1):
        word ^= word >> np.uint64(shift)
    return np.int64(word & np.uint64(1))


@_kernel
def _values_qubits(rows, phases, n, px, pz, phase, out):
    words = rows.shape[1]
    anti, chosen = np.zeros(words, dtype=np.uint64), np.zeros(words, dtype=np.uint64)
    for k in range(len(phase)):
        anti[:] = 0
        chosen[:] = 0
        for a in range(n):
            if px[k, a >> 6] >> np.uint64(a & 63) & _ONE:
                for w in range(words):
                    anti[w] ^= rows[4 * a + 1, w]
                    chosen[w] ^= rows[4 * a + 3, w]
            if pz[k, a >> 6] >> np.uint64(a & 63) & _ONE:
                for w in range(words):
                    anti[w] ^= rows[4 * a, w]
                    chosen[w] ^= rows[4 * a + 2, w]
        if anti.any():
            out[k] = -1
            continue
        total = 0
        for g in range(n):
            if chosen[g >> 6] >> np.uint64(g & 63) & _ONE:
                for plane in range(2):
                    total += np.int64(phases[plane, g >> 6] >> np.uint64(g & 63) & _ONE) << plane
        for a in range(n):
            before = np.uint64(0)
            odd = np.uint64(0)
            for w in range(words):
                y = rows[4 * a + 1, w] & chosen[w]
                for shift in (1, 2, 4, 8, 16, 32):
                    y ^= y << np.uint64(shift)
                odd ^= rows[4 * a, w] & chosen[w] & (y << _ONE ^ before)
                if y >> np.uint64(63):
                    before = ~before
            total += 2 * _parity(odd)
        out[k] = (phase[k] - total) & 3


@_kernel
def _values_qudits(rows, phases, q, px, pz, phase, out):
    n = phases.shape[1]
    made = np.zeros(n, dtype=np.int64)
    for k in range(len(phase)):
        for half in range(2):
            made[:] = 0
            for a in range(n):
                x, z = np.int64(px[k, a]), np.int64(pz[k, a])
                if x == 0 and z == 0:
                    continue
                for g in range(n):
                    made[g] = (made[g] + z * np.int64(rows[4 * a + 2 * half, g]) % q
                               + (q - x) * np.int64(rows[4 * a + 2 * half + 1, g]) % q) % q
            if half == 0 and made.any():
                out[k] = -1
                break
        else:
            total = 0
            for g in range(n):
                total = (total + made[g] * phases[0, g]) % q
            out[k] = (phase[k] - total) % q


@_kernel
def _gates_fit(ends, kinds, qudits, targets, pair, n):
    i = 0
    for r in range(len(ends)):
        while i < ends[r]:
            a, b = qudits[i], targets[i]
            if a < 0 or a >= n or (pair[kinds[r]] and (b < 0 or b >= n or a == b)):
                return False
            i += 1
    return True


@_kernel
def _gates_qubits(ends, kinds, qudits, targets, pair, table, n, rows, phases):
    i = 0
    for r in range(len(ends)):
        kind = kinds[r]
        while i < ends[r]:
            a, b = 4 * qudits[i], 4 * targets[i]
            for half in range(2):
                for g in range(n):
                    w, s = g >> 6, np.uint64(g & 63)
                    p = np.int64(rows[a + 2 * half, w] >> s & _ONE) | np.int64(rows[a + 2 * half + 1, w] >> s & _ONE) << 1
                    if pair[kind]:
                        p |= np.int64(rows[b + 2 * half, w] >> s & _ONE) << 2
                        p |= np.int64(rows[b + 2 * half + 1, w] >> s & _ONE) << 3
                    flips = p ^ np.int64(table[kind, p])
                    for part in range(4 if pair[kind] else 2):
                        rows[(a if part < 2 else b) + 2 * half + (part & 1), w] ^= np.uint64(flips >> part & 1) << s
                    old = np.int64(phases[2 * half, w] >> s & _ONE) | np.int64(phases[2 * half + 1, w] >> s & _ONE) << 1
                    flips = old ^ (old + (np.int64(table[kind, p]) >> 4)) & 3
                    phases[2 * half, w] ^= np.uint64(flips & 1) << s
                    phases[2 * half + 1, w] ^= np.uint64(flips >> 1) << s
            i += 1


@_kernel
def _gates_qudits(ends, kinds, qudits, targets, pair, matrices, shifts, q, rows, phases):
    n = phases.shape[1]
    old = np.zeros(4, dtype=np.int64)
    i = 0
    for r in range(len(ends)):
        kind = kinds[r]
        parts = 4 if pair[kind] else 2
        while i < ends[r]:
            for half in range(2):
                for g in range(n):
                    for k in range(parts):
                        old[k] = rows[4 * (qudits[i] if k < 2 else targets[i]) + 2 * half + (k & 1), g]
                        phases[half, g] = (phases[half, g] + shifts[kind, k] * old[k]) % q
                    for j in range(parts):
                        total = 0
                        for k in range(parts):
                            total = (total + matrices[kind, 4 * j + k] * old[k]) % q
                        rows[4 * (qudits[i] if j < 2 else targets[i]) + 2 * half + (j & 1), g] = total
            i += 1


@lru_cache(maxsize=16)
def _gate_tables(q):
    """
    What each gate id does to the generators, read off sdim._pauli_run: (pair, table) at q = 2, else
    (pair, matrices, shifts), in the form that the kernels take.
    """
    pair = np.zeros(_MUL + 1, dtype=np.int64)
    pair[list(_PAIRS)] = 1
    data = GateData(q)
    if q == 2:
        table = np.zeros((_MUL + 1, 16), dtype=np.uint8)
        table[:] = np.arange(16)
    else:
        matrices, shifts = np.zeros((_MUL + 1, 16), dtype=np.int64), np.zeros((_MUL + 1, 4), dtype=np.int64)
        matrices[:, ::5] = 1
    for gate in range(1, 14):
        circuit = Circuit(2, q)
        circuit.add_gate(data.get_gate_name(gate), 0, *([1] if pair[gate] else []))
        run = PauliRun(circuit)
        if q == 2:
            for p in range(16 if pair[gate] else 4):
                x, z, phase = run.after([p & 1, p >> 2 & 1], [p >> 1 & 1, p >> 3 & 1])
                table[gate, p] = x[0] | z[0] << 1 | x[1] << 2 | z[1] << 3 | phase << 4
            continue
        for k in range(4 if pair[gate] else 2):
            x, z = np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64)
            (z if k & 1 else x)[k >> 1] = 1
            x, z, phase = run.after(x, z)
            matrices[gate, k::4] = x[0], z[0], x[1], z[1]
            shifts[gate, k] = (phase - (q + 1) // 2 * sum(int(a) * int(b) for a, b in zip(x, z))) % q
    return (pair, table) if q == 2 else (pair, matrices, shifts)


class StateValues:
    """
    A snapshot of a stabilizer state for many expectation values with gates between them.

    Gates go to this object from then on, with `do`.  A later gate on the tableau that it was made from does not
    change it, and `do` does not change that tableau.

    Attributes:
        num_qudits, dimension (int): Those of the state.
    """

    def __init__(self, state):
        """
        Args:
            state (ExtendedTableau or CliffordTableau): The state, or U for the state U|0...0>.
        """
        if isinstance(state, _clifford_tableau.CliffordTableau):
            state = state.to_state()
        q = _clifford_tableau.check_dimension(state.dimension)
        self.num_qudits, self.dimension = n, q = int(state.num_qudits), q
        order = 4 if q == 2 else q
        arrays = [np.ascontiguousarray(a if a.dtype == np.int64 else a % order, dtype=np.int64) for a in (
            state.x_block, state.z_block, state.phase_vector,
            state.destab_x_block, state.destab_z_block, state.destab_phase_vector)]
        self._rows = np.zeros((4 * n, (n + 63) // 64 if q == 2 else n), dtype=_state_type(q))
        self._phases = np.zeros((4, (n + 63) // 64), np.uint64) if q == 2 else np.zeros((2, n), np.int64)
        module = _backend._choose(_clifford_tableau._BACKEND)
        size = () if q == 2 else (q,)
        if module is not None:
            pack = module.state_pack_qubits if q == 2 else module.state_pack_qudits
            pack(*arrays, *size, self._rows, self._phases, _backend.native_isa())
        else:
            pack = _pack_qubits if q == 2 else _pack_qudits
            pack(np.stack([arrays[i] for i in (0, 1, 3, 4)]), np.stack([arrays[2], arrays[5]]), *size, self._rows,
                 self._phases)

    def do(self, circuit) -> None:
        """
        Applies a circuit of Clifford gates to the state.  A circuit that is refused leaves it as it is.

        Raises:
            ValueError: For what sdim._pauli_run.PauliRun refuses, and for a circuit of another dimension or with
                more qudits than the state.
        """
        n, q = self.num_qudits, self.dimension
        if circuit.dimension != q or circuit.num_qudits > n:
            raise ValueError(f"The circuit has {circuit.num_qudits} qudits of dimension {circuit.dimension}, and the "
                             f"state {n} of dimension {q}.")
        ends, gates, qudits, targets, params = _operations(circuit)
        PauliRun._check_gates(gates, circuit)
        pair, *tables = _gate_tables(q)
        kinds = np.where(gates < 14, gates, _SKIP)
        scaled = np.flatnonzero(gates == _MUL).tolist()
        if scaled:
            scalars = {}
            for row in scaled:
                c = mul_scalar(params(row), q)
                if q > 2:
                    kinds[row] = scalars.setdefault(c, len(pair) + len(scalars))
            if q > 2:
                more = np.zeros((len(scalars), 16), dtype=np.int64)
                more[:, 0], more[:, 5] = list(scalars), [pow(c, -1, q) for c in scalars]
                pair = np.append(pair, np.zeros(len(scalars), dtype=np.int64))
                tables = np.concatenate([tables[0], more]), np.concatenate([tables[1], more[:, 1:5] * 0])
        # The annotations may name anything.
        sizes = np.diff(ends, prepend=np.int64(0))
        if (kinds == _SKIP).any():
            kept = np.repeat(kinds != _SKIP, sizes)
            qudits, targets = qudits[kept], targets[kept]
            sizes, kinds = sizes[kinds != _SKIP], kinds[kinds != _SKIP]
            ends = np.cumsum(sizes)
        operations = [np.ascontiguousarray(a, dtype=np.int64) for a in (ends, kinds, qudits, targets)]
        size = n if q == 2 else q
        module = _backend._choose(_clifford_tableau._BACKEND)
        if module is not None:
            apply = module.state_gates_qubits if q == 2 else module.state_gates_qudits
            fits = apply(*operations, pair, *tables, size, self._rows, self._phases, _backend.native_isa())
        else:
            fits = _gates_fit(*operations, pair, n)
            if fits:
                (_gates_qubits if q == 2 else _gates_qudits)(*operations, pair, *tables, size, self._rows, self._phases)
        if not fits:
            PauliRun(circuit)       # raises the error that names the operation
            raise ValueError("The circuit acts on qudits that the state doesn't have.")

    def phases(self, observables: PauliString) -> np.ndarray:
        """What sdim._expectation.expectation_phases gives."""
        return self._phases_of(observables, observables._read())

    def _phases_of(self, observables, v):
        """`phases` of the value v of observables."""
        n, q, shape = self.num_qudits, self.dimension, v.shape[:-1]
        if v.dimension != q or v.shape[-1] != n:
            raise ValueError(f"The strings have {v.shape[-1]} qudits of dimension {v.dimension}, and "
                             f"the state {n} of dimension {q}.")
        x, z = (np.ascontiguousarray(part).reshape(-1, self._rows.shape[1] if n else 0)
                for part in v.as_words())
        if q == 2:
            phase = v.phase
        else:
            now, phase = observables._value_and_weyl()
            if now is not v:            # written meanwhile: the sign of v itself
                phase = v.weyl_phase()
        phase = np.array(phase, dtype=np.int64).reshape(-1)
        out = np.empty(phase.shape, dtype=np.int64)
        if n == 0:
            return phase.reshape(shape)
        module = _backend._choose(_clifford_tableau._BACKEND)
        size = n if q == 2 else q
        arguments = self._rows, self._phases, size, x, z, phase, out
        if module is not None:
            (module.state_values_qubits if q == 2 else module.state_values_qudits)(*arguments, _backend.native_isa())
        else:
            (_values_qubits if q == 2 else _values_qudits)(*arguments)
        return out.reshape(shape)

    def values(self, observables: PauliString) -> np.ndarray:
        """What sdim._expectation.expectation_values gives."""
        from ._expectation import expectation_values
        return expectation_values(self, observables)

    def to_state(self) -> ExtendedTableau:
        """The tableau of the state, with int64 blocks of its own."""
        n, q = self.num_qudits, self.dimension
        if q == 2:
            bits = np.unpackbits(self._rows.astype("<u8").view(np.uint8), axis=1, count=n, bitorder="little")
            planes = np.unpackbits(self._phases.astype("<u8").view(np.uint8), axis=1, count=n, bitorder="little")
            phases = planes[::2].astype(np.int64) + 2 * planes[1::2]
        else:
            bits, phases = self._rows, self._phases.copy()
        blocks = [bits[part::4].astype(np.int64) for part in range(4)]
        if q > 2:
            half = (q + 1) // 2
            for h in range(2):
                pairs = np.zeros(n, dtype=np.int64)
                for x, z in zip(blocks[2 * h], blocks[2 * h + 1]):
                    pairs = (pairs + x * z) % q
                phases[h] = (phases[h] + half * pairs) % q
        return ExtendedTableau(num_qudits=n, dimension=q, x_block=blocks[0], z_block=blocks[1], phase_vector=phases[0],
                               destab_x_block=blocks[2], destab_z_block=blocks[3], destab_phase_vector=phases[1])
