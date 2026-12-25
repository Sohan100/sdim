"""
The tableau at the end of a noiseless circuit, with the random outcomes as symbols (sdim._symbol_run).

A circuit with measurements leaves the state U(s)|0...0>, where s has one symbol for each random record.  An outcome
changes the state by a Pauli string only, so U(s) = U X^x(s) for one tableau U, and x_i(s) is a constant plus a sum of
symbols.  `SymbolTableau` has the images of the generators under U(s), the rows, and under its inverse, the adjoint
rows.  The rows of X_0, X_1, ... have no symbols.  A state does not fix them, and other choices are as good.

We find the phases of the stabilizers as follows:

1. One shot of the tableau simulator gives the labels of the rows, which no outcome changes.
2. We append a measurement of each stabilizer D_i to the circuit.  A qudit more, in a sum of all |k>, applies D_i^k.
   Its record e_i(s) in the run with symbols is then the power of w for which D_i has the eigenvalue w^e_i(s).
3. The row of Z_i is D_i times w^-e_i(s), which has the eigenvalue 1.

The rows with symbols and the adjoint rows are those of A. Nasrallah and Y. Kholodov, arXiv:2612.28715, Sections 3.6
and 5, for every prime q.
"""

from __future__ import annotations

import random

import numpy as np

from ._arrays import same_array
from ._clifford_tableau import CliffordTableau
from ._pauli_string import PauliString
from ._symbol_run import SymbolRun, circuit_arrays
from .circuit import Circuit

_H, _H_INV, _P, _CNOT, _CNOT_INV, _CZ, _CZ_INV, _M, _RESET, _MUL, _FEEDBACK = 5, 6, 7, 9, 10, 11, 12, 14, 16, 22, 33


def is_proper(xs: PauliString, zs: PauliString) -> bool:
    """
    Whether arrays of n strings on n qudits are the images of X_0, X_1, ... and Z_0, Z_1, ... under some Clifford
    operation: at q = 2 each has a real sign, and they have the commutators of the generators.
    """
    if xs.dimension != zs.dimension or xs.num_qudits != zs.num_qudits:
        raise ValueError("The strings have different dimensions or numbers of qudits.")
    n = xs.num_qudits
    if xs.shape != (n,) or zs.shape != (n,):
        return False
    if xs.dimension == 2 and ((xs.weyl_phase | zs.weyl_phase) & 1).any():
        return False
    one = PauliString.from_factors({0: (1, 0)}, xs.dimension, 1), PauliString.from_factors({0: (0, 1)}, xs.dimension, 1)
    unit = int(one[0].commutator(one[1]))
    return (not xs.commutators().any() and not zs.commutators().any()
            and same_array(xs.commutators(zs), unit * np.eye(n, dtype=np.int64)))


def _powers(q: int, slot: list, gates: tuple, power: np.ndarray, helper: int, qudits: np.ndarray, inverses: dict):
    """Appends w^(power k v) or v += power k to `slot`, for k on the helper and v on each qudit.  Power 0 is no gate."""
    plain = (power == 1) | (power == q - 1)
    other = (power != 0) & ~plain
    zero = np.zeros_like(power)
    back = zero
    if other.any():
        back = np.array([inverses.setdefault(v, pow(v, -1, q) if v else 0) for v in power.tolist()], dtype=np.int64)
    # v += power k is v -> v / power -> v / power + k -> v + power k, and w^(power k v) has w^(k v) between v -> power v.
    before, after = (back, power) if gates[0] == _CNOT else (power, back)
    code = np.where(power == q - 1, gates[1], gates[0]) if q > 2 else np.full_like(power, gates[0])
    held = np.full_like(power, helper)
    scale = np.full_like(power, _MUL)
    slot += [(other, scale, qudits, zero, before, after), (power != 0, code, held, qudits, zero, zero),
             (other, scale, qudits, zero, after, before)]


def _with_measurements(arrays: tuple, strings: PauliString) -> tuple:
    """circuit_arrays of a circuit on n qudits, with a measurement of each string on qudit n and a RESET after it."""
    strings = strings._now()
    n, q, count = strings.num_qudits, strings.dimension, len(strings.x)
    x, z = strings.x.astype(np.int64), strings.z.astype(np.int64)
    row, qudit = np.nonzero(x | z)
    x, z = x[row, qudit], z[row, qudit]
    slots: list = []
    inverses: dict = {}
    if q == 2:
        # Y = i X Z, and P gives i for each Y to k = 1.
        _powers(q, slots, (_CZ, _CZ_INV), z, n, qudit, inverses)
        _powers(q, slots, (_CNOT, _CNOT_INV), x, n, qudit, inverses)
        factors = np.bincount(row, weights=x & z, minlength=count).astype(np.int64) % 4
    else:
        # The k-th power of w^(xz/2) X^x Z^z is Z^(kz/2) X^(kx) Z^(kz/2).
        half = np.where(x != 0, z * ((q + 1) // 2) % q, z)
        _powers(q, slots, (_CZ, _CZ_INV), half, n, qudit, inverses)
        _powers(q, slots, (_CNOT, _CNOT_INV), x, n, qudit, inverses)
        _powers(q, slots, (_CZ, _CZ_INV), np.where(x != 0, half, 0), n, qudit, inverses)
        factors = np.zeros(count, dtype=np.int64)
    used = np.stack([slot[0] for slot in slots], axis=1)
    columns = [np.stack([slot[k] for slot in slots], axis=1)[used] for k in range(1, 6)]
    owner = np.broadcast_to(row[:, None], used.shape)[used]
    # Around the gates of each string, H before them, and P^factors, H_INV, M and RESET after them.
    lines = np.arange(count)
    around = [(lines, _H)], [(lines[factors > k], _P) for k in range(3)] + [(lines, gate) for gate in (_H_INV, _M, _RESET)]
    owners = [*(rows for rows, _ in around[0]), owner, *(rows for rows, _ in around[1])]
    order = np.argsort(np.concatenate(owners), kind="stable")

    def join(k, value):
        parts = [np.full(len(rows), value(gate), dtype=np.int64) for rows, gate in around[0]]
        parts.append(columns[k])
        parts += [np.full(len(rows), value(gate), dtype=np.int64) for rows, gate in around[1]]
        return np.concatenate(parts)[order]
    more = [join(0, lambda gate: gate), join(1, lambda gate: n), *(join(k, lambda gate: 0) for k in (2, 3, 4))]
    ends, gates, qudits, targets, first, second = arrays
    size = len(qudits)
    return (np.concatenate((ends, size + 1 + np.arange(len(order)))), np.concatenate((gates, more[0])),
            np.concatenate((qudits, more[1])), np.concatenate((targets, more[2])),
            np.concatenate((first, more[3])), np.concatenate((second, more[4])))


def _without_feedback(circuit) -> Circuit:
    """The circuit without its FEEDBACK, for sdim.Program, which refuses it.  Pauli strings change no labels."""
    made = Circuit(circuit.num_qudits, circuit.dimension)
    for op in circuit.operations:
        if op.gate_id != _FEEDBACK:
            made.add_gate(op.gate_name, op.qudit_index, op.target_index, **(op.params or {}))
    return made


class SymbolTableau:
    """
    The images of the generators under U(s), the operation that leaves the state of a circuit with outcomes s.

    Attributes:
        num_qudits, dimension (int): Those of the circuit.
        num_symbols (int): How many records of the circuit are random.  Symbol f is the f-th of them, as in SymbolRun.
        tableau (CliffordTableau): U(0), for random outcomes that are all 0.
        start, symbol, coef (np.ndarray): The row of Z_i has w to the power of the sum of coef[k] s[symbol[k]] over
            k = start[i] .. start[i + 1] - 1 in front of its string of `tableau`, with -1 for w at q = 2.
    """

    def __init__(self, circuit, *, backend: str = "auto"):
        """
        Args:
            circuit (Circuit): What SymbolRun takes: Clifford gates, M, M_X, RESET and FEEDBACK.
            backend (str): As in SymbolRun.

        Raises:
            ValueError: For what SymbolRun refuses.
        """
        from .program import Program
        from .tableau._draws import with_private_draws

        n, q = int(circuit.num_qudits), int(circuit.dimension)
        self.num_qudits, self.dimension = n, q
        run = SymbolRun(circuit, backend=backend)
        self.num_symbols = run.num_symbols
        arrays = circuit_arrays(circuit)
        # The labels do not depend on the outcomes, and the generators of the caller stay as they are.
        program = Program(_without_feedback(circuit) if (arrays[1] == _FEEDBACK).any() else circuit)

        def shot():
            program.simulate()
            return program.stabilizer_tableau

        state = with_private_draws(random.Random(0), shot)
        made = CliffordTableau.from_state(state)
        zs = made.zs
        whole = SymbolRun._of_arrays(n + 1, q, _with_measurements(arrays, zs), circuit.gate_data,
                                     backend=backend)
        if whole.num_symbols != run.num_symbols:
            raise RuntimeError("the measurement of a stabilizer is random")
        # Every other record from here on is that of a RESET.
        first = run.num_records
        records = np.arange(first, first + 2 * n, 2)
        sizes = whole.start[records + 1] - whole.start[records]
        self.start = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(sizes)))
        terms = np.arange(self.start[-1]) + np.repeat(whole.start[records] - self.start[:-1], sizes)
        self.symbol, self.coef = whole.symbol[terms], (q - whole.coef[terms]) % q
        self._unit = 2 if q == 2 else 1
        constant = self._unit * ((q - whole.constant[records]) % q)
        self.tableau = CliffordTableau._of(made.xs, zs.times_phase(constant - zs.weyl_phase))
        self._inverse: CliffordTableau | None = None

    def __len__(self) -> int:
        return self.num_qudits

    def __repr__(self) -> str:
        return f"<SymbolTableau of {self.num_qudits} qudits of dimension {self.dimension} with {self.num_symbols} symbols>"

    def _index(self, k: int, size: int) -> int:
        if not -size <= k < size:
            raise IndexError(f"There is no number {k} among {size}.")
        return k % size

    @staticmethod
    def _part(generator: str) -> bool:
        if generator not in ("X", "Z"):
            raise ValueError(f'The generator is "X" or "Z", not {generator!r}.')
        return generator == "Z"

    def row(self, generator: str, k: int) -> PauliString:
        """U X_k U^dagger or U Z_k U^dagger for random outcomes that are all 0."""
        k = self._index(k, self.num_qudits)
        return (self.tableau.zs if self._part(generator) else self.tableau.xs).row(k)

    def row_symbols(self, generator: str, k: int) -> dict:
        """The factors of the symbols in the power of w (-1 at q = 2) that comes in front of `row`, by symbol."""
        k = self._index(k, self.num_qudits)
        if not self._part(generator):
            return {}
        part = slice(self.start[k], self.start[k + 1])
        return dict(zip(self.symbol[part].tolist(), self.coef[part].tolist()))

    def adjoint_row(self, generator: str, qudit: int) -> PauliString:
        """U^dagger X_k U or U^dagger Z_k U for the qudit k, for random outcomes that are all 0."""
        qudit = self._index(qudit, self.num_qudits)
        if self._inverse is None:
            self._inverse = self.tableau.inverse()
        return (self._inverse.zs if self._part(generator) else self._inverse.xs).row(qudit)

    def adjoint_symbols(self, generator: str, qudit: int) -> dict:
        """What `row_symbols` is to `row`, for `adjoint_row`."""
        q = self.dimension
        # X^-x Z^r X^x = w^(r x) Z^r, and the row of Z_i has w^-x_i.
        powers = np.asarray(self.adjoint_row(generator, qudit).z, dtype=np.int64)
        sums: dict = {}
        for i in np.flatnonzero(powers).tolist():
            for k in range(self.start[i], self.start[i + 1]):
                f = int(self.symbol[k])
                sums[f] = (sums.get(f, 0) - int(powers[i]) * int(self.coef[k])) % q
        return {f: c for f, c in sorted(sums.items()) if c}

    def symbol_mask(self, generator: str, k: int) -> int:
        """`row_symbols` at q = 2 as an int with bit f for symbol f."""
        if self.dimension != 2:
            raise ValueError("Factors of symbols are bits at dimension 2 only.")
        return sum(1 << f for f in self.row_symbols(generator, k))

    def _outcomes(self, values) -> np.ndarray:
        values = np.asarray(values)
        if values.shape != (self.num_symbols,) or (values.size and values.dtype.kind not in "biu"):
            raise ValueError(f"The outcomes are {self.num_symbols} integers.")
        return values.astype(object) % self.dimension if values.dtype == np.uint64 else values.astype(np.int64) % self.dimension

    def with_outcomes(self, values) -> CliffordTableau:
        """U(s) for the random outcomes s = values, in the order of the circuit."""
        q, values = self.dimension, self._outcomes(values).astype(np.int64)
        products = self.coef * values[self.symbol] % q
        # Each product is below 2**31, so the sums fit.
        sums = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(products)))
        powers = (sums[self.start[1:]] - sums[self.start[:-1]]) % q
        return CliffordTableau._of(self.tableau.xs, self.tableau.zs.times_phase(self._unit * powers))

    def row_with_outcomes(self, generator: str, k: int, values) -> PauliString:
        """`row` for the random outcomes `values`."""
        values = self._outcomes(values).tolist()
        power = sum(c * values[f] for f, c in self.row_symbols(generator, k).items()) % self.dimension
        return self.row(generator, k).times_phase(self._unit * power)
