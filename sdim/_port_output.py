"""
The output register of a port segment: residual Paulis, rotated axes and signs (section 25.6 of `MAGIC.md`).

After the noisy circuit the state is W(P) prod_g S_{Q_g}(eta_g) |Psi>, up to the measurement results,
with |Psi> the noiseless state. This module reads P and the labels of the axes Q_g on the output register
from two sweeps of the circuit, one that ends with an M of every output qudit and one that ends with
an M_X, and it finds the sign of a Pauli on the register from the records of a shot.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._arrays import same_array
from .circuit import Circuit, _own_operations


class PlanStructure(NamedTuple):
    """
    What the faults of one group do to the output register: `Segment.plan_structure(key)`.

    The noisy state is W(prefix) prod_i S_{Q_i}(exponents[i]) applied to the noiseless state, up to a
    phase, then projected on the measurement results. The axis is Q_i = w^p W(paulis[i]) on the register. The power p
    is phases[i] plus what the axis does outside the register, which can depend on the random records. In a shot of
    the group it is

        p = phases[i] + reads[i] . y  (mod q),

    where y is the shot's row of `Result.detectors`, `Result.observables` and `Result.decisions`, in this
    order. The noiseless state is the one with the records that the shot would have without its faults.
    This is exact where `fixed[i]` is True. When it is True for every axis, the
    product gives the state of the shot. An axis with `fixed[i]` False changes a record, or its phase needs a
    record that no detector, observable or declared decision gives, or it acts on a qudit that nobody reads. Then no
    rotation of the register alone stands for it, and phases[i] and reads[i] are 0. `Result.signs` has the signs of the
    Paulis of the state in every shot, for these too.

    Attributes:
        axes (np.ndarray): int64[k]: the rotated axes, numbered as in `Segment.analysis`.
        exponents (np.ndarray): int64[k]: eta_g of (4.1) mod q, and of (19.5) mod 4 at q = 2, where
            S_Q(eta) = exp(-i pi/4 eta Q). Gates on one Pauli can be listed as several axes.
        paulis (np.ndarray): int64[k, 2 n]: Q_g on the n output qudits, the X powers and then the Z powers.
        prefix (np.ndarray): int64[2 n]: the residual Pauli P in the same layout.
        phases (np.ndarray): int64[k]: the constant part of the power of w in front of each axis.
        reads (np.ndarray): int64[k, targets]: its dependence on the values of the shot.
        fixed (np.ndarray): bool[k]: whether phases and reads give the whole axis.
    """

    axes: np.ndarray
    exponents: np.ndarray
    paulis: np.ndarray
    prefix: np.ndarray
    phases: np.ndarray
    reads: np.ndarray
    fixed: np.ndarray


class Signs(NamedTuple):
    """
    Whether each state is an eigenstate of each Pauli, and of which eigenvalue: `Result.signs`.

    Attributes:
        definite (np.ndarray): bool[rows, paulis]: True when W|psi> = w^k |psi> follows from the records.
        exponent (np.ndarray): int64[rows, paulis]: k mod q where definite, 0 elsewhere.
    """

    definite: np.ndarray
    exponent: np.ndarray

    def signs(self) -> np.ndarray:
        """At q = 2, xtim's table: int8, +1 or -1 where definite and 0 elsewhere."""
        if self.exponent.size and int(self.exponent.max()) > 1:
            raise ValueError("signs() is the table of q = 2: read definite and exponent at q > 2")
        return np.where(self.definite, 1 - 2 * self.exponent, 0).astype(np.int8)


class OutputTable:
    """
    The fault table of a circuit with its records and its output register as targets.

    The targets are the `n_records` targets of the segment (detectors, observables, declared decisions),
    then the reads Z_v of the output qudits and the reads X_v^-1. A fault W(a, b) at the end shifts them by a and b.
    """

    def __init__(self, circuit: Circuit, output: list, decisions: list, axes):
        from .magic import MagicCircuitError, _analyze, _build_model

        n = len(output)
        self.output = list(output)
        analyses = []
        for gate in ("M", "M_X"):
            copy = Circuit(circuit.num_qudits, circuit.dimension)
            copy.operations.extend(_own_operations(circuit))
            first = sum(op.name in ("M", "M_X") for op in circuit.operations)
            for v in output:
                copy.add_gate(gate, v)
            for text in [*decisions, *(f"rec[{first + i}]" for i in range(n))]:
                copy.add_gate("LOGICAL_OBSERVABLE", expr=text)
            analyses.append(_analyze(copy, True, check=False, noise=True))
        for an, _ in analyses:
            if not same_axes(an, axes):
                raise MagicCircuitError("OUTPUT_AXES", "the T gates of this circuit merge in another way when its "
                                        "output register is read, so the port has no output declaration for it")
        # A model leaves out the faults that act as another value of a gauge coin (`_gauge_shifts`). That test
        # reads one sweep, and the residual Pauli needs every fault, so none are left out here.
        analyses = [(an, (*faults[:4], np.zeros_like(faults[4]))) for an, faults in analyses]
        seen = np.logical_or.reduce([np.diff(faults[1]) > 0 for _, faults in analyses])
        z, x = (_build_model(an, faults, False, seen=seen) for an, faults in analyses)
        self._faults = [faults[1:4] for _, faults in analyses]
        self.analysis = z._axes
        self._z, self.dimension = z, int(z.dimension)
        self._n_decisions = len(decisions)
        # The sweep of the circuit itself, whose register nothing measures.
        self._sweep, self._forward, self._phases = axes._sweep, None, {}
        self.n_records = int(z._axes.num_targets) - n
        # The rows of the first model, with the X reads of the second one after them.
        rows = len(z.f_ptr) - 1
        parts = [np.repeat(np.arange(rows), np.diff(m.f_ptr)) for m in (z, x)]
        keep = np.asarray(x.f_target) >= self.n_records
        row = np.concatenate((parts[0], parts[1][keep]))
        order = np.argsort(row, kind="stable")
        self.f_ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=rows)))).astype(np.int64)
        self.f_target = np.concatenate((z.f_target, np.asarray(x.f_target)[keep] + n)).astype(np.int64)[order]
        self.f_value = np.concatenate((z.f_value, np.asarray(x.f_value)[keep])).astype(np.int64)[order]
        self.tau_ptr, self.tau_axis, self.tau_value = z.tau_ptr, z.tau_axis, z.tau_value
        # Q_g on the register, from the rows img of the reads.
        self.paulis = np.zeros((int(z._axes.num_axes), 2 * n), dtype=np.int64)
        for shift, an in ((0, z._axes), (n, x._axes)):
            hit = np.asarray(an.img_target) >= self.n_records
            axis = np.repeat(np.arange(len(an.img_ptr) - 1), np.diff(an.img_ptr))
            self.paulis[axis[hit], np.asarray(an.img_target)[hit] - self.n_records + shift] = \
                np.asarray(an.img_value)[hit] % self.dimension

    def fault_entries(self) -> tuple:
        """(unit fault, row, value, number of rows) of every total of a unit fault, the reads of the register included."""
        parts, n = [], len(self.output)
        for (ptr, target, value), second in zip(self._faults, (False, True)):
            unit, target, value = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr)), np.asarray(target), np.asarray(value)
            read = (target >= self.n_records) & (target < self.n_records + n)
            if second:
                parts.append((unit[read], target[read] + n, value[read]))
            else:
                parts.append((unit, np.where(target >= self.n_records + n, target + n, target), value))
        size = self.n_records + 2 * n + int(self.analysis.num_axes)
        return (*(np.concatenate(p) for p in zip(*parts)), size)

    @property
    def num_mechanisms(self) -> int:
        return self._z.num_mechanisms

    @property
    def probability(self):
        return self._z.probability

    def rows(self, m: int):
        return self._z.rows(m)

    def table(self, m: int):
        return self._z.table(m)

    def prefix(self, F: dict, T: dict) -> np.ndarray:
        """P of (4.1) and (19.5) on the register, from the totals (F, T) per axis."""
        d = self.dimension
        out = np.zeros(self.paulis.shape[1], dtype=np.int64)
        for t, v in F.items():
            if t >= self.n_records:
                out[t - self.n_records] = v % d
        if d > 2:
            half = int(self.analysis.lam) * ((d + 1) // 2) % d
            for g, t in T.items():
                scale = half * int(self.analysis.axis_sign[g]) % d * t % d * t % d
                out = (out + scale * self.paulis[g]) % d
        return out

    def structure(self, F: dict, T: dict) -> PlanStructure:
        """The plan structure of the totals (F, T)."""
        d = self.dimension
        axes, exponents = [], []
        for g, t in sorted(T.items()):
            w = int(self.analysis.axis_sign[g])
            e = -w * (t % 2) % 4 if d == 2 else int(self.analysis.lam) * w % d * t % d
            if e:
                axes.append(g)
                exponents.append(e)
        picked = np.array(axes, dtype=np.int64)
        phases = np.zeros(len(axes), dtype=np.int64)
        reads = np.zeros((len(axes), self.n_records), dtype=np.int64)
        fixed = np.zeros(len(axes), dtype=bool)
        for i, g in enumerate(axes):
            found = self._phase(g)
            # The phase follows from the records without the faults. A rotation that changes them leaves none.
            if found is None or any(sum(found[1][t] * v for t, v in self._moved(h).items()) % d for h in axes):
                continue
            fixed[i], reads[i] = True, found[1]
            phases[i] = (found[0] - sum(int(found[1][t]) * v for t, v in F.items() if t < self.n_records)) % d
        return PlanStructure(picked, np.array(exponents, dtype=np.int64), self.paulis[picked], self.prefix(F, T),
                             phases, reads, fixed)

    def _moved(self, g: int) -> dict:
        """The targets among the records that a rotation about axis g changes."""
        an = self.analysis
        first, last = int(an.img_ptr[g]), int(an.img_ptr[g + 1])
        return {t: v for t, v in zip(an.img_target[first:last].tolist(), an.img_value[first:last].tolist())
                if t < self.n_records}

    def _phase(self, g: int) -> tuple | None:
        """(constant, reads) of axis g on the noiseless state, for the values y of the targets that `Result` gives."""
        if g not in self._phases:
            if self._forward is None:
                from ._port_axes import ForwardAxes
                self._forward = ForwardAxes(self._sweep, self.n_records)
            found = self._forward.on_register(g, self.output)
            if found is not None:
                phase, reads = found
                # A detector or an observable is given as the shift from its noiseless value.
                shifted = self.n_records - self._n_decisions
                phase += sum(int(r) * int(v) for r, v in zip(reads[:shifted], self.analysis.reference[:shifted]))
                found = phase % self.dimension, [int(r) for r in reads]
            self._phases[g] = found
        return self._phases[g]


def same_axes(a, b) -> bool:
    """Whether two analyses number the same T gates in the same way, chains included."""
    from .magic import _chain_lists

    if len(a.axis_sign) != len(b.axis_sign):
        return False
    return (same_array(a.axis_instruction, b.axis_instruction) and same_array(a.axis_sign, b.axis_sign)
            and _chain_lists(a)[:3] == _chain_lists(b)[:3])


def read_pauli(pauli, output: list, d: int, num_qudits: int) -> tuple:
    """
    A Pauli on the output register as {qudit: (x, z)} and the exponent of a scalar in front.

    It is a string in the circuit's qudits ("X0*Z3^2", as `expectation_model` reads it), or (x, z) with
    the powers per output qudit, the Weyl operator W(x, z). At q = 2 xtim's (x, z, phase) is read
    too, i^phase X^x Z^z, when it is Hermitian.
    """
    from ._magic_expectations import parse_pauli

    if isinstance(pauli, str):
        factors, scalar = parse_pauli(pauli, d, num_qudits), 0
        outside = sorted(set(factors) - set(output))
        if outside:
            raise ValueError(f"the Pauli {pauli!r} acts on qudits {outside}, which are not in the output register {output}")
        return factors, scalar
    if not isinstance(pauli, (tuple, list)) or len(pauli) not in (2, 3):
        raise TypeError(f"a Pauli is a string or (x powers, z powers), not {pauli!r}")
    x, z = (np.asarray(p) for p in pauli[:2])
    if x.shape != (len(output),) or z.shape != (len(output),) or x.dtype.kind not in "iub" or z.dtype.kind not in "iub":
        raise ValueError(f"the X and Z powers of a Pauli are integer arrays of length {len(output)}, the output register")
    x, z = ([int(v) % d for v in p] for p in (x, z))
    scalar = 0
    if len(pauli) == 3:
        if d != 2:
            raise ValueError("a Pauli with a phase, (x, z, phase), is xtim's form at q = 2")
        # W(x, z) = i^(x.z) X^x Z^z.
        twice = int(pauli[2]) - sum(a * b for a, b in zip(x, z))
        if twice % 2:
            raise ValueError("the Pauli i^phase X^x Z^z is not Hermitian, so it has no sign")
        scalar = twice // 2 % 2
    return {q: (a, b) for q, a, b in zip(output, x, z) if a or b}, scalar


class SignRule:
    """
    When the records of a shot fix the value of one Pauli on the register, and how (section 25.6).

    The Pauli is measured at the end of a copy of the circuit and is one more target. `relation(chain)`
    looks for a combination of targets with a fixed value that holds it.
    """

    def __init__(self, circuit: Circuit, decisions: list, factors: dict, axes):
        from ._magic_expectations import _gadget
        from .magic import MagicCircuitError, _analyze, _true_kappa

        d = circuit.dimension
        n = circuit.num_qudits
        copy = Circuit(n + 1, d)
        copy.operations.extend(_own_operations(circuit))
        first = sum(op.name in ("M", "M_X") for op in circuit.operations)
        _gadget(copy, n, factors, d)
        for text in [*decisions, f"rec[{first}]"]:
            copy.add_gate("LOGICAL_OBSERVABLE", expr=text)
        an, _ = _analyze(copy, True, check=False, noise=True)
        if not same_axes(an, axes):
            raise MagicCircuitError("OUTPUT_AXES", "the T gates of this circuit merge in another way when this Pauli "
                                    "is read, so its sign is not available")
        self._an, self.dimension = an, d
        self.target = int(an.num_targets) - 1
        self.n_fixed = self.target - len(decisions)
        self._found: dict = {}
        if d == 2:
            from ._magic_qubit_decisions import find_ties
            self._ties, _ = find_ties(an, self.n_fixed, list(range(len(decisions) + 1)), an.reference, refuse=False)
            return
        # Per target the axes it does not commute with, as {axis: s} with s = -img.
        self._shift = {t: {} for t in range(self.target + 1)}
        ptr = an.img_ptr.tolist()
        for g in range(len(ptr) - 1):
            for t, v in zip(an.img_target[ptr[g]:ptr[g + 1]].tolist(), an.img_value[ptr[g]:ptr[g + 1]].tolist()):
                if v % d:
                    self._shift[t][g] = -v % d
        self._kappa = {g: _true_kappa(an, g) for g in range(len(ptr) - 1)}
        # (D1) on the combinations of the decisions and the Pauli: a basis in which only the last one holds the Pauli.
        rows = []
        for t in range(self.n_fixed, self.target + 1):
            form: dict = {}
            for g, s in self._shift[t].items():
                w = int(an.axis_sign[g]) * s % d
                items = sorted(self._kappa[g].items())
                for i, (a, y) in enumerate(items):
                    for b, z in items[i:]:
                        _put(form, (a, b), w * y % d * z % d, d)
            rows.append((form, {t: 1}))
        self._combos = _relations(rows, d)
        # The noiseless coin row of each target, f_0 = zeta - lam sum w s b kappa.
        self._row = {t: self._coin_row(t, {c: int(v) for c, v in an.zeta(t).items()}, an.axis_phase)
                     for t in range(self.n_fixed, self.target + 1)}

    def _coin_row(self, t: int, start: dict, mean) -> dict:
        """start - lam sum_g w_g s_g mean_g kappa_g over the axes that target t does not commute with."""
        d, an = self.dimension, self._an
        out = {c: v % d for c, v in start.items() if v % d}
        for g, s in self._shift[t].items():
            scale = -int(an.lam) * int(an.axis_sign[g]) % d * s % d * (int(mean[g]) % d) % d
            if scale:
                for c, y in self._kappa[g].items():
                    _put(out, c, scale * y % d, d)
        return out

    def relation(self, chain: dict) -> tuple | None:
        """
        (value, coefficients): the Pauli's exponent is value + sum coefficients[t] x_t, or None when it is not fixed.

        `chain` holds the chain totals of the faults. x_t is the value of target t minus what F
        gives it: the shift from the noiseless value for a detector or an observable, the raw
        value for a decision. The Pauli's own F is added to the exponent.
        """
        key = tuple(sorted(chain.items()))
        if key not in self._found:
            self._found[key] = self._qubit(chain) if self.dimension == 2 else self._odd(chain)
        return self._found[key]

    def _qubit(self, chain: dict) -> tuple | None:
        from .magic import _terms

        last = self.target - self.n_fixed
        plan = self._ties.plan(self._ties.key(_terms(self._an, [chain])[0]))
        if last in plan.coins[last]:
            return None
        return plan.constant[last], {**dict.fromkeys(plan.shifts[last], 1),
                                     **{self.n_fixed + k: 1 for k in plan.coins[last]}}

    def _odd(self, chain: dict) -> tuple | None:
        from .magic import _expand

        d, an = self.dimension, self._an
        T = _expand(an, chain)
        turned = {t for t in range(self.target + 1) if any(g in T for g in self._shift[t])}
        mean = np.zeros(len(an.axis_sign), dtype=np.int64)
        for g, t in T.items():
            mean[g] = t
        rows = [(self._coin_row(t, {}, mean), {t: 1}) for t in range(self.n_fixed) if t in turned]
        for combo in self._combos:
            row: dict = {}
            for t, c in combo.items():
                for part in (self._row[t], self._coin_row(t, {}, mean) if t in turned else {}):
                    for k, y in part.items():
                        _put(row, k, c * y % d, d)
            rows.append((row, dict(combo)))
        found = next((tag for tag in _relations(rows, d) if tag.get(self.target)), None)
        if found is None:
            return None
        inverse = pow(found[self.target], -1, d)
        J = {t: c * inverse % d for t, c in found.items()}
        # The exponent of E w^(J . x) by (24.9), whose sum over the coins is 1 here.
        inv2 = (d + 1) // 2
        value, ninth = 0, 0
        shift: dict = {}
        for t, c in J.items():
            value += c * int(an.target_phase[t])
            for g, s in self._shift[t].items():
                _put(shift, g, c * s % d, d)
        for g, s in shift.items():
            w = int(an.axis_sign[g])
            mu = (int(an.axis_phase[g]) + int(mean[g])) % d
            value -= int(an.lam) * w * s % d * inv2 % d * (mu * mu % d)
            if d > 3:
                value -= int(an.lam) * w * (s * s % d * s % d) % d * pow(24, -1, d)
            else:
                ninth -= 2 * w * (2 * s % 3) ** 3
        if ninth % 3:
            raise RuntimeError("a fixed combination of records has a value that is not a power of w")
        value += ninth // 3
        for t, c in J.items():
            if t < self.n_fixed:
                value -= c * int(an.reference[t])
        return value % d, {t: -c % d for t, c in J.items() if t != self.target}


def _put(row: dict, key, value: int, d: int) -> None:
    v = (row.get(key, 0) + value) % d
    if v:
        row[key] = v
    else:
        row.pop(key, None)


def _relations(rows: list, d: int) -> list:
    """
    The combinations of (row, tag) pairs whose rows add up to nothing, as the sums of their tags.

    The combination that a row completes holds that row and earlier ones only, so a tag that only the last
    row has is in at most one combination, the last one.
    """
    basis: dict = {}
    out = []
    for row, tag in rows:
        row, tag = dict(row), dict(tag)
        while row:
            pivot = min(row)
            found = basis.get(pivot)
            if found is None:
                inverse = pow(row[pivot], -1, d)
                basis[pivot] = ({k: v * inverse % d for k, v in row.items()},
                                {k: v * inverse % d for k, v in tag.items()})
                break
            scale = -row[pivot] % d
            for part, other in ((row, found[0]), (tag, found[1])):
                for k, v in other.items():
                    _put(part, k, scale * v % d, d)
        else:
            out.append(tag)
    return out
