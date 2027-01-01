"""
Columns of the `PAULI_EXPECTATION` declarations that read a rotated axis (section 24.6 of `sdim/tableau/MAGIC.md`).

The expectation E of such a declaration P is a Gauss sum of size q^(-r/2) or 0, and r does not depend on the faults. So a
fault can multiply E by a phase, make it 0, or give a value to an E that was 0. `RotatedColumn` decides
which of these the noise of the circuit can do, from the unit faults of the noise gates:

- E is 0 under every set of faults: the column holds the shift F_P by the Pauli that a fault leaves at the end.
- Every fault multiplies E by a phase: the column holds it, if the phases of two gates add up when both fire.
- Some faults make E 0: they become Clifford records whose coins reach the column, if such a record is exact.

Everything else is refused, with the fault, the declaration and the two sizes.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._magic_output import _product_mod
from .magic import CosetLaw, MagicCircuitError, _add_row, _expand


def _reduce(m: np.ndarray, q: int) -> tuple:
    """The reduced row echelon form of m mod the prime q without its zero rows, and the pivot columns."""
    m = np.array(m, dtype=np.int64) % q
    pivots, row = [], 0
    for column in range(m.shape[1]):
        if row == len(m):
            break
        hit = np.flatnonzero(m[row:, column])
        if not len(hit):
            continue
        k = row + int(hit[0])
        if k != row:
            m[[row, k]] = m[[k, row]]
        m[row] = m[row] * pow(int(m[row, column]), -1, q) % q
        others = np.flatnonzero(m[:, column])
        others = others[others != row]
        m[others] = (m[others] - m[others, column][:, None] * m[row] % q) % q
        pivots.append(column)
        row += 1
    return m[:row], pivots


def _null_rows(m: np.ndarray, q: int) -> np.ndarray:
    """A basis of the x with m x = 0 mod q, as rows."""
    reduced, pivots = _reduce(m, q)
    open_ = np.ones(m.shape[1], dtype=bool)
    open_[pivots] = False
    free = np.flatnonzero(open_)
    out = np.zeros((len(free), m.shape[1]), dtype=np.int64)
    out[np.arange(len(free)), free] = 1
    if len(pivots):
        out[:, pivots] = -reduced[:, free].T % q
    return out


def _solve(m: np.ndarray, b: np.ndarray, q: int) -> np.ndarray | None:
    """One x with m x = b mod q, or None."""
    n = m.shape[1]
    reduced, pivots = _reduce(np.concatenate((m, b[:, None]), axis=1), q)
    if pivots and pivots[-1] == n:
        return None
    x = np.zeros(n, dtype=np.int64)
    x[pivots] = reduced[:, n]
    return x


class Faults(NamedTuple):
    """
    The unit faults of a circuit as one target sees them.

    Attributes:
        shift (np.ndarray): int64[faults]: F_P of each unit fault.
        turns (np.ndarray): int64[faults, axes]: its totals T_g on the axes that P reads.
        gates (list): Per noise gate, its unit faults and the combinations that its channel applies, as
            generators (indices, int64[generators, indices]).
        applied (list): Per noise gate, all these combinations when its table does not have the whole span, else None.
        moves (np.ndarray): int64[generators, axes]: the totals of the generators of all gates, one gate after the other.
        first (np.ndarray): Per noise gate its first row of `moves`, and their number after the last.
    """

    shift: np.ndarray
    turns: np.ndarray
    gates: list
    applied: list
    moves: np.ndarray
    first: np.ndarray


class _NoiseGates:
    """What `RotatedColumn` reads of the noise of a group, the same for all of its declarations."""

    def __init__(self, group, q: int):
        from .dem import _CODE_TABLE

        self.noise = noise = group.faults[0]
        start = noise.probe_start.tolist()
        entries, n = _unit_rows(group.faults), int(group.analysis.num_targets)
        self.shift = np.zeros((start[-1], n), dtype=np.int64)
        self.turns = np.zeros((start[-1], int(group.analysis.num_axes)), dtype=np.int64)
        for r in range(start[-1]):
            chain = {}
            for t, v in entries(r):
                if t < n:
                    self.shift[r, t] = v % q
                else:
                    chain[t - n] = v
            if chain:
                for g, v in _expand(group.analysis, chain).items():
                    self.turns[r, g] = v % q
        self.gates, self.applied = [], []
        for gate, code in enumerate(noise.code_arr.tolist()):
            units = np.arange(start[gate], start[gate + 1])
            if _CODE_TABLE[code]:
                table = noise.tables[gate]
                every = table.coefficients[table.probabilities > 0]
                rows = _reduce(every, q)[0]
                every = np.unique(every % q, axis=0)
                self.applied.append(every if len(every) + (not (every == 0).all(axis=1).any()) < q ** len(rows) else None)
            else:
                self.applied.append(None)
                rows = np.eye(len(units), dtype=np.int64)
            self.gates.append((units, rows))
        self.first = np.concatenate(([0], np.cumsum([len(rows) for _, rows in self.gates], dtype=np.int64)))
        self.moves = np.concatenate([_product_mod(rows, self.turns[units], q) for units, rows in self.gates]
                                    or [np.zeros((0, self.turns.shape[1]), dtype=np.int64)])


def _unit_rows(faults: tuple):
    """The entries of each unit fault as lists: a function r -> [(target or axis, value)]."""
    _, ptr, tgt, val, _ = faults
    ptr = ptr.tolist()

    def entries(r: int) -> list:
        a, b = ptr[r], ptr[r + 1]
        return list(zip(tgt[a:b].tolist(), val[a:b].tolist()))
    return entries


def _totals(faults: tuple, n_targets: int, units, coefficients, q: int) -> tuple:
    """(F, chain totals) of a combination of unit faults."""
    entries = _unit_rows(faults)
    F, chain = {}, {}
    for r, c in zip(units, coefficients):
        c = int(c) % q
        if not c:
            continue
        for t, v in entries(int(r)):
            into, key = (F, t) if t < n_targets else (chain, t - n_targets)
            into[key] = (into.get(key, 0) + c * v) % q
    return F, chain


MAX_TRIED = 31          # up to this q, `hold_products` takes every power of a declaration
MAX_PRODUCTS = 4096     # how many products of the declarations that a fault ties `hold_products` compares with their columns
# The work of `hold_products`, about one second. One unit is about 1 us. A fault with the totals T of an earlier one costs little.
MAX_WORK = 1_200_000
_WORK_PER_PRODUCT, _WORK_PER_PRODUCT_AND_UNIT = 700, 0.6
_WORK_PER_ALTERNATIVE, _WORK_PER_FAULT, _WORK_PER_FAULT_AND_PRODUCT = 10, 400, 5
MAX_SUMS = 100_000      # the different sums of the Paulis of noise tables that `RotatedColumn` looks at


class RotatedColumn:
    """
    What the noise does to the expectation of declaration k, which reads a rotated axis.

    Attributes:
        always_zero (bool): Whether E is 0 under every set of faults.
        values (np.ndarray): int64[unit faults]: the entry of the column for each unit fault.
        broken (set): The noise gates with a fault that makes E 0, when it is not 0 without noise.
        curved (set): The noise gates whose phases are not linear in the powers of their Paulis. `values` does not
            hold for them, and `record` gives the entry of each Pauli.
    """

    def __init__(self, em, k: int, name: str, source):
        self.em, self.k, self.name, self._source = em, k, name, source
        group, self.target = em._where[k]
        self.group = group = em._groups[group]
        self.analysis = an = group.analysis
        self.q = q = em.dimension
        self.n_targets = int(an.num_targets)
        self.axes = [g for g, _ in group.entries[self.target]]
        rows = [group.kappa(g) for g in self.axes]
        zeta = {c: v % q for c, v in an.zeta(self.target).items() if v % q}
        self.columns = sorted(set(zeta).union(*rows))
        at = {c: i for i, c in enumerate(self.columns)}
        kappa = np.zeros((len(rows), len(at)), dtype=np.int64)
        for i, row in enumerate(rows):
            for c, v in row.items():
                kappa[i, at[c]] = v % q
        gauge = np.zeros(len(at), dtype=np.int64)
        for c, v in zeta.items():
            gauge[at[c]] = v
        self.kappa, self.gauge = kappa, gauge
        self._defects()
        self.faults = self._read_faults()
        self.start = self._value(np.zeros(len(self.axes), dtype=np.int64))
        self.zero = self.start.zero
        if self.zero != bool(self.base.any()):
            raise RuntimeError("the two tests for an expectation of 0 disagree")
        self.values = self.faults.shift.copy()
        self.always_zero, self.broken, self.curved = False, set(), set()
        if self.zero:
            self._must_stay_zero()
        else:
            self._phases()

    # ---------------------------------------------------------------- when E is 0
    def _defects(self) -> None:
        """
        E is 0 unless base + per_axis T = 0 mod q, with one row per direction of the radical of the quadratic form.

        The exponent of the Gauss sum is linear on the radical, and a coin along a direction with a coefficient
        that is not 0 averages to 0.
        """
        q, an = self.q, self.analysis
        weight = np.array([int(an.axis_sign[g]) for g in self.axes], dtype=np.int64)
        phase = np.array([int(an.axis_phase[g]) for g in self.axes], dtype=np.int64) % q
        if q == 2:
            self.radical = _null_rows(_product_mod(self.kappa.T, self.kappa, 2), 2)
            along = _product_mod(self.radical, self.kappa.T, 2)
            steps = ((phase[None, :] + along) % 2 - phase[None, :]) * weight[None, :]
            twice = (2 * (self.radical @ self.gauge) + steps.sum(axis=1)) % 4
            if (twice % 2).any():
                raise RuntimeError("the exponent of an expectation is not even on its radical")
            self.base, self.per_axis = twice // 2, along
            return
        lam = int(an.lam)
        s = np.array([-v % q for _, v in self.group.entries[self.target]], dtype=np.int64)
        scale = -lam * (weight % q) % q * s % q
        self.radical = _null_rows(_product_mod(self.kappa.T * scale[None, :] % q, self.kappa, q), q)
        along = _product_mod(self.radical, self.kappa.T, q)
        self.per_axis = along * scale[None, :] % q
        self.base = (_product_mod(self.radical, self.gauge[:, None], q)
                     + _product_mod(self.per_axis, phase[:, None], q))[:, 0] % q

    def _defect(self, turns: np.ndarray) -> np.ndarray:
        """base + per_axis T for rows of totals."""
        return (self.base[None, :] + _product_mod(turns, self.per_axis.T, self.q)) % self.q

    # ---------------------------------------------------------------- the faults
    def _read_faults(self) -> Faults:
        noise = getattr(self.group, "_noise_gates", None)
        if noise is None:
            noise = self.group._noise_gates = _NoiseGates(self.group, self.q)
        return Faults(noise.shift[:, self.target], noise.turns[:, self.axes], noise.gates, noise.applied,
                      noise.moves[:, self.axes], noise.first)

    def _turns(self, gate: int) -> np.ndarray:
        """The totals of the generators of a noise gate."""
        return self.faults.moves[self.faults.first[gate]:self.faults.first[gate + 1]]

    def _size(self, value) -> str:
        return "0" if value.zero else f"{self.q}^(-{value.rank}/2)" if value.rank else "1"

    def _value(self, turns: np.ndarray):
        """The exact E for totals T with F = 0."""
        T = {g: int(v) for g, v in zip(self.axes, turns.tolist()) if v}
        if self.q == 2:
            return self.em._value_rotated_qubit(self.group, self.target, 0, T)
        return self.em._value(self.group, self.target, 0, T, 0)

    def refuse(self, why: str) -> MagicCircuitError:
        return MagicCircuitError(
            "ROTATED_EXPECTATION",
            f"{self.name} reads a rotated T axis, and {why}. A column of a detector error model cannot hold this. "
            "ExpectationModel.value gives the exact expectation for each set of faults, and "
            "include_expectations=False writes the model without these columns", targets=(f"E{self.k}",))

    def _must_stay_zero(self) -> None:
        """E is 0 without noise. A set of faults for which it is not 0 is refused."""
        q = self.q
        parts = [self._turns(gate) for gate in range(len(self.faults.gates))]
        owner = [gate for gate, rows in enumerate(parts) for _ in range(len(rows))]
        rows = np.concatenate(parts) if parts else np.zeros((0, len(self.axes)), dtype=np.int64)
        found = _solve(_product_mod(rows, self.per_axis.T, q).T, -self.base % q, q)
        if found is None:
            self.always_zero = True
            return
        used = {owner[i] for i in np.flatnonzero(found)}
        turns = _product_mod(found[None, :], rows, q)[0]
        listed = [gate for gate, every in enumerate(self.faults.applied) if every is not None]
        if listed:
            # The solution can use a combination that a table does not have.
            exact = self._applied_faults(listed, parts)
            if exact is None:
                self.always_zero = True
                return
            if exact == "unknown":
                raise self.refuse("its expectation is 0 without noise, and we can't tell whether faults give it another size: "
                                  f"the Pauli tables of its noise gates have more than {MAX_SUMS} different sums, too many to look at")
            used, turns = exact
        names = " with ".join(self._source(gate) for gate in sorted(used))
        raise self.refuse(f"its expectation is 0 without noise and has the size {self._size(self._value(turns))} after faults of {names}")

    def _applied_faults(self, listed: list, parts: list):
        """
        (gates, totals) of a set of faults that the channels apply and that gives E a value, None, or "unknown".

        The gates outside `listed` apply their whole span, so we work modulo it. For the others we keep every sum that
        their tables can give, one gate after the other.
        """
        q, per_axis = self.q, self.per_axis.T
        free = [gate for gate in range(len(parts)) if gate not in set(listed) and len(parts[gate])]
        rows = np.concatenate([parts[gate] for gate in free]) if free else np.zeros((0, len(self.axes)), dtype=np.int64)
        owner = [gate for gate in free for _ in range(len(parts[gate]))]
        span = _product_mod(rows, per_axis, q)
        checks = _null_rows(span, q) if len(span) else np.eye(len(self.base), dtype=np.int64)
        goal = tuple(_product_mod(checks, -self.base[:, None] % q, q)[:, 0].tolist())
        start = (0,) * len(checks)
        seen = {start: None}                    # sum -> (the sum before it, gate, row of the table)
        choices = {}
        for gate in listed:
            units = self.faults.gates[gate][0]
            choices[gate] = turns = _product_mod(self.faults.applied[gate], self.faults.turns[units], q)
            moves = _product_mod(_product_mod(turns, per_axis, q), checks.T, q)
            moves, first = np.unique(moves, axis=0, return_index=True)
            added = {}
            for move, row in zip(moves.tolist(), first.tolist()):
                if not any(move):
                    continue
                for before in seen:
                    after = tuple((a + b) % q for a, b in zip(before, move))
                    if after not in seen:
                        added.setdefault(after, (before, gate, row))
                if len(seen) + len(added) > MAX_SUMS and goal not in added:
                    return "unknown"
            seen.update(added)
            if goal in seen:
                break
        if goal not in seen:
            return None
        used, total, at = set(), np.zeros(len(self.axes), dtype=np.int64), goal
        while seen[at] is not None:
            at, gate, row = seen[at]
            used.add(gate)
            total = (total + choices[gate][row]) % q
        rest = (-self.base - _product_mod(total[None, :], per_axis, q)[0]) % q
        if rest.any():
            found = _solve(span.T, rest, q)
            used.update(owner[i] for i in np.flatnonzero(found))
            total = (total + _product_mod(found[None, :], rows, q)[0]) % q
        return used, total

    def missing_frame(self) -> tuple | None:
        """
        Records {index: coefficient} to add to the frame that give E a value other than 0 without noise, and that value.

        We look among the combinations of records whose own quadratic form is 0. They leave the form of P as it
        is, and on its radical their coin rows add to `base`, so this is one linear system.
        """
        from ._magic_expectations import ExpectationModel, _Declaration, _Group

        q, em = self.q, self.em
        plain, declared = em._circuit, em._decl[self.k]
        n_rec = sum(op.name in ("M", "M_X") for op in plain.operations)
        if not n_rec:
            return None
        copy = plain.copy()
        copy.operations = [op for op in plain.operations if op.name not in ("DETECTOR", "LOGICAL_OBSERVABLE")]
        for r in range(n_rec):
            copy.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{r}]")
        group = _Group(copy, [0], [declared])
        an = group.analysis
        rows = [{} for _ in range(n_rec + 1)]
        ptr = an.img_ptr.tolist()
        for g in range(len(ptr) - 1):
            for t, v in zip(an.img_target[ptr[g]:ptr[g + 1]].tolist(), an.img_value[ptr[g]:ptr[g + 1]].tolist()):
                if v % q:
                    rows[t][g] = -v % q
        kappa = {g: group.kappa(g) for g in {g for row in rows for g in row}}
        columns = {c: i for i, c in enumerate(sorted(set().union(*kappa.values(), *(an.zeta(t) for t in range(n_rec + 1)))))}

        def scale(g, s):
            return int(an.axis_sign[g]) * s % q

        forms: list = []
        places: dict = {}
        for row in rows:
            form: dict = {}
            for g, s in row.items():
                items = sorted(kappa[g].items())
                for i, (a, y) in enumerate(items):
                    for b, z in items[i:]:
                        at = places.setdefault((a, b), len(places))
                        form[at] = (form.get(at, 0) + scale(g, s) * y % q * z) % q
            forms.append(form)
        table = np.zeros((n_rec, max(len(places), 1)), dtype=np.int64)
        for t, form in enumerate(forms[:n_rec]):
            for at, v in form.items():
                table[t, at] = v
        combos = _null_rows(table.T, q)
        target = np.zeros((len(columns), len(columns)), dtype=np.int64)
        for (a, b), at in places.items():
            v = forms[n_rec].get(at, 0)
            target[columns[a], columns[b]] = target[columns[b], columns[a]] = v
        radical = _null_rows(target, q)

        def coins(combo: dict) -> np.ndarray:
            """The linear part of the exponent on the radical, for a combination of targets."""
            seen: dict = {}
            out = np.zeros(len(radical), dtype=np.int64)
            for t, c in combo.items():
                for g, s in rows[t].items():
                    seen[g] = (seen.get(g, 0) + c * s) % q
                for c2, v in an.zeta(t).items():
                    out = (out + radical[:, columns[c2]] * (c * v % q)) % q
            if q == 2:
                out = 2 * out
            for g, s in seen.items():
                if not s:
                    continue
                along = np.zeros(len(radical), dtype=np.int64)
                for c, v in kappa[g].items():
                    along = (along + radical[:, columns[c]] * v) % q
                b = int(an.axis_phase[g]) % q
                if q == 2:
                    out = (out + int(an.axis_sign[g]) * ((b + along) % 2 - b)) % 4
                else:
                    out = (out - along * (int(an.lam) * scale(g, s) % q * b % q)) % q
            if q == 2:
                if (out % 2).any():
                    raise RuntimeError("the exponent of an expectation is not even on its radical")
                out = out // 2
            return out

        steps = np.array([coins({t: int(v) for t, v in enumerate(row) if v}) for row in combos], dtype=np.int64)
        found = _solve(steps.reshape(len(combos), len(radical)).T, -coins({n_rec: 1}) % q, q)
        if found is None:
            return None
        frame = {t: int(v) for t, v in enumerate(_product_mod(found[None, :], combos, q)[0]) if v}
        text = " + ".join([*([declared.frame] if declared.frame else []), *(f"{v}*rec[{t}]" for t, v in frame.items())])
        value = ExpectationModel(plain, [_Declaration(declared.pauli, text, 0)])._value_at(0, {}, {})
        return None if value.zero else (frame, value)

    # ---------------------------------------------------------------- phases
    def _phases(self) -> None:
        """
        The column of an E that is not 0 without noise: F_P plus a linear function of T.

        A fault with kappa_g . u0 = T_g on every axis of P, for one choice u0 of the coins, is a change of the
        coins together with the phase -zeta . u0. With zeta = sum e_g kappa_g this is -e . T, and u0 exists when every
        relation among the rows kappa holds for T. The other faults that keep the size of E get their phases from E
        itself (`_fit`).
        """
        q = self.q
        keep, applied = [], []
        every_change, moved = _product_mod(self.faults.moves, self.per_axis.T, q), self.faults.moves.any(axis=1)
        of = np.repeat(np.arange(len(self.faults.gates)), np.diff(self.faults.first))
        seen: dict = {}
        # A gate that does nothing to the axes of P has no row here, also not with its table.
        for gate in np.unique(of[moved]).tolist():
            rows = self._turns(gate)
            alike = rows.tobytes()          # many gates of a circuit move the axes in the same way
            if alike not in seen:
                change = every_change[self.faults.first[gate]:self.faults.first[gate + 1]]
                same_size = _product_mod(_null_rows(change.T, q), rows, q) if change.any() else rows
                seen[alike] = bool(change.any()), [row for row in same_size if row.any()]
            breaks, rows = seen[alike]
            if breaks:
                self.broken.add(gate)
            keep.extend((gate, row) for row in rows)
            every = self.faults.applied[gate]
            if every is not None:
                rows = _product_mod(every, self.faults.turns[self.faults.gates[gate][0]], q)
                rows = np.unique(rows[~_product_mod(rows, self.per_axis.T, q).any(axis=1)], axis=0)
            applied.extend((gate, row) for row in rows if row.any())
        e = _solve(self.kappa.T, self.gauge, q)
        if e is None:
            raise RuntimeError("an expectation is not 0, but its gauge row is outside the span of its axes")
        linear = -e % q
        relations = _null_rows(self.kappa.T, q)
        if keep and len(relations):
            try:
                linear = self._fitted(keep, linear, relations)
            except MagicCircuitError:
                # The generators can be combinations that a table does not have. The Paulis of the tables decide.
                if all(every is None for every in self.faults.applied):
                    raise
                self.curved.clear()
                linear = self._fitted(applied, linear, relations)
        self.values = (self.faults.shift + _product_mod(self.faults.turns, linear[:, None], q)[:, 0]) % q

    def _fitted(self, faults: list, linear: np.ndarray, relations) -> np.ndarray:
        """`linear` changed so that it gives the phases of `faults`, pairs (gate, totals)."""
        rows = np.array([row for _, row in faults], dtype=np.int64).reshape(len(faults), len(self.axes))
        left = _product_mod(rows, relations.T, self.q)
        moved = np.flatnonzero(left.any(axis=1))
        if not len(moved):
            return linear
        return (linear + self._fit([faults[i][0] for i in moved], rows[moved], left[moved], linear, relations)) % self.q

    def _phase(self, turns: np.ndarray) -> int:
        """The power of w by which totals T that keep its size multiply E."""
        start, value = self.start, self._value(turns)
        if value.zero or value[2:] != start[2:]:
            raise RuntimeError("a fault changed the size of an expectation that it should keep")
        return (value.omega - start.omega) % self.q

    def _fit(self, gates: list, rows: np.ndarray, left: np.ndarray, linear: np.ndarray, relations) -> np.ndarray:
        """
        What to add to `linear` so that it gives the phases of the faults `rows` of `gates`, which E itself gives.

        The phase is a quadratic function of the totals, so two faults have a cross term. It must be 0 for faults of two
        gates, because a detector error model adds up what they do. Within one gate it need not be 0: the Paulis of a
        gate exclude each other, and `record` reads the phase of each one.
        """
        q = self.q
        chosen = _reduce(left.T, q)[1]
        first = [self._phase(rows[i]) for i in chosen]
        cross = np.zeros((len(chosen), len(chosen)), dtype=np.int64)
        for a, i in enumerate(chosen):
            for b in range(a, len(chosen)):
                both = self._phase((rows[i] + rows[chosen[b]]) % q)
                cross[a, b] = cross[b, a] = (both - first[a] - first[b]) % q
        owner = np.array(gates)
        if cross.any():
            # The rows as combinations of the chosen ones.
            reduced, pivots = _reduce(np.concatenate((left[chosen].T, left.T), axis=1), q)
            parts = reduced[:len(pivots), len(chosen):].T
            acts = _product_mod(parts, cross, q)
            for i in np.flatnonzero(acts.any(axis=1)).tolist():
                hit = _product_mod(parts, acts[i][:, None], q)[:, 0] != 0
                other = np.flatnonzero(hit & (owner != owner[i]))
                if len(other):
                    raise self.refuse(
                        f"its phases under faults of {self._source(gates[i])} and {self._source(gates[int(other[0])])} do "
                        f"not add up when both act, at the size {self._size(self.start)} with and without them")
                if hit.any():
                    self.curved.add(gates[i])
        straight = np.flatnonzero(~np.isin(owner, sorted(self.curved)))
        if not len(straight):
            return np.zeros(len(self.axes), dtype=np.int64)
        chosen = straight[_reduce(left[straight].T, q)[1]]
        rest = np.array([self._phase(rows[i]) for i in chosen], dtype=np.int64) - _product_mod(rows[chosen], linear[:, None], q)[:, 0]
        c = _solve(left[chosen], rest % q, q)
        return _product_mod(c[None, :], relations, q)[0]

    # ---------------------------------------------------------------- faults that make E 0
    def record(self, gate: int, units, coefficients, law, column: int, text: str):
        """
        The law of one fault with this column in it, exact for P times every combination of detectors and observables.

        Args:
            gate (int): The noise gate.
            units, coefficients: The fault as a combination of unit faults.
            law (CosetLaw): Its law, with the entry of `values` in the column.
            column (int): The target of the column.
            text (str): The name of the fault, for a refusal.
        """
        q, an, n_real = self.q, self.analysis, self.group.n_real
        turns = _product_mod(np.asarray(coefficients, dtype=np.int64)[None, :] % q, self.faults.turns[units], q)
        defect = self._defect(turns)[0]
        if not defect.any():
            if gate not in self.curved:
                return law
            shift = int(_product_mod(np.asarray(coefficients)[None, :] % q, self.faults.shift[units][:, None], q)[0, 0])
            offset = {t: v for t, v in law.offset.items() if t != column}
            value = (shift + self._phase(turns[0])) % q
            if value:
                offset[column] = value
            return CosetLaw(dict(sorted(offset.items())), law.basis)
        # The coin rows of the detectors and observables, per gauge column.
        _, chain = _totals(self.group.faults, self.n_targets, units, coefficients, q)
        coins: dict = {}
        for g, turn in _expand(an, chain).items():
            a, b = int(an.img_ptr[g]), int(an.img_ptr[g + 1])
            seen = [(t, v) for t, v in zip(an.img_target[a:b].tolist(), an.img_value[a:b].tolist()) if t < n_real]
            if not seen:
                continue
            w = 1 if q == 2 else int(an.lam) * int(an.axis_sign[g]) % q * turn % q
            for c, y in self.group.kappa(g).items():
                row = coins.setdefault(c, {})
                for t, v in seen:
                    row[t] = (row.get(t, 0) + w * v % q * y) % q
        targets = sorted({t for row in coins.values() for t in row})
        at = {t: i for i, t in enumerate(targets)}
        where = {c: i for i, c in enumerate(self.columns)}
        inner = np.zeros((len(self.columns), len(targets)), dtype=np.int64)
        outer = []
        for c, row in coins.items():
            line = np.zeros(len(targets), dtype=np.int64)
            for t, v in row.items():
                line[at[t]] = v
            if c in where:
                inner[where[c]] = line
            else:
                outer.append(line)
        outer = np.array(outer, dtype=np.int64).reshape(len(outer), len(targets))
        seen = np.concatenate((_product_mod(self.radical, inner, q), outer))
        found = _solve(seen, np.concatenate((-defect % q, np.zeros(len(outer), dtype=np.int64))), q)
        offset = {t: v for t, v in law.offset.items() if t != column}
        if found is None:
            # P is 0 with every combination: a coin of its own.
            return CosetLaw(offset, sorted([*law.basis, {column: 1}], key=min))
        if len(_reduce(seen, q)[1]) != len(_reduce(np.concatenate((inner, outer)), q)[1]):
            raise self.refuse(f"the fault {text} changes the size of its expectation from {self._size(self.start)} to 0, but not in a way "
                              "that the coins of the detectors and observables describe")
        partner = {t: int(v) for t, v in zip(targets, found.tolist()) if v}
        basis = []
        for row in law.basis:
            value = -sum(v * row.get(t, 0) for t, v in partner.items()) % q
            basis.append({**row, column: value} if value else row)
        value = (self._partner_phase(partner, units, coefficients)
                 - sum(v * offset.get(t, 0) for t, v in partner.items())) % q
        if value:
            offset[column] = value
        return CosetLaw(dict(sorted(offset.items())), [dict(sorted(row.items())) for row in basis])

    def _partner_phase(self, partner: dict, units, coefficients) -> int:
        """The power of w by which the fault multiplies the expectation of P times the targets of `partner`."""
        from ._magic_expectations import ExpectationModel, _Declaration

        key = tuple(sorted(partner.items()))
        kept = self.__dict__.setdefault("_partners", {})
        if key not in kept:
            sweep, q = self.analysis._sweep, self.q
            reads: dict = {}
            ptr, tgt, coef = sweep.rptr.tolist(), sweep.rtgt.tolist(), sweep.rcoef.tolist()
            for r in range(len(ptr) - 1 - int(sweep.num_axes)):
                for i in range(ptr[r], ptr[r + 1]):
                    if tgt[i] in partner:
                        reads[r] = (reads.get(r, 0) + partner[tgt[i]] * coef[i]) % q
            declared = self.em._decl[self.k]
            frame = " + ".join([*([declared.frame] if declared.frame else []),
                                *(f"{v}*rec[{r}]" for r, v in sorted(reads.items()) if v)])
            em = ExpectationModel(self.em._circuit, [_Declaration(declared.pauli, frame, 0)], keep_faults=True)
            kept[key] = em, em._value_at(0, {}, {})
        phase = _factor(*kept[key], units, coefficients)
        if phase is None:
            raise RuntimeError("the partner of an expectation has another size than it should")
        return phase


def _factor(em, start, units, coefficients) -> int | None:
    """The power of w by which a fault multiplies the first expectation of `em`, or None when it makes it 0."""
    group = em._groups[0]
    value = em._value_at(0, *_totals(group.faults, int(group.analysis.num_targets), units, coefficients, em.dimension))
    if value.zero or value[2:] != start[2:]:
        return None
    return (value.omega - start.omega) % em.dimension


def add_columns(faults: tuple, columns: dict) -> tuple:
    """The unit faults with the entries {target: value per unit fault} added, and every fault with one of them kept."""
    noise, row_ptr, row_target, row_value, shift = faults
    owner = [np.repeat(np.arange(len(row_ptr) - 1), np.diff(row_ptr))]
    targets, values = [row_target], [row_value]
    shift = np.array(shift, copy=True)
    for target, value in sorted(columns.items()):
        hit = np.flatnonzero(value)
        owner.append(hit)
        targets.append(np.full(len(hit), target, dtype=row_target.dtype))
        values.append(value[hit].astype(row_value.dtype))
        shift[hit] = False
    owner, targets, values = np.concatenate(owner), np.concatenate(targets), np.concatenate(values)
    order = np.lexsort((targets, owner))
    ptr = np.zeros(len(row_ptr), dtype=row_ptr.dtype)
    np.cumsum(np.bincount(owner, minlength=len(row_ptr) - 1), out=ptr[1:])
    return noise, ptr, np.ascontiguousarray(targets[order]), np.ascontiguousarray(values[order]), shift


class RecordColumns:
    """The columns that some faults of a model change in a way that needs a record. `split_records` reads it."""

    def __init__(self, model, columns: list, noise):
        """`columns` holds pairs (target, RotatedColumn)."""
        self.model = model
        self.columns = columns
        unit = {key: r for r, key in enumerate(zip(noise.probe_gate.tolist(), noise.probe_qudit.tolist(),
                                                   noise.probe_kind.tolist()))}
        self._unit = [unit[key] for key in zip(model.fault_gate.tolist(), model.fault_qudit.tolist(),
                                               model.fault_kind.tolist())]
        special = set().union(*(column.broken | column.curved for _, column in columns))
        self.gate = model.source_gate[model.source_ptr[:-1]].tolist()
        self.mechanisms = {m for m in range(model.num_mechanisms) if self.gate[m] in special}
        self.joint: dict = {}                   # mechanism -> {coefficients: the law that `hold_products` chose}

    def units(self, m: int) -> list:
        return [self._unit[r] for r in self.model.rows(m)]

    def extend(self, m: int, alternative, law):
        """The law of an alternative of mechanism m with these columns."""
        found = self.joint.get(m, {}).get(tuple(int(c) % self.model.dimension for c in alternative.coefficients))
        if found is not None:
            return found
        for target, column in self.columns:
            law = column.record(self.gate[m], self.units(m), alternative.coefficients, law, target,
                                f"{alternative.name} of {self.model.source(m)}")
        return law


def _reads(group, target: int) -> dict:
    """{record: coefficient} of the frame of a target of a group. The ancillas of the group come after the records."""
    sweep = group.analysis._sweep
    ptr, tgt, coef = sweep.rptr.tolist(), sweep.rtgt.tolist(), sweep.rcoef.tolist()
    records = len(ptr) - 1 - int(sweep.num_axes) - (int(group.analysis.num_targets) - group.n_real)
    q = int(group.analysis.dimension)
    return {r: coef[e] % q for r in range(records) for e in range(ptr[r], ptr[r + 1]) if tgt[e] == target and coef[e] % q}


def _up_to_a_power(key: tuple, q: int) -> tuple:
    """A key that a product shares with its powers. `key` is that of `_Products.key`."""
    pauli, frame = key
    entries = [v for _, pair in pauli for v in pair if v] + [v for _, v in frame]
    if not entries:
        return key
    scale = pow(entries[0], -1, q)
    return (tuple((a, tuple(v * scale % q for v in pair)) for a, pair in pauli), tuple((r, v * scale % q) for r, v in frame))


class _Products:
    """The products of the declarations with a column, and what the noise does to each of them."""

    def __init__(self, em, nodes: list, source):
        from ._magic_expectations import _commute

        self.em, self.q, self.nodes, self._source = em, em.dimension, nodes, source
        self.paulis = {i: em._decl[i].pauli for i in nodes}
        where = {i: (em._groups[em._where[i][0]], em._where[i][1]) for i in nodes}
        self.frames = {i: _reads(*where[i]) for i in nodes}
        self.commute = {(i, j) for i in nodes for j in nodes if _commute(self.paulis[i], self.paulis[j], self.q)}
        self._columns: dict = {}
        self._pairs: dict = {}

    def key(self, powers: tuple) -> tuple:
        """The Pauli and the frame of the product of the declarations i to the powers a, for the pairs (i, a)."""
        q, pauli, frame = self.q, {}, {}
        for i, a in powers:
            for v, (x, z) in self.paulis[i].items():
                x0, z0 = pauli.get(v, (0, 0))
                pauli[v] = ((x0 + a * x) % q, (z0 + a * z) % q)
            for r, c in self.frames[i].items():
                frame[r] = (frame.get(r, 0) + a * c) % q
        return (tuple(sorted((v, pair) for v, pair in pauli.items() if any(pair))),
                tuple(sorted((r, c) for r, c in frame.items() if c)))

    def text(self, powers: tuple) -> str:
        from ._magic_columns import _product_text

        pauli, frame = self.key(powers)
        return _product_text(dict(pauli)) + (" with the frame " + " + ".join(f"{c}*rec[{r}]" for r, c in frame) if frame else "")

    def columns(self, products: list) -> list:
        """
        Per product its `RotatedColumn`, "zero" when its expectation is 0 without noise, or None when its phases
        under two faults do not add up.
        """
        from ._magic_expectations import ExpectationModel, _Declaration

        keys = [self.key(powers) for powers in products]
        new = [key for key in dict.fromkeys(keys) if key not in self._columns]
        for at in range(0, len(new), 64):
            part = new[at:at + 64]
            em = ExpectationModel(self.em._circuit, [
                _Declaration(dict(pauli), " + ".join(f"{c}*rec[{r}]" for r, c in frame), 0) for pauli, frame in part],
                keep_faults=True)
            for k, key in enumerate(part):
                if em._value_at(k, {}, {}).zero:
                    self._columns[key] = "zero"
                    continue
                try:
                    self._columns[key] = RotatedColumn(em, k, "", self._source)
                except MagicCircuitError:
                    self._columns[key] = None
        return [self._columns[key] for key in keys]

    def of(self, nodes: tuple, limit: int) -> tuple:
        """
        The products of pairwise commuting declarations among `nodes`, up to a power, and whether these are all of them.

        Above `limit` only those of two and three declarations, the smaller ones first, and for q > MAX_TRIED only small powers.
        """
        def grow(largest, powers):
            found, level = [], [((i, 1),) for i in nodes]
            place = {i: k for k, i in enumerate(nodes)}
            while level:
                found += level
                if len(found) > limit:
                    return found[:limit], False
                if len(level[0]) == largest:
                    break
                after = []
                for product in level:
                    for j in nodes[place[product[-1][0]] + 1:]:
                        if all((i, j) in self.commute for i, _ in product):
                            after += [(*product, (j, a)) for a in powers]
                    if len(found) + len(after) > limit:
                        break
                level = after
            return found, True

        q = self.q
        if q <= MAX_TRIED:
            found, every = grow(len(nodes), range(1, q))
            return (found, True) if every else (grow(3, range(1, q))[0], False)
        return grow(3, (1, q - 1, 2, q - 2))[0], False

    def ratios(self, i: int, j: int, units, coefficients) -> list:
        """
        The a, 1 <= a < q, for which a fault can keep an expectation of P_i P_j^a that is not 0 without it, for large q.

        The condition is that of `RotatedColumn._defects` with the entries of P_i plus a times those of P_j. On a
        direction in the radicals of both forms it is linear in a. Without one this gives none.
        """
        from ._magic_expectations import ExpectationModel

        q = self.q
        if (i, j) not in self._pairs:
            self._pairs[i, j] = ExpectationModel(self.em._circuit, [self.em._decl[i], self.em._decl[j]], keep_faults=True)._groups[0]
        pair = self._pairs[i, j]
        an = pair.analysis
        _, chain = _totals(pair.faults, int(an.num_targets), units, coefficients, q)
        turned = _expand(an, chain)
        first, second = (dict(pair.entries[pair.n_real + t]) for t in (0, 1))
        axes = sorted({*first, *second})
        rows = [pair.kappa(g) for g in axes]
        columns = sorted(set().union(*rows))
        kappa = np.array([[row.get(c, 0) % q for c in columns] for row in rows], dtype=np.int64).reshape(len(axes), len(columns))
        turns = np.array([turned.get(g, 0) % q for g in axes], dtype=np.int64)
        weight = np.array([-int(an.lam) * int(an.axis_sign[g]) % q for g in axes], dtype=np.int64)
        mine, theirs = (weight * np.array([entries.get(g, 0) % q for g in axes], dtype=np.int64) % q
                        for entries in (first, second))
        both = _null_rows(np.concatenate([_product_mod(kappa.T * scale[None, :] % q, kappa, q) for scale in (mine, theirs)]), q)
        x, y = (_product_mod(_product_mod(both, kappa.T, q) * scale[None, :] % q, turns[:, None], q)[:, 0]
                for scale in (mine, theirs))
        fixed = np.flatnonzero(y)
        if not len(fixed):
            return []
        a = -int(x[fixed[0]]) * pow(int(y[fixed[0]]), -1, q) % q
        return [a] if a else []


class _Links:
    """
    Which declarations a fault ties together.

    The expectation of a product is a product of two factors when no gauge column of one part is one of the other,
    also with the detectors and observables that the fault gives a coin. So we compare the columns of each part alone.
    """

    def __init__(self, em, nodes: list):
        self.q = q = em.dimension
        self.group = em._groups[0]
        plain = _plain_columns(em)
        self.nodes, self.reads, self.axes = nodes, {}, {}
        for i in nodes:
            at, target = em._where[i]
            group = em._groups[at]
            self.axes[i] = {g for g, _ in group.entries[target]}
            columns = {c for c, v in group.analysis.zeta(target).items() if v % q}.union(*(group.kappa(g) for g in self.axes[i]))
            # The columns after those of the circuit come from the measurements of the declarations of a group. In another
            # group they can stand for any combination of the columns of the circuit.
            if len(em._groups) > 1 and any(c >= plain for c in columns):
                columns = {-1, *range(plain)}
            self.reads[i] = columns
        self._entries = _unit_rows(self.group.faults)
        self.n_targets = int(self.group.analysis.num_targets)

    def parts(self, units) -> list:
        """The sets of two or more declarations that the unit faults of a gate tie, as tuples."""
        an, n_real = self.group.analysis, self.group.n_real
        turned = set()
        for r in units:
            chain = {t - self.n_targets: v for t, v in self._entries(int(r)) if t >= self.n_targets}
            if chain:
                turned.update(g for g, v in _expand(an, chain).items() if v % self.q)
        sets = []
        for g in turned:
            seen = [t for t in an.img_target[int(an.img_ptr[g]):int(an.img_ptr[g + 1])].tolist() if t < n_real]
            if seen:
                sets.append({*(("t", t) for t in seen), *self.group.kappa(g)})
        sets += [{("d", i), *self.reads[i]} for i in self.nodes]
        joined: list = []
        for one in sets:
            apart = []
            for other in joined:
                if one & other:
                    one = one | other
                else:
                    apart.append(other)
            joined = [*apart, one]
        found = [tuple(sorted(x[1] for x in one if isinstance(x, tuple) and x[0] == "d")) for one in joined]
        return sorted(part for part in found if len(part) > 1)


def _plain_columns(em) -> int:
    """The number of gauge columns of the circuit without the declarations."""
    from .magic import _analyze

    return int(_analyze(em._circuit, True, check=False).num_gauge_columns)


class _Joint(NamedTuple):
    """The columns of some declarations after a fault: rows (offset, coins of the detectors, coins of their own) of x."""

    known: np.ndarray           # int64[declarations, 1 + coins of the detectors]
    own: np.ndarray             # int64[declarations, coins of their own]


class _Values(NamedTuple):
    """What a fault does to some products, one row each."""

    powers: np.ndarray          # int64[products, declarations]
    lost: np.ndarray            # bool[products]: the product gets a coin of its own
    known: np.ndarray           # int64[products, 1 + coins of the detectors]: its row as in `_Joint.known` when it does not

    def wrong(self, columns: _Joint, q: int) -> np.ndarray:
        """bool[products]: whether the columns do not add up to this."""
        coin = _product_mod(self.powers, columns.own, q).any(axis=1)
        other = (_product_mod(self.powers, columns.known, q) != self.known).any(axis=1)
        return np.where(self.lost, ~coin, coin | other)


def _joint_columns(now: _Joint, products: _Values, free: np.ndarray, q: int) -> _Joint:
    """
    Columns that give every product its value, or as many as we find when none give all of them.

    The products with a value fix the columns up to their annihilator, which is the space of the coins. A column of `free`
    is 0 on average with and without the fault, so it changes first and gets a coin only when it has to.

    Args:
        now (_Joint): The columns that each declaration has by itself. They stay when they are right.
        products (_Values): The products, with smaller ones first.
    """
    if not products.wrong(now, q).any():
        return now
    n = len(free)
    order = np.concatenate((np.flatnonzero(free), np.flatnonzero(~free)))
    units = np.eye(n, dtype=np.int64)
    kept = np.flatnonzero(~products.lost)

    def solve(chosen):
        rows = products.powers[chosen]
        change = (products.known[chosen] - _product_mod(rows, now.known, q)) % q
        reduced, pivots = _reduce(np.concatenate((rows[:, order], change), axis=1), q)
        if pivots and pivots[-1] >= n:
            return None
        known = now.known.copy()
        known[order[pivots]] = (known[order[pivots]] + reduced[:, n:]) % q
        still = free.copy()                 # the ones of `free` without a coin
        while True:
            columns = _Joint(known, _null_rows(np.concatenate((rows, units[still])), q).T)
            lost = np.flatnonzero(products.lost & products.wrong(columns, q) & (products.powers[:, still] != 0).any(axis=1))
            if not len(lost):
                return columns
            still[np.flatnonzero(still & (products.powers[lost[0]] != 0))[0]] = False

    best = solve(kept)
    if best is not None and not products.wrong(best, q).any():
        return best
    # No columns give all of them. We add one product after the other while the declarations stay right.
    best, chosen = now, []
    single = (products.powers != 0).sum(axis=1) == 1
    for k in kept.tolist():
        if len(_reduce(products.powers[[*chosen, k]], q)[1]) == len(chosen):
            continue
        columns = solve([*chosen, k])
        if columns is not None:
            wrong = products.wrong(columns, q)
            if not wrong[single].any() and not wrong[[*chosen, k]].any():
                best = columns
                chosen.append(k)
        if len(chosen) == n:
            break
    return best


def hold_products(em, records: RecordColumns, start: int, nodes: list, names: list, source) -> list:
    """
    Makes the products of the columns right after each single fault, where columns can do that.

    Each column is exact by itself. For a product of declarations the fault gives a phase or 0 as for a declaration, and
    the columns must add up to that. A law that is not that of the columns alone goes into `records.joint`.

    Args:
        em (ExpectationModel): The declarations.
        records (RecordColumns): The columns with the model, unmerged. Declaration i is its target start + i.
        nodes (list): The declarations with a column.
        names (list): The name of each declaration.
        source: Gives the name of a noise gate.

    Returns:
        list: One sentence per set of declarations with a product that no columns hold, with the fault and the product.
    """
    from ._magic_lines import alternatives, count_alternatives
    from .magic import _law_chain

    q, model = em.dimension, records.model
    products, links = _Products(em, nodes, source), _Links(em, nodes)
    declared = {_up_to_a_power(products.key(((i, 1),)), q) for i in nodes}
    mechanisms: dict = {}
    for m, gate in enumerate(records.gate):
        mechanisms.setdefault(gate, []).append(m)
    tables: dict = {}
    n_units = int(em._groups[0].faults[0].probe_start[-1])
    out: list = []
    named: list = []
    limited, compared, spent, work = False, 0, 0, 0          # `spent` is the work for products, `work` that for faults

    def say(powers, why):
        members = {i for i, _ in powers}
        if any(other <= members for other in named):
            return
        named.append(members)
        out.append(" and ".join(names[i] for i in sorted(members)) + f": {why}")

    def table(part):
        """The products of a part with a value without noise, with their powers as rows and their values per unit fault."""
        nonlocal limited, spent, compared
        if part not in tables:
            each = _WORK_PER_PRODUCT + _WORK_PER_PRODUCT_AND_UNIT * n_units
            # Half of the work is left for the faults.
            found, every = products.of(part, min(MAX_PRODUCTS, int(max(0, MAX_WORK / 2 - spent) / each)))
            limited |= not every
            compared += len(found)
            spent += len(found) * each
            kept = []
            at = {i: k for k, i in enumerate(part)}
            for powers, column in zip(found, products.columns(found)):
                if column is None:
                    if _up_to_a_power(products.key(powers), q) not in declared:
                        say(powers, f"two faults together change the expectation of {products.text(powers)} in a way that no column "
                                    "holds, so read this product with ExpectationModel.value")
                elif column != "zero":
                    row = np.zeros(len(part), dtype=np.int64)
                    for i, a in powers:
                        row[at[i]] = a
                    kept.append((powers, row, column))
            free = np.ones(len(part), dtype=bool)
            for powers, _, column in kept:
                if len(powers) == 1:
                    free[at[powers[0][0]]] = False
            alone = np.array([_shift_of(em, i) if free[k] else
                              next(c for p, _, c in kept if p == ((i, 1),)).values for k, i in enumerate(part)], dtype=np.int64)
            rows = np.array([row for _, row, _ in kept], dtype=np.int64).reshape(len(kept), len(part))
            values = np.array([c.values for _, _, c in kept], dtype=np.int64).reshape(len(kept), alone.shape[1])
            gap = (values - _product_mod(rows, alone, q)) % q
            special = set().union(*(c.broken | c.curved for _, _, c in kept))
            tables[part] = kept, free, gap, special, rows, values
        return tables[part]

    def one(m, gate, parts, rows, alternative, totals) -> CosetLaw | None:
        """The law of a fault with the columns that hold the products of its parts, or None when the columns stay."""
        coefficients = np.array([alternative.coefficients], dtype=np.int64) % q
        law, changed = records.extend(m, alternative, _law_chain(model._axes, *totals)), False
        for part in parts:
            kept, free, _, _, matrix, values = tables[part]
            shift = _product_mod(coefficients, values[:, rows].T, q)[0]
            lost, curved = np.zeros(len(kept), dtype=bool), np.zeros(len(kept), dtype=bool)
            for k, (_, _, column) in enumerate(kept):
                if gate in column.broken:
                    lost[k] = column._defect(_product_mod(coefficients, column.faults.turns[rows], q)).any()
                curved[k] = gate in column.curved
            found, bad = _one_fault(products, part, kept, free, law, start, gate, rows, coefficients[0].tolist(),
                                    matrix, shift, lost, curved)
            if found is not None:
                law, changed = found, True
            for powers in bad:
                key = products.key(powers)
                whole = any(free[part.index(i)] for i, _ in powers)
                if (key[0] or key[1]) and _up_to_a_power(key, q) in declared or not (key[0] or key[1] or whole):
                    continue        # the product is itself a declaration, with a column that holds it
                text = products.text(powers) if key[0] or key[1] else "their product, which is 1,"
                say(powers, f"after {alternative.name} of {model.source(m)} no columns hold the expectation of "
                            f"{text} together with those of the others"
                            + (", so declare this product as well and read its own column" if key[0] or key[1] else ""))
        return law if changed else None

    # A fault is its totals (F, T) and the columns that its gate changes, and F only adds to the law. So each T is solved
    # once, and mechanisms with the same rows share their laws.
    solved, shared = {}, {}
    stopped = False
    first = em._groups[0].faults[0].probe_start.tolist()
    for gate, members in sorted(mechanisms.items()):
        units = np.arange(first[gate], first[gate + 1])
        parts = []
        for part in links.parts(units):
            kept, _, gap, special, *_ = table(part)
            if kept and (gate in special or gap[:, units].any()):
                parts.append(part)
        if not parts:
            continue
        columns = [column for _, column in records.columns] + [column for part in parts for _, _, column in tables[part][0]]
        kind = (tuple(parts), tuple((gate in column.broken, gate in column.curved) for column in columns))
        size = sum(len(tables[part][0]) for part in parts)
        for m in members:
            rows, generators = records.units(m), [(model.f(r), model._chain_row(r)) for r in model.rows(m)]
            table_of = model.table(m)
            same = kind, tuple((*f.items(), None, *tau.items()) for f, tau in generators), None if table_of is None else (table_of.coefficients % q).tobytes()
            if same not in shared:
                count = count_alternatives(model, m)
                work += count * _WORK_PER_ALTERNATIVE
                if work > MAX_WORK / 2:
                    stopped = True
                    break
                laws = {}
                for alternative in alternatives(model, m):
                    shift, chain = {}, {}
                    for (f, tau), c in zip(generators, alternative.coefficients):
                        if int(c) % q:
                            _add_row(shift, f, int(c) % q, q)
                            _add_row(chain, tau, int(c) % q, q)
                    key = kind, tuple(sorted(chain.items()))
                    if key not in solved:
                        work += _WORK_PER_FAULT + size * _WORK_PER_FAULT_AND_PRODUCT
                        if work > MAX_WORK / 2:
                            stopped = True
                            break
                        solved[key] = one(m, gate, parts, rows, alternative, (shift, chain)), shift
                    law, other = solved[key]
                    if law is not None:
                        laws[tuple(int(c) % q for c in alternative.coefficients)] = law if shift == other else _moved(law, shift, other, q)
                if stopped:
                    break
                shared[same] = laws
            if shared[same]:
                records.joint[m] = shared[same]
                records.mechanisms.add(m)
        if stopped:
            break
    if limited:
        out.append("Only products of two and three declarations"
                   + (" with small powers," if q > MAX_TRIED else ",") + f" {compared} in all,"
                   + " were compared with their columns")
    if stopped:
        out.append(f"The noise has too many different faults for a check of all products. It stopped at {model.source(m)}, and after "
                   "the faults from there on the products of these declarations were not compared with their columns")
    return out


def _moved(law: CosetLaw, shift: dict, other: dict, q: int) -> CosetLaw:
    """The law of a fault with the totals (shift, T), from that of the fault (other, T)."""
    offset = dict(law.offset)
    _add_row(offset, shift, 1, q)
    _add_row(offset, other, -1, q)
    for row in law.basis:
        pivot = min(row)
        if pivot in offset:
            _add_row(offset, row, -offset[pivot], q)
    return CosetLaw(dict(sorted(offset.items())), law.basis)


def _shift_of(em, i: int) -> np.ndarray:
    """int64[unit faults]: F_P of declaration i."""
    at, target = em._where[i]
    _, ptr, tgt, val, _ = em._groups[at].faults
    out = np.zeros(len(ptr) - 1, dtype=np.int64)
    hit = np.flatnonzero(tgt == target)
    out[np.searchsorted(ptr, hit, side="right") - 1] = val[hit] % em.dimension
    return out


def _one_fault(products, part: tuple, kept: list, free: np.ndarray, law, start: int, gate: int, units, coefficients,
               powers: np.ndarray, shift: np.ndarray, lost: np.ndarray, curved: np.ndarray) -> tuple:
    """
    The law of a fault with the columns of `part` chosen by `_joint_columns`, or None when it stays, and the wrong products.

    Per product of `kept`, `shift` is what its column says, `lost` whether the fault makes its expectation 0, and `curved`
    whether its column does not hold for this gate.
    """
    from .magic import _row_reduce

    q = products.q
    shared = [row for row in law.basis if min(row) < start]     # the coins that a detector or an observable reads
    own = [row for row in law.basis if min(row) >= start]
    targets = [start + i for i in part]
    now = _Joint(np.array([[law.offset.get(t, 0), *(row.get(t, 0) for row in shared)] for t in targets], dtype=np.int64),
                 np.array([[row.get(t, 0) for row in own] for t in targets], dtype=np.int64).reshape(len(part), len(own)))
    bare = CosetLaw({t: v for t, v in law.offset.items() if t < start}, [{t: v for t, v in row.items() if t < start} for row in shared])

    def recorded(column, shift):
        """The row of a product as in `_Joint.known`, None for a coin of its own, or "none" when it has no such law."""
        try:
            found = column.record(gate, units, coefficients, CosetLaw({**bare.offset, start: shift} if shift else bare.offset, bare.basis),
                                  start, "")
        except MagicCircuitError:
            return "none"
        if {start: 1} in found.basis:
            return None
        return [found.offset.get(start, 0), *(row.get(start, 0) for row in found.basis)]

    names = [p for p, _, _ in kept]
    known = np.zeros((len(kept), 1 + len(shared)), dtype=np.int64)
    known[:, 0] = shift
    lost, bad = lost.copy(), []
    # Without a coin of the detectors, a product that the fault makes 0 is 0 with every combination of them.
    for k in np.flatnonzero(curved | (lost if shared else False)).tolist():
        row = recorded(kept[k][2], int(shift[k]))
        lost[k] = row is None
        if isinstance(row, str):
            bad.append(k)
        elif row is not None:
            known[k] = row
    if q > MAX_TRIED:
        gone = [p[0][0] for k, p in enumerate(names) if len(p) == 1 and lost[k]]
        more = [((i, 1), (j, a)) for k, i in enumerate(gone) for j in gone[k + 1:] if (i, j) in products.commute
                for a in products.ratios(i, j, units, coefficients)]
        for p, column in zip(more, products.columns(more)):
            if p in names or column is None or column == "zero":
                continue
            shifts = _product_mod(np.array([coefficients], dtype=np.int64), column.values[units][:, None], q)
            row = recorded(column, int(shifts[0, 0]))
            line = np.zeros((1, len(part)), dtype=np.int64)
            for i, a in p:
                line[0, part.index(i)] = a
            names.append(p)
            powers = np.concatenate((powers, line))
            lost = np.append(lost, row is None)
            known = np.concatenate((known, np.zeros((1, known.shape[1]), dtype=np.int64)))
            if isinstance(row, str):
                bad.append(len(names) - 1)
            elif row is not None:
                known[-1] = row
    asked = np.setdiff1d(np.arange(len(names)), np.array(bad, dtype=np.int64))
    wanted = _Values(powers[asked], lost[asked], known[asked])
    chosen = _joint_columns(now, wanted, free, q)
    bad = [names[k] for k in sorted([*bad, *asked[wanted.wrong(chosen, q)].tolist()])]
    if chosen is now:
        return None, bad
    offset = {t: v for t, v in law.offset.items() if t not in targets}
    offset.update({t: int(row[0]) for t, row in zip(targets, chosen.known) if row[0]})
    basis = [{**{t: v for t, v in line.items() if t not in targets},
              **{t: int(v) for t, v in zip(targets, chosen.known[:, 1 + k]) if v}} for k, line in enumerate(shared)]
    basis += [{t: v for t, v in line.items() if t not in targets} for line in own]
    basis += [{t: int(v) for t, v in zip(targets, line) if v} for line in chosen.own.T]
    basis = _row_reduce([row for row in basis if row], q)
    for row in basis:
        pivot = min(row)
        if pivot in offset:
            _add_row(offset, row, -offset[pivot], q)
    return CosetLaw(dict(sorted(offset.items())), [dict(sorted(row.items())) for row in basis]), bad
