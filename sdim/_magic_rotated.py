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
from .magic import CosetLaw, MagicCircuitError, _expand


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
    free = np.setdiff1d(np.arange(m.shape[1]), pivots)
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
    """

    shift: np.ndarray
    turns: np.ndarray
    gates: list
    applied: list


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


MAX_TRIED = 31          # up to this q, `SharedCoins` tries every ratio of two columns
MAX_PRODUCTS = 2000     # how many products of two declarations `unheld_products` compares with their columns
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
        faults, q = self.group.faults, self.q
        noise = faults[0]
        start = noise.probe_start.tolist()
        entries, n = _unit_rows(faults), self.n_targets
        at = {g: i for i, g in enumerate(self.axes)}
        shift = np.zeros(start[-1], dtype=np.int64)
        turns = np.zeros((start[-1], len(at)), dtype=np.int64)
        for r in range(start[-1]):
            chain = {}
            for t, v in entries(r):
                if t == self.target:
                    shift[r] = v % q
                elif t >= n:
                    chain[t - n] = v
            if chain:
                for g, v in _expand(self.analysis, chain).items():
                    if g in at:
                        turns[r, at[g]] = v
        from .dem import _CODE_TABLE

        gates, applied = [], []
        for gate, code in enumerate(noise.code_arr.tolist()):
            units = np.arange(start[gate], start[gate + 1])
            if _CODE_TABLE[code]:
                table = noise.tables[gate]
                every = table.coefficients[table.probabilities > 0]
                rows = _reduce(every, q)[0]
                every = np.unique(every % q, axis=0)
                applied.append(every if len(every) + (not (every == 0).all(axis=1).any()) < q ** len(rows) else None)
            else:
                applied.append(None)
                rows = np.eye(len(units), dtype=np.int64)
            gates.append((units, rows))
        return Faults(shift, turns, gates, applied)

    def _turns(self, gate: int) -> np.ndarray:
        """The totals of the generators of a noise gate."""
        units, rows = self.faults.gates[gate]
        return _product_mod(rows, self.faults.turns[units], self.q)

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
                raise self.refuse("its expectation is 0 without noise and can have another size after faults: "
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
        for gate in range(len(self.faults.gates)):
            rows = self._turns(gate)
            change = _product_mod(rows, self.per_axis.T, q)
            if change.any():
                self.broken.add(gate)
                rows = _product_mod(_null_rows(change.T, q), rows, q)
            keep.extend((gate, row) for row in rows if row.any())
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

    def factor(self, gate: int, units, coefficients) -> int | None:
        """The power of w by which a fault of a noise gate multiplies E, which is not 0 without it, or None when it makes E 0."""
        q = self.q
        c = np.asarray(coefficients, dtype=np.int64)[None, :] % q
        if gate not in self.broken and gate not in self.curved:
            return int(_product_mod(c, self.values[units][:, None], q)[0, 0])
        turns = _product_mod(c, self.faults.turns[units], q)
        if self._defect(turns).any():
            return None
        return (int(_product_mod(c, self.faults.shift[units][:, None], q)[0, 0]) + self._phase(turns[0])) % q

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


class SharedCoins:
    """
    Which declarations keep one coin after a fault that makes both 0.

    If the fault multiplies the expectation of P R^-a by a phase, the column of P is a times the column of R plus that
    phase. We ask this of two declarations at a time.
    """

    def __init__(self, em):
        self.em, self._pairs, self._products = em, {}, {}

    def relation(self, i: int, j: int, units, coefficients) -> tuple | None:
        """(a, phase) for declarations i and j, or None."""
        from ._magic_expectations import ExpectationModel, _commute

        em, q = self.em, self.em.dimension
        mine, theirs = em._decl[i], em._decl[j]
        if not _commute(mine.pauli, theirs.pauli, q):
            return None
        if (i, j) not in self._pairs:
            self._pairs[i, j] = ExpectationModel(em._circuit, [mine, theirs], keep_faults=True)._groups[0]
        pair = self._pairs[i, j]
        for a in self._ratios(pair, units, coefficients):
            product, start = self._product(i, j, a, pair)
            phase = None if start.zero else _factor(product, start, units, coefficients)
            if phase is not None:
                return a, phase
        return None

    def _product(self, i: int, j: int, a: int, pair) -> tuple:
        """The model of P R^-a and its value without noise."""
        from ._magic_expectations import ExpectationModel, _Declaration

        em, q = self.em, self.em.dimension
        if (i, j, a) not in self._products:
            mine, theirs = em._decl[i], em._decl[j]
            pauli = {v: tuple((x - a * y) % q for x, y in zip(mine.pauli.get(v, (0, 0)), theirs.pauli.get(v, (0, 0))))
                     for v in sorted({*mine.pauli, *theirs.pauli})}
            first, second = (_reads(pair, pair.n_real + t) for t in (0, 1))
            frame = {r: (first.get(r, 0) - a * second.get(r, 0)) % q for r in sorted({*first, *second})}
            text = " + ".join(f"{v}*rec[{r}]" for r, v in frame.items() if v)
            product = ExpectationModel(em._circuit, [_Declaration({v: p for v, p in pauli.items() if any(p)}, text, 0)],
                                       keep_faults=True)
            self._products[i, j, a] = product, product._value_at(0, {}, {})
        return self._products[i, j, a]

    @staticmethod
    def _ratios(pair, units, coefficients):
        """
        The a, 1 <= a < q, for which the fault keeps an expectation of P R^-a that is not 0 without it.

        The condition is that of `RotatedColumn._defects` with the entries of P minus a times those of R. On a
        direction in the radicals of both forms it is linear in a. Without one we try every a up to q = MAX_TRIED,
        and above it only 1 and -1.
        """
        an, q = pair.analysis, int(pair.analysis.dimension)
        if q == 2:
            return [1]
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

        def form(scale):
            return _product_mod(kappa.T * scale[None, :] % q, kappa, q)

        def defect(radical, scale):
            return _product_mod(_product_mod(radical, kappa.T, q) * scale[None, :] % q, turns[:, None], q)[:, 0]

        both = _null_rows(np.concatenate((form(mine), form(theirs))), q)
        x, y = defect(both, mine), defect(both, theirs)
        fixed = np.flatnonzero(y)
        if len(fixed):
            i = int(fixed[0])
            tried = [int(x[i]) * pow(int(y[i]), -1, q) % q]
        elif x.any():
            tried = []
        else:
            tried = [1, q - 1, *range(2, q - 1)] if q <= MAX_TRIED else [1, q - 1]
        kept = []
        for a in tried:
            scale = (mine - a * theirs % q) % q
            if a and not defect(_null_rows(form(scale), q), scale).any():
                kept.append(a)
        return kept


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

    def __init__(self, model, columns: list, fixed: list):
        """`columns` holds pairs (target, RotatedColumn), and `fixed` pairs (target, declaration) of those with one value."""
        self.model = model
        self.columns = columns
        self.fixed = fixed
        self._shared = SharedCoins(columns[0][1].em)
        noise = columns[0][1].group.faults[0]
        unit = {key: r for r, key in enumerate(zip(noise.probe_gate.tolist(), noise.probe_qudit.tolist(),
                                                   noise.probe_kind.tolist()))}
        self._unit = [unit[key] for key in zip(model.fault_gate.tolist(), model.fault_qudit.tolist(),
                                               model.fault_kind.tolist())]
        special = set().union(*(column.broken | column.curved for _, column in columns))
        self._gate = model.source_gate[model.source_ptr[:-1]].tolist()
        self.mechanisms = {m for m in range(model.num_mechanisms)
                           if self._gate[m] in special}

    def extend(self, m: int, alternative, law):
        """The law of an alternative of mechanism m with these columns."""
        units = [self._unit[r] for r in self.model.rows(m)]
        partners = list(self.fixed)                              # the columns whose coin a later one can share
        for target, column in self.columns:
            law = column.record(self._gate[m], units, alternative.coefficients, law, target,
                                f"{alternative.name} of {self.model.source(m)}")
            if {target: 1} in law.basis:
                law = self._share(column.k, target, partners, units, alternative.coefficients, law)
            partners.append((target, column.k))
        return law

    def _share(self, k: int, target: int, partners: list, units, coefficients, law):
        """The law with the own coin of a column replaced by that of an earlier one, if their product keeps its size."""
        q = self.model.dimension
        for earlier, other in partners:
            if not any(earlier in row for row in law.basis):
                continue
            found = self._shared.relation(k, other, units, coefficients)
            if found is None:
                continue
            a, phase = found
            basis = []
            for row in law.basis:
                if row == {target: 1}:
                    continue
                value = a * row.get(earlier, 0) % q
                basis.append(dict(sorted({**row, target: value}.items())) if value else row)
            offset = {t: v for t, v in law.offset.items() if t != target}
            value = (phase + a * offset.get(earlier, 0)) % q
            if value:
                offset[target] = value
            return CosetLaw(dict(sorted(offset.items())), basis)
        return law


def _reads(group, target: int) -> dict:
    """{record: coefficient} of the frame of a target of a group. The ancillas of the group come after the records."""
    sweep = group.analysis._sweep
    ptr, tgt, coef = sweep.rptr.tolist(), sweep.rtgt.tolist(), sweep.rcoef.tolist()
    records = len(ptr) - 1 - int(sweep.num_axes) - (int(group.analysis.num_targets) - group.n_real)
    q = int(group.analysis.dimension)
    return {r: coef[e] % q for r in range(records) for e in range(ptr[r], ptr[r + 1]) if tgt[e] == target and coef[e] % q}


def _up_to_a_power(pauli: dict, frame: dict, q: int) -> tuple:
    """A key that a declaration shares with its powers."""
    entries = [((0, *key), v % q) for key, v in (((a, kind), pair[kind]) for a, pair in pauli.items() for kind in (0, 1))]
    entries = sorted([(key, v) for key, v in entries if v] + [((1, record, 0), v % q) for record, v in frame.items() if v % q])
    if not entries:
        return ()
    scale = pow(entries[0][1], -1, q)
    return tuple((key, v * scale % q) for key, v in entries)


def unheld_products(em, model, start: int, kept: list, records, names: list, source) -> list:
    """
    The products P R^b of two declarations whose value after a fault is not what their two columns give.

    Each column is exact by itself. But P and R can both keep their size after a fault that makes P R^b 0 or gives it another
    phase, and at q = 3 a fault that makes both 0 can keep P R and P R^-1. Then no law of two columns gives all products.

    Args:
        em (ExpectationModel): The declarations.
        model (MagicModel): The model with the columns, unmerged. Declaration i is its target start + i.
        kept (list): The declarations with a column.
        records (RecordColumns): The columns that some faults change by a record, or None.
        names (list): The name of each declaration.
        source: Gives the name of a noise gate.

    Returns:
        list: One sentence per pair of declarations, which names the pair, a fault and the product.
    """
    from ._magic_columns import _product_text
    from ._magic_expectations import ExpectationModel, _commute, _Declaration
    from ._magic_lines import _alternative_laws

    q = em.dimension
    where = {i: (em._groups[em._where[i][0]], em._where[i][1]) for i in kept}
    kept = [i for i in kept if where[i][0].entries[where[i][1]] and not em._value_at(i, {}, {}).zero]
    if len(kept) < 2:
        return []
    frames = {i: _reads(*where[i]) for i in kept}
    declared = {_up_to_a_power(em._decl[i].pauli, frames[i], q) for i in kept}
    powers = range(1, q) if q <= MAX_TRIED else (1, q - 1, 2, q - 2)
    products, pairs, more = [], [], False
    for n, i in enumerate(kept):
        for j in kept[n + 1:]:
            first, second = em._decl[i].pauli, em._decl[j].pauli
            if not _commute(first, second, q):
                continue
            for b in powers:
                pauli = {a: tuple((x + b * y) % q for x, y in zip(first.get(a, (0, 0)), second.get(a, (0, 0))))
                         for a in sorted({*first, *second})}
                pauli = {a: pair for a, pair in pauli.items() if any(pair)}
                frame = {t: v for t in sorted({*frames[i], *frames[j]})
                         if (v := (frames[i].get(t, 0) + b * frames[j].get(t, 0)) % q)}
                if not pauli or _up_to_a_power(pauli, frame, q) in declared:
                    continue
                if len(products) == MAX_PRODUCTS:
                    more = True
                    break
                products.append(_Declaration(pauli, " + ".join(f"{v}*rec[{t}]" for t, v in frame.items()), 0))
                pairs.append((i, j, b))
    if not products:
        return []
    joint = ExpectationModel(em._circuit, products, keep_faults=True)
    alone: dict = {}

    def column(of, k: int):
        """The column of declaration k of a model, or None when its phases under two faults do not add up."""
        try:
            return RotatedColumn(of, k, "", source)
        except MagicCircuitError:
            return None

    noise = joint._groups[0].faults[0]
    number = {key: r for r, key in enumerate(zip(noise.probe_gate.tolist(), noise.probe_qudit.tolist(), noise.probe_kind.tolist()))}
    unit = [number[key] for key in zip(model.fault_gate.tolist(), model.fault_qudit.tolist(), model.fault_kind.tolist())]
    mechanisms: dict = {}
    for m, gate in enumerate(model.source_gate[model.source_ptr[:-1]].tolist()):
        mechanisms.setdefault(gate, []).append(m)
    laws: dict = {}

    def alternatives(m: int) -> list:
        if m not in laws:
            extend = records is not None and m in records.mechanisms
            laws[m] = [(alt, records.extend(m, alt, law) if extend else law)
                       for alt, law in _alternative_laws(model, m, model.rows(m))]
        return laws[m]

    def differs(k: int, text: str) -> str | None:
        """What shows that the columns do not hold product k, and what to do, or None."""
        i, j, b = pairs[k]
        product = column(joint, k)
        if product is None:
            return (f"two faults together change the expectation of {text} in a way that no column holds, so "
                    "read this product with ExpectationModel.value")
        for x in (i, j):
            if x not in alone:
                alone[x] = column(em, x)
        parts = [alone[i], alone[j]]
        special = product.broken | product.curved
        if None in parts:
            gates = range(len(product.faults.gates))
        else:
            special = special.union(*(part.broken | part.curved for part in parts))
            gap = (product.values - parts[0].values - b * parts[1].values) % q
            gates = [gate for gate, (units, rows) in enumerate(product.faults.gates)
                     if gate in special or _product_mod(rows, gap[units][:, None], q).any()]
        for gate in gates:
            for m in mechanisms.get(gate, ()):
                units = [unit[r] for r in model.rows(m)]
                for alternative, law in alternatives(m):
                    row = [(line.get(start + i, 0) + b * line.get(start + j, 0)) % q for line in (law.offset, *law.basis)]
                    if product.factor(gate, units, alternative.coefficients) != (None if any(row[1:]) else row[0]):
                        return (f"{alternative.name} of {model.source(m)} changes the expectation of {text} in another way than "
                                "the product of the two columns says, so declare this product as well and read its own column")
        return None

    out, done = [], set()
    for k, (i, j, _) in enumerate(pairs):
        if (i, j) in done or joint._value_at(k, {}, {}).zero:
            continue
        frame = products[k].frame
        found = differs(k, _product_text(products[k].pauli) + (f" with the frame {frame}" if frame else ""))
        if found:
            done.add((i, j))
            out.append(f"{names[i]} and {names[j]}: {found}")
    if more:
        out.append(f"Only the first {MAX_PRODUCTS} products of two declarations were compared")
    return out
