"""
Random decisions that read a T axis at q = 2 (section 24.9 of `sdim/tableau/MAGIC.md`).

A record that is measured after a T gate on its worldline can still be a plain coin, or a coin that is
tied to other records and to the detectors. This module finds the ties. The decision model of a circuit
at q = 2 holds a `QubitTies` when a random decision reads a T axis or shares a gauge column with one:

1. `find_ties` picks the combinations c of random decisions that can have a fixed value, and refuses the
   circuit when the law of some combination is not flat (a Born decision).
2. `QubitTies.solve` takes the terms of one shot and returns its plan: which decisions are free coins,
   and each other decision as a constant plus free coins plus detector shifts.
3. `apply_plans` writes the decisions of a batch of shots from their plans.

The combinations are sets of decision indices, the rows kappa and zeta are sets of gauge columns in the
coordinates of section 5.5, and the axes are grouped by the runs of section 15.2.
"""

from __future__ import annotations

from itertools import product as _product
from typing import NamedTuple

import numpy as np

from ._lazy_jit import _kernel

# The Born test looks at 2^k combinations of the k random decisions that fail (D1) together. Above this k the
# circuit is refused without the look.
MAX_SEARCH = 12


class Plan(NamedTuple):
    """
    The random decisions of a shot, given the terms of its faults.

    Attributes:
        constant (dict): {decision: bit}, for the decisions that are not free.
        coins (dict): {decision: free decisions whose coins it adds}. A free decision adds its own.
        shifts (dict): {decision: targets}: the detectors, observables and deterministic decisions
            whose shifts beyond F it adds.
    """

    constant: dict
    coins: dict
    shifts: dict


def _sum(sets) -> frozenset:
    """The sum over F_2 of sets."""
    out: frozenset = frozenset()
    for item in sets:
        out ^= item
    return out


def _eliminate(rows: list) -> tuple:
    """
    Gaussian elimination over F_2 on (row, tag) pairs of sets.

    Returns:
        tuple: (basis, kernel): basis maps a pivot to (row, tag), kernel lists the tags of the
            combinations whose rows add up to nothing.
    """
    basis: dict = {}
    kernel = []
    for row, tag in rows:
        row, tag = reduce_row(basis, row, tag)
        if row:
            basis[min(row)] = (row, tag)
        else:
            kernel.append(tag)
    return basis, kernel


def reduce_row(basis: dict, row, tag=frozenset()) -> tuple:
    """The row with the pivots of `basis` removed, and `tag` plus the tags of the rows that were added."""
    row, tag = set(row), set(tag)
    skipped = set()
    while row - skipped:
        pivot = min(row - skipped)
        found = basis.get(pivot)
        if found is None:
            skipped.add(pivot)
            continue
        row ^= found[0]
        tag ^= found[1]
    return row, tag


class QubitTies:
    """
    What a decision model at q = 2 keeps to draw random decisions on T axes.

    Attributes:
        random (list): The random decisions, increasing.
        combos (list): A basis of the combinations that can have a fixed value (V of section 24.9).
        coin_rows (dict): {random decision: its coin row without noise, or its gauge row if it fails (D1)}.
        noiseless_rows (dict): The coin rows that a circuit without faults draws from its gauge events.
    """

    def __init__(self, runs, zeta, random, combos, completions, values, fixed, coin_rows, noiseless_rows):
        self._runs = runs
        self.random = random
        self.combos = combos
        self._completions = completions
        self._values = values
        self._fixed = fixed
        self._seen = [runs.seen(c) for c in combos]
        self._rows = [_coin_row(runs, _sum(zeta[k] for k in c), runs.seen(c)) for c in combos]
        self.coin_rows = coin_rows
        self.noiseless_rows = noiseless_rows
        self._plans: dict = {}

    def key(self, terms) -> tuple:
        """The part of the terms (run, W, A) of a shot that its plan depends on."""
        turned: dict = {}
        for r, w, _ in terms:
            turned[r] = (turned.get(r, 0) + w) % 4
        return tuple(sorted((r, w) for r, w in turned.items() if w))

    def plan(self, key: tuple) -> Plan:
        """`solve(key)`, kept."""
        found = self._plans.get(key)
        if found is None:
            found = self.solve(key)
            if len(self._plans) < 1 << 16:
                self._plans[key] = found
        return found

    def solve(self, key: tuple) -> Plan:
        """
        The plan of the shots whose terms have this key (section 24.9).

        A combination c is tied when its coin row f_T(c) is the sum of the coin rows of some
        detectors D. Then c + D has a fixed value, which (24.17) gives. The tied combinations form
        a group, and each one of its reduced basis fixes its last decision.
        """
        runs = self._runs
        turned = dict(key)
        # The coin row f_T is f_0 plus the rows kappa of the runs with an odd weight behind the faults that the
        # combination sees. A detector has f_0 = 0.
        rows: dict = {}
        for r, w in key:
            if w % 2:
                for t in runs.fixed[r]:
                    rows[t] = rows.get(t, frozenset()) ^ runs.kappa[r]
        basis, _ = _eliminate([(set(rows[t]), {("D", t)}) for t in sorted(rows)])
        change = [_sum(runs.kappa[r] for r, w in key if w % 2 and r in seen) for seen in self._seen]
        tied = []
        for i, row in enumerate(self._rows):
            row, tag = reduce_row(basis, row ^ change[i], {("C", i)})
            if row:
                basis[min(row)] = (row, tag)
            else:
                tied.append(tag)
        fixes = []
        for tag in tied:
            chosen = sorted(i for kind, i in tag if kind == "C")
            targets = frozenset(t for kind, t in tag if kind == "D")
            fixes.append((_sum(self.combos[i] for i in chosen), targets, self._value(chosen, targets, turned)))
        # One marker per (constant, target) rides along with the elimination of the combinations.
        marked = [{*combo, *((-1 - t) for t in targets), *(("one",) if value else ())}
                  for combo, targets, value in fixes]
        constant, coins, shifts = {}, {}, {}
        for pivot, row in _pivot_rows(marked):
            constant[pivot] = int("one" in row)
            coins[pivot] = sorted(k for k in row if k != "one" and k >= 0 and k != pivot)
            shifts[pivot] = sorted(-1 - k for k in row if k != "one" and k < 0)
        for k in self.random:
            if k not in constant:
                constant[k], coins[k], shifts[k] = 0, [k], []
        return Plan(constant, coins, shifts)

    def _value(self, chosen, targets, turned) -> int:
        """
        The fixed value of c + D without the shifts F, with D counted from its noiseless values: (24.17).

        c'_J of the product comes from the c' of its factors by
        c'(J + J') = c'(J) + c'(J') + 2 |E_J n A_J'|, and the c' of D from its noiseless value by
        (19.14).
        """
        runs = self._runs
        phase, done, seen = 0, frozenset(), frozenset()
        for i in chosen:
            phase += self._values[i] + 2 * len(done & self._seen[i])
            done ^= self._completions[i]
            seen ^= self._seen[i]
        seen_d: frozenset = frozenset()
        r_d = 0
        for t in targets:
            seen_d ^= runs.sees_fixed.get(t, frozenset())
            r_d += self._fixed[t]
        twice = 4 * r_d - sum(runs.weight[r] * (2 * runs.sign[r] - 1) for r in seen_d)
        if twice % 2:
            raise RuntimeError("a deterministic combination of detectors has an odd phase")
        phase += (twice // 2) % 4 + 2 * len(done & seen_d)
        total = 2 * phase
        for r in seen ^ seen_d:
            total += (runs.weight[r] - 2 * turned.get(r, 0)) * (2 * runs.sign[r] - 1)
        total %= 8
        if total % 4:
            raise RuntimeError("a tied combination of decisions has a value that is not a sign")
        return (total // 4 + r_d) % 2


def _pivot_rows(marked: list) -> list:
    """
    The reduced rows of sets of decisions, each with its last decision as its pivot.

    The marker "one" and the negative entries of a set ride along and are never a pivot.
    """
    basis: dict = {}

    def last(row):
        return max((k for k in row if k != "one" and k >= 0), default=None)

    for row in marked:
        row = set(row)
        pivot = last(row)
        while pivot is not None and pivot in basis:
            row ^= basis[pivot]
            pivot = last(row)
        if pivot is not None:
            basis[pivot] = row
        elif row == {"one"}:
            raise RuntimeError("the ties of the decisions contradict each other")
    for pivot in sorted(basis):
        for other in basis:
            if other != pivot and pivot in basis[other]:
                basis[other] = basis[other] ^ basis[pivot]
    return [(pivot, basis[pivot]) for pivot in sorted(basis)]


def _coin_row(runs, start, seen) -> set:
    """
    The coin row f_0 of a combination with (D1): the gauge columns whose coins flip its noiseless value.

    f_0 = zeta + sum b kappa + (sum w kappa) / 2 over the runs `seen` that it does not commute with, as in
    (D2) of section 19.6. `start` is zeta.
    """
    out = set(start)
    half: dict = {}
    for r in seen:
        w = runs.weight[r] % 4
        if w == 2:
            out ^= runs.kappa[r]
        elif w:
            if runs.sign[r]:
                out ^= runs.kappa[r]
            for k in runs.kappa[r]:
                half[k] = half.get(k, 0) + (1 if w == 1 else -1)
    for k, v in half.items():
        if v % 2:
            raise RuntimeError("the coin row of a decision that fails (D1) was asked for")
        if v % 4:
            out ^= {k}
    return out


class _Runs:
    """
    The runs with a non-empty row img, as sets.

    weight, sign and kappa are per run. `fixed[r]` holds the targets with a fixed noiseless value that run
    r acts on, `sees_fixed` the runs of each such target, and `sees` the runs of each random decision.
    """

    def __init__(self, an, n_real: int, random: list):
        from .magic import _chains_of, _true_kappa

        ch = _chains_of(an)
        weights = np.concatenate(([0], np.cumsum(np.asarray(an.axis_sign, dtype=np.int64)[ch.order])))
        self.gate = ch.run_axis.tolist()
        self.sign = [int(b) & 1 for b in ch.run_phase.tolist()]
        self.weight = ((weights[ch.run_end] - weights[ch.run_start]) % 8).tolist()
        self.kappa = {}
        self.fixed = {}
        self.sees_fixed: dict = {}
        self.sees = {k: frozenset() for k in random}
        ip, it = ch.img_ptr.tolist(), ch.img_tgt.tolist()
        for r, g in enumerate(self.gate):
            targets = it[ip[r]:ip[r + 1]]
            if not targets:
                continue
            self.kappa[r] = frozenset(_true_kappa(an, g))
            self.fixed[r] = [t for t in targets if t - n_real not in self.sees]
            for t in targets:
                if t - n_real in self.sees:
                    self.sees[t - n_real] ^= {r}
                else:
                    self.sees_fixed[t] = self.sees_fixed.get(t, frozenset()) ^ {r}

    def seen(self, combo) -> frozenset:
        """The runs that do not commute with the combination of random decisions."""
        return _sum(self.sees[k] for k in combo)

    def quadratic(self, seen) -> set:
        """(D1) of a combination that sees these runs: the entries of sum kappa kappa^T over its odd weights."""
        out: set = set()
        for r in seen:
            if self.weight[r] % 2:
                row = sorted(self.kappa[r])
                out ^= {(a, b) for i, a in enumerate(row) for b in row[i:]}
        return out


def find_ties(an, n_real: int, random: list, reference, faults: bool = True, refuse: bool = True) -> tuple:
    """
    The ties of the random decisions of a circuit at q = 2, or the decisions that make it a Born circuit.

    Args:
        an: The analysis of the circuit with its decisions as the targets after `n_real`.
        random (list): The random decisions.
        reference: The noiseless values of all targets, read for those that have one.
        faults (bool): Whether the circuit has noise gates or ports. Without them only the noiseless law counts.
        refuse (bool): With False a Born circuit gives its ties too. The combinations that fail (D1) are never tied.

    Returns:
        tuple: (ties, born): a `QubitTies` and an empty list, or None and the decisions of the
            combinations whose law is not flat.
    """
    from ._magic_qubit import query_phases

    runs = _Runs(an, n_real, random)
    zeta = {k: frozenset(c for c, v in an.zeta(n_real + k).items() if v % 2) for k in random}
    span, _ = _eliminate([(set(runs.kappa[r]), {r}) for r in sorted(runs.kappa)])
    # The combinations whose gauge row lies in the span of the rows kappa. All others are coins.
    _, inside = _eliminate([(reduce_row(span, zeta[k])[0], {k}) for k in random])
    # (D1) on them. Its failure is harmless when no run that can act together with the combination completes it.
    quad = [({(0, *e) for e in runs.quadratic(runs.seen(c))}, set(c)) for c in inside]
    failing, combos = _eliminate(quad)
    if failing and refuse:
        near, _ = _eliminate([(set(runs.kappa[r]), {r}) for r in sorted(runs.kappa) if runs.fixed[r]])
        born = _born(runs, zeta, inside, near if faults else None)
        if born:
            return None, born
    combos = [frozenset(c) for c in combos]
    completions, queries = [], []
    for c in combos:
        rest, tag = reduce_row(span, _sum(zeta[k] for k in c))
        if rest:
            raise RuntimeError("a tied combination of decisions has no completion")
        completions.append(frozenset(tag))
        queries.append((sorted(runs.gate[r] for r in tag), tuple(n_real + k for k in sorted(c))))
    values = query_phases(an._sweep, queries).tolist() if queries else []
    values = [(t + 2 * sum(runs.sign[r] for r in e)) % 4 for t, e in zip(values, completions)]
    fixed = [int(v) for v in reference]
    coin_rows = {k: dict.fromkeys(sorted(zeta[k] if runs.quadratic(runs.sees[k])
                                         else _coin_row(runs, zeta[k], runs.sees[k])), 1) for k in random}
    return QubitTies(runs, zeta, random, combos, completions, values, fixed, coin_rows,
                     _noiseless_rows(runs, zeta, random)), []


def _born(runs, zeta: dict, inside: list, near: dict | None) -> list:
    """
    The decisions of a combination that fails (D1) and that a set of faults can give a law that is not flat.

    For c in the span of `inside` with a failing (D1), every characteristic value of c + D is 0
    when zeta_c is not in the span of the rows kappa of the runs that c or some detector sees. `near` holds
    the rows of the detectors' runs. In a circuit without faults it is None, and the noiseless value of c is
    tested itself.
    """
    if len(inside) > MAX_SEARCH:
        return sorted(set().union(*inside))
    for bits in _product((0, 1), repeat=len(inside)):
        combo = _sum(frozenset(c) for c, bit in zip(inside, bits) if bit)
        seen = runs.seen(combo)
        if not runs.quadratic(seen):
            continue
        if near is None:
            if not _is_coin(runs, _sum(zeta[k] for k in combo), seen):
                return sorted(combo)
            continue
        basis = dict(near)
        for r in sorted(seen):
            rest, _ = reduce_row(basis, runs.kappa[r])
            if rest:
                basis[min(rest)] = (rest, frozenset())
        if not reduce_row(basis, _sum(zeta[k] for k in combo))[0]:
            return sorted(combo)
    return []


def _is_coin(runs, start, seen) -> bool:
    """
    Whether the noiseless value of a combination that fails (D1) is 0: its Gauss sum (24.15) vanishes.

    The exponent is q(u) = sum a_k u_k + 2 sum_{k<l} B_kl u_k u_l mod 4, with q(u + v) = q(u) + q(v) + 2 u.B v. So q
    is linear on the radical of B with values 0 and 2, and the sum is 0 exactly when it is 2 somewhere there.
    """
    linear = {k: 2 for k in start}
    for r in seen:
        for k in runs.kappa[r]:
            linear[k] = (linear.get(k, 0) + runs.weight[r] * (1 + 2 * runs.sign[r])) % 4
    quad = runs.quadratic(seen)
    rows: dict = {k: set() for k in linear}
    for a, b in quad:
        rows[a].add(b)
        rows[b].add(a)
    _, radical = _eliminate([(rows[k], {k}) for k in sorted(rows)])
    return any((sum(linear[k] for k in u) + 2 * sum(a != b and a in u and b in u for a, b in quad)) % 4 for u in radical)


def _noiseless_rows(runs, zeta: dict, random: list) -> dict:
    """
    {decision: its coin row without noise}, for the decisions whose rows are independent of those before.

    A circuit without faults draws these decisions from the coins of its gauge events, as it does
    for a decision that reads no T axis. So a suffix that adds a T gate leaves them as they are.
    """
    out = {}
    basis: dict = {}
    for k in random:
        if runs.quadratic(runs.sees[k]):
            continue
        row = _coin_row(runs, zeta[k], runs.sees[k])
        rest, _ = reduce_row(basis, row)
        if rest:
            basis[min(rest)] = (rest, frozenset())
            out[k] = sorted(row)
    return out


def pack_plans(plans: list, random: list) -> tuple:
    """Plans as flat arrays for `apply_plans`: (constant, coin_ptr, coin, shift_ptr, shift), one row per (plan, decision)."""
    constant, coin_ptr, coin, shift_ptr, shift = [], [0], [], [0], []
    for plan in plans:
        for k in random:
            constant.append(plan.constant[k])
            coin.extend(plan.coins[k])
            coin_ptr.append(len(coin))
            shift.extend(plan.shifts[k])
            shift_ptr.append(len(shift))
    return tuple(np.array(x, dtype=np.int64) for x in (constant, coin_ptr, coin, shift_ptr, shift))


@_kernel(nogil=True)
def apply_plans(det, obs, det0, obs0, n_obs, plan_of, random, constant, coin_ptr, coin, shift_ptr, shift, free):
    """
    Writes the random decisions of every shot.

    det0 and obs0 hold the shifts F of the shots, det and obs the shifts after the coins of the terms
    (without references). `free` holds one coin per (shot, decision). Decision k = random[i] of a
    shot with plan p gets F_k + constant + its free coins + the shifts beyond F of its targets.
    """
    nd = det.shape[1]
    m = random.shape[0]
    for s in range(det.shape[0]):
        for i in range(m):
            row = plan_of[s] * m + i
            k = random[i]
            v = np.int64(obs0[s, n_obs + k]) + constant[row]
            for e in range(coin_ptr[row], coin_ptr[row + 1]):
                v += free[s, coin[e]]
            for e in range(shift_ptr[row], shift_ptr[row + 1]):
                t = shift[e]
                if t < nd:
                    v += np.int64(det[s, t]) + np.int64(det0[s, t])
                else:
                    v += np.int64(obs[s, t - nd]) + np.int64(obs0[s, t - nd])
            obs[s, n_obs + k] = v & 1
