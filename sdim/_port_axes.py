"""
The rotation axes of a circuit at its end, with their phases (section 25.6 of `sdim/tableau/MAGIC.md`).

Every record is the Z of a fresh qudit and every reset gives a fresh qudit, so the circuit is a Clifford circuit with
rotations. We carry each axis forward from its T gate to the end as w^c W(x, z), with the exact phase c, and with them
the stabilizers of the noiseless state that commute with every rotation. An axis times such a stabilizer
rotates the noiseless state in the same way, so what an axis does outside the register can be read
from the records when some product of stabilizers takes it there.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class ForwardAxes:
    """
    The axes and stabilizers of a sweep at the end of the circuit.

    Rows are (x, z) over the qudits of the circuit, then the records in circuit order, then the qudits that resets
    have dropped. At odd q entries and phases are mod q. At q = 2 they are mod 4, the lifted labels and the powers of i
    of section 19.1. The first `targets` detectors and observables of the sweep can be read.
    """

    def __init__(self, sweep, targets: int, images: bool = False):
        q, n = int(sweep.dimension), int(sweep.num_qudits)
        gid = sweep.gid.tolist()
        records, resets = sum(g in (14, 15) for g in gid), sum(g == 16 for g in gid)
        self.dimension, self.num_qudits, self.num_records = q, n, records
        self.modulus = mod = 4 if q == 2 else q
        self.size = size = n + records + resets
        axes = int(sweep.num_axes)
        rows = axes + size * (3 if images else 1)
        # Row g is axis g once its gate is reached, and row axes + v starts as Z of wire v. With `images` the X and
        # then the Z of every wire follow, which no rotation changes.
        x, z = np.zeros((size, rows), dtype=np.int64), np.zeros((size, rows), dtype=np.int64)
        c = np.zeros(rows, dtype=np.int64)
        z[np.arange(size), axes + np.arange(size)] = 1
        alive = np.ones(rows, dtype=bool)
        alive[:axes] = False
        alive[axes + size:] = False
        if images:
            x[np.arange(size), axes + size + np.arange(size)] = 1
            z[np.arange(size), axes + 2 * size + np.arange(size)] = 1
        half = 0 if q == 2 else (q + 1) // 2
        unit = mod // q if q == 2 else 1                         # the phase of w

        def hadamard(a, inverse):
            old = x[a].copy()
            x[a], z[a] = (z[a], -old % mod) if inverse else (-z[a] % mod, old)

        slot, record, dropped, axis = {}, 0, n + records, 0
        ops = zip(gid, sweep.qa.tolist(), sweep.qb.tolist(), sweep.mul_a.tolist(), sweep.mul_inv.tolist())
        for g, a, b, m, inverse in ops:
            if g in (1, 2):
                c += (-1 if g == 1 else 1) * unit * z[a]
            elif g in (3, 4):
                c += (1 if g == 3 else -1) * unit * x[a]
            elif g in (5, 6):
                hadamard(a, g == 6)
            elif g in (7, 8, 1000):
                power = {7: 1, 8: -1}.get(g, m)
                c -= power * half % mod * x[a] % mod
                z[a] = (z[a] + power * x[a]) % mod
                if g == 1000:                                    # P^m Z^inverse
                    c += unit * inverse % mod * x[a] % mod
            elif g in (9, 10):
                s = 1 if g == 9 else -1
                x[b] = (x[b] + s * x[a]) % mod
                z[a] = (z[a] - s * z[b]) % mod
            elif g in (11, 12):
                s = 1 if g == 11 else -1
                z[b], z[a] = (z[b] + s * x[a]) % mod, (z[a] + s * x[b]) % mod
            elif g == 13:
                x[[a, b]], z[[a, b]] = x[[b, a]], z[[b, a]]
            elif g == 22 and q > 2:
                x[a], z[a] = x[a] * m % mod, z[a] * inverse % mod
            elif g in (14, 15):
                f, record = n + record, record + 1
                if g == 15:
                    hadamard(a, True)
                x[f] = (x[f] + x[a]) % mod
                z[a] = (z[a] - z[f]) % mod
                if g == 15:
                    hadamard(a, False)
                if b >= 0:
                    slot[b] = f
            elif g == 16:
                # The old qudit moves to the wire that was fresh, and the fresh one takes its place.
                x[[a, dropped]], z[[a, dropped]] = x[[dropped, a]], z[[dropped, a]]
                dropped += 1
            elif g in (23, 24):
                self._keep_commuting(x, z, c, alive, a, axes)
                z[a, axis] = 1
                axis += 1
            elif g == 1001:
                f = slot[b]
                x[a] = (x[a] + m * x[f]) % mod
                z[f] = (z[f] - m * z[a]) % mod
            elif g == 1002:
                f = slot[b]
                z[a], z[f] = (z[a] + m * x[f]) % mod, (z[f] + m * x[a]) % mod
            c %= mod
        self.axes = [(x[:, g].copy(), z[:, g].copy(), int(c[g])) for g in range(axes)]
        self.stabilizers = [(x[:, s].copy(), z[:, s].copy(), int(c[s])) for s in np.flatnonzero(alive).tolist()]
        self.images = (x[:, axes + size:], z[:, axes + size:], c[axes + size:]) if images else None
        # The records that each detector and observable reads.
        self.reads = np.zeros((records, targets), dtype=np.int64)
        ptr, target, value = sweep.rptr.tolist(), sweep.rtgt.tolist(), sweep.rcoef.tolist()
        for r in range(records):
            for i in range(ptr[r], ptr[r + 1]):
                if target[i] < targets:
                    self.reads[r, target[i]] = value[i] % q

    def _keep_commuting(self, x, z, c, alive, a, first) -> None:
        """Keeps the products of stabilizers that commute with a rotation about Z of wire a."""
        q = self.dimension
        moved = [s for s in np.flatnonzero(alive).tolist() if x[a, s] % q]
        if not moved:
            return
        pivot, rest = moved[0], moved[1:]
        inverse = pow(int(x[a, pivot]) % q, -1, q)
        old = (x[:, pivot].copy(), z[:, pivot].copy(), int(c[pivot]))
        for s in rest:
            power = -int(x[a, s]) * inverse % q
            x[:, s], z[:, s], c[s] = self.times((x[:, s], z[:, s], int(c[s])), old, power)
        alive[pivot] = False

    def pull_back(self, rows: list) -> tuple:
        """
        V^-1 A V for operators A at the end, with V the Clifford circuit without its rotations, as (labels, phases).
        Needs `images`.

        V W(u) V^-1 = w^(c . u) W(S u), where the images are the columns S and c. S keeps the symplectic form, which
        gives S^-1.
        """
        mod, (sx, sz, c), n = self.modulus, self.images, self.size
        x, z = (np.array([row[i] for row in rows], dtype=np.int64).reshape(len(rows), n) % mod for i in (0, 1))
        # [S u, S e] = [u, e], with e the X of a wire and then the Z of it.
        form = (_product(z, sx, mod) - _product(x, sz, mod)) % mod
        labels = np.concatenate((-form[:, n:] % mod, form[:, :n]), axis=1)
        phases = (np.array([row[2] for row in rows], dtype=np.int64) - _product(labels, c[:, None], mod)[:, 0]) % mod
        found = [self.bits(u[:n], u[n:], int(phase)) for u, phase in zip(labels, phases)]
        return (np.array([np.concatenate(row[:2]) for row in found], dtype=np.int64).reshape(len(rows), 2 * n),
                np.array([row[2] for row in found], dtype=np.int64))

    def times(self, u, v, power: int) -> tuple:
        """u v^power for two commuting rows."""
        mod = self.modulus
        x, z, c = v[0] * power % mod, v[1] * power % mod, v[2] * power
        if self.dimension == 2:                                  # W(u) W(v) = i^[u, v] W(u + v)
            c += int(u[1] @ x - u[0] @ z)
        return (u[0] + x) % mod, (u[1] + z) % mod, (u[2] + c) % mod

    def bits(self, x, z, c: int) -> tuple:
        """The row with entries in [0, q) and its phase as a power of w."""
        if self.dimension > 2:
            return x, z, c
        # W(u + 2 w) = (-1)^[w, u] W(u).
        a, b = x // 2, z // 2
        x, z = x % 2, z % 2
        c = (c + 2 * int(b @ x - a @ z)) % 4
        if c % 2:
            raise RuntimeError("an axis of the circuit is not Hermitian")
        return x, z, c // 2

    def on_register(self, g: int, output: list) -> tuple | None:
        """
        Axis g as (phase, reads): it acts on the noiseless state as w^(phase + reads . y) W on the
        register, with y the values of the targets in the shot without faults. None when it changes a
        record, or needs a record or a qudit that no target reads.
        """
        q, n = self.dimension, self.num_qudits
        row, wires, rec = self.axes[g], np.arange(self.size), slice(n, n + self.num_records)
        held = np.zeros(self.size, dtype=bool)
        held[rec] = True
        free = wires[~held]
        out = np.zeros(self.size, dtype=bool)
        out[output] = True
        # Unknowns: a power per stabilizer, and a coefficient per target. No product may change the register part.
        columns = [np.concatenate((s[0], s[1][free], s[1][rec])) for s in self.stabilizers]
        columns += [np.concatenate((np.zeros(self.size + len(free), dtype=np.int64), -self.reads[:, t]))
                    for t in range(self.reads.shape[1])]
        outside = np.where(out, 0, row[0]), np.where(out, 0, row[1])
        want = -np.concatenate((outside[0], outside[1][free], outside[1][rec])) % q
        found = _solve(np.array(columns, dtype=np.int64).reshape(len(columns), len(want)).T % q, want, q)
        if found is None:
            return None
        for power, s in zip(found.tolist(), self.stabilizers):
            if power:
                row = self.times(row, s, power)
        _, _, phase = self.bits(*row)
        return phase, found[len(self.stabilizers):]


class DecisionOperators(NamedTuple):
    """
    What the random decisions of a circuit measure, before any of its Clifford gates act.

    The circuit is V prod_g S_{P_g} |0...0>, with V Clifford and every record and reset on a wire of its own.
    Decision k then measures O_k = w^phase W(x, z) on prod_g S_{P_g} |0...0>, and has the value v on the
    eigenspace w^v. A fault set with the totals (F, T) sets the exponents of the S_{P_g} by T, and adds F to the value.

    Attributes:
        decisions (np.ndarray): int64[k]: the random decisions, in the order of `Result.decisions`. The others
            have one value without noise.
        operators (np.ndarray): int64[k, 2 n]: O_k on the n wires, the X powers and then the Z powers. The
            wires are the qudits of the circuit, the records in circuit order, then the qudits that resets drop.
        phases (np.ndarray): int64[k]: the power of w in front of each O_k.
        axes (np.ndarray): int64[g, 2 n]: P_g of every axis, numbered as in `Segment.analysis`.
        axis_phases (np.ndarray): int64[g]: the power of w in front of each P_g.
    """

    decisions: np.ndarray
    operators: np.ndarray
    phases: np.ndarray
    axes: np.ndarray
    axis_phases: np.ndarray


def decision_operators(sweep, first: int, classes: list) -> DecisionOperators:
    """The table of the decisions, which are the targets `first`, `first` + 1, ... of the sweep."""
    forward = ForwardAxes(sweep, first + len(classes), images=True)
    n, size = forward.num_qudits, forward.size
    random = [k for k, name in enumerate(classes) if name != "deterministic"]

    records = []
    for k in random:
        z = np.zeros(size, dtype=np.int64)
        z[n:n + forward.num_records] = forward.reads[:, first + k]
        records.append((np.zeros(size, dtype=np.int64), z, 0))
    return DecisionOperators(np.array(random, dtype=np.int64), *forward.pull_back(records), *forward.pull_back(forward.axes))


def _product(a, b, mod: int) -> np.ndarray:
    """a @ b mod `mod`, for entries in [0, mod) below 2^31 and fewer than 2^16 terms per sum."""
    high = (a >> 16) @ b % mod if mod > 1 << 16 else 0
    return (high * (1 << 16) + (a & 0xFFFF) @ b) % mod


def _solve(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray | None:
    """One x with a x = b mod q, or None."""
    a = np.concatenate((a, b[:, None]), axis=1) % q
    a = a[a.any(axis=1)]
    where, row = [], 0
    for column in range(a.shape[1] - 1):
        hit = np.flatnonzero(a[row:, column])
        if not len(hit):
            continue
        k = row + int(hit[0])
        a[[row, k]] = a[[k, row]]
        a[row] = a[row] * pow(int(a[row, column]), -1, q) % q
        others = np.flatnonzero(a[:, column])
        others = others[others != row]
        a[others] = (a[others] - a[others, column][:, None] * a[row] % q) % q
        where.append(column)
        row += 1
        if row == len(a):
            break
    if a[row:, -1].any():
        return None
    x = np.zeros(a.shape[1] - 1, dtype=np.int64)
    x[where] = a[:len(where), -1]
    return x
