"""
The shots of the state engine (`sdim._magic_state`) for circuits that `sdim.magic` refuses. Internal.

`prepare` makes the plan of a circuit and an engine for it: `sdim._native.MagicStateEngine`, or `Engine` below without
the extension.  Both draw the same rows.  Every binary64 operation is the same in the same order, no function of the C
library decides a digit, and the random numbers are the same.

How a shot is drawn
-------------------
Shots come in blocks of 256.  The walk over the faults starts from the xoshiro256** state of the block and leaves a
state.  Eight xoshiro256++ generators made from that one give the coins of the block and then, for each MEASURE, one
number per shot.  An outcome is the number of thresholds that are not above it.

Rounding
--------
After each MEASURE the vector gets a fixed phase and is rounded to multiples of 2**-40, so that equal states are the
same bytes and are kept once.  An outcome with less than 2**-40 of the weight is never drawn.  The law of the rows
differs from the exact one by at most the sum over the MEASUREs of sqrt(2 q**k) 2**-40 + 2**-40, in total variation,
with k the open qudits after each.
"""

from __future__ import annotations

import functools
import hashlib
import operator
from collections import deque
import os
import threading
import warnings
import weakref

import numpy as np

from . import _backend
from . import _magic_order as _order
from . import _magic_state as _state
from ._locks import alone_under_lock
from ._observable_sums import one_added_up
from ._signals import interrupt_behind
from ._workers import run_on_threads

__all__: list = []

_GRID = 40                    # bits
_SHOTS = 256                  # in a block
_NEVER = np.uint64(2**64 - 1)
_BYTES = _state._BYTES
_LIMIT = 1 << 30
# The refusals of the other samplers that the engine can take instead.
CODES = ("NONCOMMUTING_T_GATES", "FAULT_BETWEEN_MERGED_GATES", "QUBIT_ROTATED_DECISION", "BORN_DECISION")
_WORK = 30 * 10**9          # ns of one shot, by the count of `_work`
_DRAWS = 1 << 28            # ns of all shots drawn during set-up, by the same count
_TERMS = 1 << 14            # Paulis in `_expected`
_SEEN: dict = {}            # the last results of `_expected`
_TERM_STEPS = 1 << 18       # steps in `_expected` for all outputs of a circuit, about 0.1 s
_ORDER = {2: 8, 3: 9}         # the angles are multiples of a turn over this, or over q


# ---------------------------------------------------------------------- numbers
_SIN = (-1.66666666666666324348e-01, 8.33333333332248946124e-03, -1.98412698298579493134e-04, 2.75573137070700676789e-06,
        -2.50507602534068634195e-08, 1.58969099521155010221e-10)
_COS = (4.16666666666666019037e-02, -1.38888888888741095749e-03, 2.48015872894767294178e-05,
        -2.75573143513906633035e-07, 2.08757232129817482790e-09, -1.13596475577881948265e-11)


def _polynomial(z, terms):
    out = np.full_like(z, terms[-1])
    for c in terms[-2::-1]:
        out = c + z * out
    return out


def _roots(a, n: int) -> tuple:
    """cos and sin of 2 pi a / n for 0 <= a < n, by exact octants and fdlibm's polynomials on [0, pi / 4]."""
    a = np.asarray(a, dtype=np.int64)
    octant, rest = np.divmod(8 * a, n)
    t = np.where(octant & 1, n - rest, rest).astype(np.float64) / float(n) * 0.78539816339744828
    z = t * t
    s = t + t * z * _polynomial(z, _SIN)
    c = 1.0 - (0.5 * z - z * z * _polynomial(z, _COS))
    swap = ((octant + 1) >> 1) & 1 == 1
    x, y = np.where(swap, s, c), np.where(swap, c, s)
    return np.where((octant >= 2) & (octant < 6), -x, x), np.where(octant >= 4, -y, y)


def _lanes(after, words: int) -> np.ndarray:
    """The first `words` numbers, a multiple of 8, of the generators of each block, shape (blocks, words)."""
    after = np.asarray(after, dtype=np.uint64)
    at = after[:, :1] + np.arange(1, 33, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    at = (at ^ at >> np.uint64(30)) * np.uint64(0xBF58476D1CE4E5B9)
    at = (at ^ at >> np.uint64(27)) * np.uint64(0x94D049BB133111EB)
    at = (at ^ at >> np.uint64(31)).reshape(-1, 4, 8) ^ after[:, :, None]
    a, b, c, d = (at[:, r].copy() for r in range(4))
    out = np.empty((len(after), words // 8, 8), dtype=np.uint64)
    for i in range(words // 8):
        t = a + d
        out[:, i] = (t << np.uint64(23) | t >> np.uint64(41)) + a
        t = b << np.uint64(17)
        c ^= a
        d ^= b
        b ^= c
        a ^= d
        c ^= t
        d = d << np.uint64(45) | d >> np.uint64(19)
    return out.reshape(len(after), words)


def _in_order(values) -> float:
    """The sum of the rows of a table one after the other, then of its four columns."""
    s = np.cumsum(values, axis=0)[-1]
    return (s[0] + s[2]) + (s[1] + s[3])


def _by_four(values) -> np.ndarray:
    return np.append(values, np.zeros(-len(values) % 4)).reshape(-1, 4)


# ---------------------------------------------------------------------- the vectors
class _Qubits:
    """The vectors at q = 2, with at least four entries. Bit i of a place is qudit i."""

    def __init__(self, angles):
        half = np.array([(int(e[1]) - int(e[0])) % 8 for e in angles], dtype=np.int64)
        self.half = list(zip(*_roots(half, 16)))

    @staticmethod
    def length(k: int) -> int:
        return max(4, 1 << k)

    @staticmethod
    def _axis(x, z):
        return (sum(b << i for i, b in enumerate(x)), sum(b << i for i, b in enumerate(z)),
                sum(a & b for a, b in zip(x, z)) % 4)

    @staticmethod
    def _odd(v):
        for s in (16, 8, 4, 2, 1):
            v = v ^ v >> s
        return v & 1 == 1

    def rotate(self, vector, turns, digits):
        re, im = vector
        for t, digit in zip(turns, digits):
            size = self.length(len(t.x))
            re, im = (np.append(v, np.zeros(size - len(v))) for v in (re, im))
            x, z, turn = self._axis(t.x, t.z)
            c, s = self.half[t.angle]
            at = np.arange(size, dtype=np.int64) ^ x
            g = np.where(self._odd(z & at) ^ bool(digit & 1) ^ (turn in (0, 3)), -1.0, 1.0) * s
            if turn & 1:
                re, im = c * re + g * re[at], c * im + g * im[at]
            else:
                re, im = c * re - g * im[at], c * im + g * re[at]
        return re, im

    def weights(self, level, vector) -> np.ndarray:
        re, im = vector
        x, z, turn = self._axis(level.x, level.z)
        at = np.arange(len(re), dtype=np.int64) ^ x
        g = np.where(self._odd(z & at) ^ (turn in (1, 2)), -1.0, 1.0)
        parts = g * (re * im[at] - im * re[at]) if turn & 1 else g * (re * re[at] + im * im[at])
        norm, mean = _in_order(_by_four(re * re + im * im)), _in_order(_by_four(parts))
        return np.array([norm + mean, norm - mean])

    @staticmethod
    def norm(weight):
        return 1 / np.sqrt(2 * weight)

    def close(self, level, vector, outcome: int, f: float):
        re, im = vector
        x, z, turn = self._axis(level.x, level.z)
        i, low = np.arange(1 << (len(level.x) - 1), dtype=np.int64), 1 << level.at
        j = (i & ~(low - 1)) << 1 | (i & (low - 1))
        if x:
            t = j ^ x
            s = np.where(self._odd(z & t) ^ (turn >= 2) ^ bool(outcome), -1.0, 1.0)
            if turn & 1:
                out = (re[j] - s * im[t]) * f, (im[j] + s * re[t]) * f
            else:
                out = (re[j] + s * re[t]) * f, (im[j] + s * im[t]) * f
        else:
            j = np.where(self._odd(z & j) ^ bool(outcome), j | low, j)
            out = re[j] * (2 * f), im[j] * (2 * f)
        size = self.length(len(level.x) - 1)
        return tuple(np.append(v, np.zeros(size - len(v))) for v in out)


class _Qudits:
    """The vectors at odd q. Digit i of a place, to the base q, is qudit i."""

    def __init__(self, angles, q: int):
        self.q, self.angles = q, angles
        self.root = _roots(np.arange(q, dtype=np.int64), q)
        self.fine = _roots(np.arange(9, dtype=np.int64), 9) if q == 3 else self.root
        self.known: dict = {}

    def length(self, k: int) -> int:
        return self.q**k

    def _weights(self, angle: int) -> tuple:
        """The Fourier weights of a rotation and its angles on the eigenvalues, as (c, f)."""
        if angle not in self.known:
            q, (re, im), k = self.q, self.fine, np.arange(self.q, dtype=np.int64)
            a, b, c = (int(v) for v in self.angles[angle])
            power = np.array([a, b, c]) if q == 3 else (((a * k + b) % q * k + c) % q) * k % q
            order = len(re)
            found = np.empty((2, q))
            for s in range(q):
                j = (power + order - order // q * (s * k % q)) % order
                found[:, s] = np.cumsum(re[j])[-1] / float(q), np.cumsum(im[j])[-1] / float(q)
            self.known[angle] = tuple(found), (re[power], im[power])
        return self.known[angle]

    def _walk(self, x, z) -> tuple:
        """(j - x, z . j, x . z / 2) for all places j."""
        q = self.q
        back, dot, w, digit = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), 1, np.arange(q, dtype=np.int64)[:, None]
        for a, b in zip(x, z):
            back = ((digit - a) % q * w + back).reshape(-1)
            dot = ((dot + digit * b) % q).reshape(-1)
            w *= q
        return back, dot, sum(a * b for a, b in zip(x, z)) * ((q + 1) // 2) % q

    def _factors(self, c, t: int, base: int) -> tuple:
        e = (base + t * np.arange(self.q, dtype=np.int64)) % self.q
        wr, wi = self.root[0][e], self.root[1][e]
        return c[0][t] * wr - c[1][t] * wi, c[0][t] * wi + c[1][t] * wr

    def rotate(self, vector, turns, digits):
        q, (re, im) = self.q, vector
        for turn, digit in zip(turns, digits):
            c, f = self._weights(turn.angle)
            k = len(turn.x) - turn.grow
            back, dot, _ = self._walk(turn.x[:k], turn.z[:k])
            if not any(turn.x):
                at = (dot + digit) % q
                re, im = f[0][at] * re - f[1][at] * im, f[0][at] * im + f[1][at] * re
                continue
            dots = sum(a * b for a, b in zip(turn.x, turn.z)) * ((q + 1) // 2) % q
            size = len(re)
            new = np.zeros((2, size * q if turn.grow else size))
            at = np.arange(size, dtype=np.int64)
            for t in range(q):
                lr, li = self._factors(c, t, (digit * t + t * t * dots) % q)
                lr, li = lr[dot[at]], li[dot[at]]
                part = lr * re[at] - li * im[at], lr * im[at] + li * re[at]
                if turn.grow:
                    top = t * turn.x[k] % q * size
                    new[:, top:top + size] = part
                else:
                    new += part
                at = back[at]
            re, im = new
        return re, im

    def _parts(self, level, vector, outcomes):
        """The vector after each outcome, before it gets its norm."""
        q, (re, im) = self.q, vector
        back, dot, dots = self._walk(level.x, level.z)
        i, low = np.arange(len(re) // q, dtype=np.int64), q**level.at
        first = i // low * low * q + i % low
        for m in outcomes:
            if not any(level.x):
                j = first + (m - dot[first]) * pow(level.z[level.at], -1, q) % q * low
                yield re[j], im[j]
                continue
            j, x, y = first, np.zeros(len(i)), np.zeros(len(i))
            for t in range(q):
                e = ((q - m) * t + t * t * dots + t * dot[j]) % q
                wr, wi = self.root[0][e], self.root[1][e]
                x = x + (wr * re[j] - wi * im[j])
                y = y + (wr * im[j] + wi * re[j])
                j = back[j]
            yield x, y

    def weights(self, level, vector) -> np.ndarray:
        q, (re, im) = self.q, vector
        if q > 16 and any(level.x):
            # `_parts` for many outcomes at a time, with the same operations in the same order.
            back, dot, dots = self._walk(level.x, level.z)
            i, low = np.arange(len(re) // q, dtype=np.int64), q**level.at
            first, out, step = i // low * low * q + i % low, [], max(1, (1 << 14) // len(i))
            for m in range(0, q, step):
                minus = q - np.arange(m, min(q, m + step), dtype=np.int64)[:, None]
                j, x, y = first, np.zeros((len(minus), len(i))), np.zeros((len(minus), len(i)))
                for t in range(q):
                    e = (minus * t + (t * t * dots + t * dot[j]) % q) % q
                    wr, wi = self.root[0][e], self.root[1][e]
                    x += wr * re[j] - wi * im[j]
                    y += wr * im[j] + wi * re[j]
                    j = back[j]
                out += [_in_order(_by_four(v)) for v in x * x + y * y]
            return np.array(out)
        return np.array([_in_order(_by_four(x * x + y * y)) for x, y in self._parts(level, vector, range(self.q))])

    @staticmethod
    def norm(weight):
        return 1 / np.sqrt(weight)

    def close(self, level, vector, outcome: int, f: float):
        x, y = next(self._parts(level, vector, (outcome,)))
        return x * f, y * f


class _Turn:
    def __init__(self, x, z, grow: bool, angle: int):
        self.x, self.z, self.grow, self.angle = x, z, grow, angle


class _Level:
    """The rotations up to a MEASURE, their digits as rows over (1, coins, outcomes), and the MEASURE."""

    def __init__(self):
        self.turns, self.digits, self.rows = [], [], []

    def end(self, step):
        self.x, self.z = step.x, step.z
        by = step.x if any(step.x) else step.z
        self.at = max(i for i, v in enumerate(by) if v)
        return self


class Engine:
    """`sdim._native.MagicStateEngine` in NumPy, from a `sdim._magic_state.Plan`."""

    def __init__(self, plan, grid: int = _GRID, reference=()):
        self.plan, q, normal = plan, plan.q, plan.normal
        self.outputs = plan.outputs.copy()
        if len(reference):
            self.outputs[:, 0] = (self.outputs[:, 0] - np.asarray(reference)) % q
        self.grid = 1.5 * 2.0**(52 - grid) if grid else 0.0
        order = _ORDER.get(q)
        angles = np.rint(normal.phases * order).astype(np.int64) % order if order else normal.phases
        self.vectors = _Qubits(angles) if q == 2 else _Qudits(angles, q) if plan.num_outcomes else None
        self.levels, rows, level = [], [], _Level()
        for step in plan.steps:
            if isinstance(step, _state.Measure):
                self.levels.append(level.end(step))
                level = _Level()
                continue
            hit = bool(normal.axis_faults[step.index].any())
            level.turns.append(_Turn(step.x, step.z, step.grow, step.index))
            level.digits.append(step.digit)
            level.rows.append(len(rows) if hit else -1)
            if hit:
                rows.append(step.index)
        self.fault_rows = np.array(rows, dtype=np.int64)
        self.faults = np.vstack([normal.axis_faults[rows], normal.output_faults])

    def fault_columns(self) -> tuple:
        column, row = np.nonzero(self.faults.T)
        ptr = np.append(0, np.cumsum(np.bincount(column, minlength=self.faults.shape[1])))
        return len(self.faults), ptr.astype(np.int64), row.astype(np.int64), self.faults[row, column]

    def _settled(self, vector) -> tuple:
        re, im = vector
        size = re * re + im * im >= min(2.0**-20, 0.5 / len(re))
        j = int(np.argmax(size)) if size.any() else len(re) - 1
        h = np.sqrt(re[j] * re[j] + im[j] * im[j])
        c, s = re[j] / h, im[j] / h
        return tuple((v + self.grid) - self.grid for v in (re * c + im * s, im * c - re * s))

    def _start(self) -> tuple:
        re = np.zeros(self.vectors.length(0))
        re[0] = 1
        return self._settled((re, np.zeros(len(re))))

    def _node(self, level, state, digits) -> tuple:
        """(vector, thresholds, norms) of a state after the rotations of a level."""
        q, vectors = self.plan.q, self.vectors
        vector = vectors.rotate(state, level.turns, digits)
        w = vectors.weights(level, vector)
        w[w < _state._TINY * np.cumsum(w)[-1]] = 0
        last, run = int(np.flatnonzero(w)[-1]), np.cumsum(w)
        r = run[:-1] / run[-1]
        never = (np.arange(q - 1, dtype=np.int64) >= last) | (r >= 1)
        thresholds = np.where(never, 0.0, r * 2.0**64).astype(np.uint64)
        thresholds[never] = _NEVER
        norms = np.zeros(q)
        norms[w > 0] = vectors.norm(w[w > 0])
        return vector, thresholds, norms

    def _after(self, level, node, outcome: int) -> tuple:
        return self._settled(self.vectors.close(level, node[0], outcome, node[2][outcome]))

    def rows(self, after, first: int, last: int, faults, out, cache: int = 0, tight: bool = False, more=None):
        """
        Writes shots first .. last - 1 of the blocks whose generators start from `after`.

        All outputs go to `out`, or the first ones there and the others to `more`.
        """
        if more is not None:
            rows = np.empty((last - first, out.shape[1] + more.shape[1]), dtype=out.dtype)
            self.rows(after, first, last, faults, rows, cache, tight)
            out[:], more[:] = rows[:, :out.shape[1]], rows[:, out.shape[1]:]
            return
        size = self.vectors.length(self.plan.width) if self.levels else 1
        blocks = max(1, min(64, (1 << 20) // (_SHOTS * size)))
        for b in range(first // _SHOTS, -(-last // _SHOTS), blocks):
            lo, hi = max(first, b * _SHOTS), min(last, (b + blocks) * _SHOTS)
            chunk = slice(b, -(-hi // _SHOTS))
            coins, draws, digits = self._numbers(after[chunk], faults if faults is None or isinstance(faults, _PythonWalk)
                                                 else faults[chunk])
            for s in range(lo, hi, max(1, (1 << 20) // size)):
                e = min(hi, s + max(1, (1 << 20) // size))
                part = slice(s - b * _SHOTS, e - b * _SHOTS)
                out[s - first:e - first] = self._draw(coins[part], draws[part], digits[part])

    def _numbers(self, after, faults) -> tuple:
        """The coins, draws and digits of the faults of whole blocks, one row per shot."""
        if isinstance(faults, _PythonWalk):
            walk, states = faults, after
            after = np.empty((len(states), 4), dtype=np.uint64)
            shape = (4, np.uint64) if self.plan.q == 2 else (_SHOTS, np.uint32)
            faults = np.empty((len(states), len(self.faults), shape[0]), dtype=shape[1])
            walk.blocks(states, faults, after)
        q, L, C = self.plan.q, len(self.levels), self.plan.num_coins
        blocks, shots = len(after), len(after) * _SHOTS
        words = -(-4 * C // 8) * 8 if q == 2 else C * _SHOTS
        raw = _lanes(after, words + L * _SHOTS)
        if q == 2:
            coins = self._bits(raw[:, :4 * C].reshape(blocks, C, 4))
        else:
            v = raw[:, :words].reshape(blocks, C, _SHOTS).transpose(0, 2, 1).reshape(shots, C)
            low = (v & np.uint64(2**32 - 1)) * np.uint64(q) >> np.uint64(32)
            coins = (((v >> np.uint64(32)) * np.uint64(q) + low) >> np.uint64(32)).astype(np.int64)
        draws = raw[:, words:].reshape(blocks, L, _SHOTS).transpose(0, 2, 1).reshape(shots, L)
        if faults is None:
            digits = np.zeros((shots, len(self.faults)), dtype=np.int64)
        elif q == 2:
            digits = self._bits(faults)
        else:
            digits = np.asarray(faults).transpose(0, 2, 1).reshape(shots, -1).astype(np.int64)
        return coins, draws, digits

    @staticmethod
    def _bits(planes) -> np.ndarray:
        """Bit s of words (block, row, 0 .. 3) as the entry (256 block + s, row)."""
        planes = np.ascontiguousarray(planes)
        bits = np.unpackbits(planes.astype("<u8").view(np.uint8), axis=2, bitorder="little")
        return bits.transpose(0, 2, 1).reshape(len(planes) * _SHOTS, planes.shape[1]).astype(np.int64)

    def _value(self, row, symbols) -> np.ndarray:
        out = np.zeros(len(symbols), dtype=np.int64)
        for k in np.flatnonzero(row).tolist():
            out = (out + symbols[:, k] * int(row[k])) % self.plan.q
        return out

    def _draw(self, coins, draws, digits) -> np.ndarray:
        plan, q, shots = self.plan, self.plan.q, len(coins)
        one = 1 + plan.num_coins
        symbols = np.zeros((shots, one + plan.num_outcomes), dtype=np.int64)
        symbols[:, 0] = 1
        symbols[:, 1:one] = coins
        states, at = [self._start()] if self.levels else [], np.zeros(shots, dtype=np.int64)
        for at_level, level in enumerate(self.levels):
            keys = np.zeros((shots, 1 + len(level.turns)), dtype=np.int64)
            keys[:, 0] = at
            for k, (row, r) in enumerate(zip(level.digits, level.rows)):
                keys[:, 1 + k] = (self._value(row, symbols) + (digits[:, r] if r >= 0 else 0)) % q
            found, at = np.unique(keys, axis=0, return_inverse=True)
            at = at.reshape(-1)
            nodes = [self._node(level, states[key[0]], key[1:]) for key in found.tolist()]
            thresholds = np.array([n[1] for n in nodes])[at]
            u = draws[:, at_level, None]
            outcome = ((u >= thresholds) & (thresholds != _NEVER)).sum(axis=1)
            symbols[:, one + at_level] = outcome
            if at_level + 1 == len(self.levels):
                break
            found, at = np.unique(at * q + outcome, return_inverse=True)
            states, number, new = [], {}, []
            for c in found.tolist():
                state = self._after(level, nodes[c // q], c % q)
                key = state[0].tobytes() + state[1].tobytes()
                if key not in number:
                    number[key] = len(states)
                    states.append(state)
                new.append(number[key])
            at = np.array(new, dtype=np.int64)[at]
        rows = len(self.fault_rows)
        out = np.empty((shots, len(self.outputs)), dtype=np.uint8 if q == 2 else np.uint32)
        for j, row in enumerate(self.outputs):
            out[:, j] = (self._value(row, symbols) + digits[:, rows + j]) % q
        return out

    def law(self, digits, shifts) -> np.ndarray:
        """The law of the outputs for one set of faults, by a walk over all coins and outcomes."""
        plan, q = self.plan, self.plan.q
        out = np.zeros((q,) * len(self.outputs))
        reads = [plan.outputs, *(np.reshape(level.digits, (len(level.digits), plan.outputs.shape[1])) for level in self.levels)]
        used = [1 + c for c in range(plan.num_coins) if any(rows[:, 1 + c].any() for rows in reads)]
        one, start = 1 + plan.num_coins, self._start() if self.levels else None
        for values in np.ndindex(*(q,) * len(used)):
            symbols = np.zeros((1, one + plan.num_outcomes), dtype=np.int64)
            symbols[0, 0] = 1
            symbols[0, used] = values
            stack = [(0, start, symbols, 1.0 / q**len(used))]
            while stack:
                place, state, symbols, weight = stack.pop()
                if place == len(self.levels):
                    ends = [(int(self._value(row, symbols)[0]) + int(s)) % q for row, s in zip(self.outputs, shifts)]
                    out[tuple(ends)] += weight
                    continue
                level = self.levels[place]
                key = [(int(self._value(row, symbols)[0]) + (int(digits[r]) if r >= 0 else 0)) % q
                       for row, r in zip(level.digits, level.rows)]
                node = self._node(level, state, key)
                before = 0.0
                for m in range(q):
                    t = node[1][m] if m + 1 < q else _NEVER
                    upto = 1.0 if t == _NEVER else float(t) * 2.0**-64
                    if upto > before:
                        after = symbols.copy()
                        after[0, one + place] = m
                        stack.append((place + 1, self._after(level, node, m) if place + 1 < len(self.levels) else None, after,
                                      weight * (upto - before)))
                    before = upto
                    if t == _NEVER:
                        break
        return out.reshape(-1)


# ---------------------------------------------------------------------- set-up
class Prepared:
    """
    A circuit ready to be sampled.

    Attributes:
        engine: What draws the rows.
        width (int): The most open qudits.
        num_outcomes (int): The MEASUREs of a shot.
        setup: The `MagicStateSetup`, or the `Plan` without the extension.
        cost (int): About the ns of one shot, or a bound on them, see `_work`.
    """

    def __init__(self, engine, setup, cost: int):
        self.engine, self.setup, self.cost = engine, setup, cost
        self.width, self.num_outcomes = setup.width, setup.num_outcomes


def native_setup(native, sweep, faults=(), merge: int = 1, order: int = 1, limit: int = _LIMIT,
                 tables=None):
    """
    The `MagicStateSetup` of a circuit.

    Args:
        sweep (sdim.magic._Sweep): The circuit.
        faults: Unit faults as rows (after, qudit, x, z), after instruction `after`.
        merge (int): 0 leaves the rotations as they are, 1 is `simplify`, 2 is `simplify` for quiet faults.
        order (int): 1 searches the order, 0 takes that of the circuit, -1 makes no plan.
        limit (int): The most bytes for the vectors of one shot.
        tables: `_tables(sweep)`, if it is at hand.
    """
    rows = np.array(faults, dtype=np.int64).reshape(-1, 4)
    rows[:, 0] = np.searchsorted(sweep.instruction, rows[:, 0], side="right")
    ops, reads, signs, gates = _tables(sweep) if tables is None else tables
    return native.MagicStateSetup(sweep.dimension, sweep.num_qudits, ops, rows, reads, signs, gates, merge, order,
                                  limit / _BYTES)


def _tables(sweep) -> tuple:
    """The arrays of a circuit for `native_setup`."""
    def table(a):
        return np.ascontiguousarray(a, dtype=np.int64)

    reads = _state._output_rows(sweep)
    ptr = np.cumsum([0] + [len(r) for r in reads])
    flat = np.array([t for r in reads for t in r], dtype=np.int64).reshape(-1, 2)
    return (tuple(table(a) for a in (sweep.gid, sweep.qa, sweep.qb, sweep.mul_a, sweep.mul_inv)),
            (table(ptr), table(flat[:, 0]), table(flat[:, 1])), table(sweep.axis_sign), table(sweep.axis_instruction))


def clashing(sweep):
    """
    The noiseless normal form of a circuit if two of its rotations do not commute even after every merge, or else None.

    Rotations about one axis merge when no rotation between them fails to commute with it.  Any order of these merges
    ends with the same axes, and `simplify` makes them all, also across faults, and leaves out rotations that do
    nothing.  `sdim.magic` makes some of them.  So if two axes do not commute here, two of its axes don't either, and it
    refuses the circuit with one of the first two `CODES`.
    """
    native = _backend._native()
    if native is None or not hasattr(native, "MagicStateEngine"):
        return None
    tables = _tables(sweep)
    axes, angles, outputs, *_ = native_setup(native, sweep, (), 2, -1, tables=tables).normal()
    n, q = axes.shape[1] // 2, sweep.dimension
    product = _order._dot(axes[:, :n], axes[:, n:-1].T, q)
    return (tables, axes, angles, outputs) if (product != product.T).any() else None


# ---------------------------------------------------------------------- the values without noise
@functools.lru_cache(maxsize=8)
def _primes(n: int) -> tuple:
    """The four largest primes below 2**31 that are 1 mod n, and a root of unity of order n for each."""
    sieve = np.ones(46342, dtype=bool)  # up to the square root of 2**31
    sieve[:2] = False
    for d in range(2, 216):
        if sieve[d]:
            sieve[d * d::d] = False
    small, below = np.flatnonzero(sieve), {8: 4, 9: 3}.get(n, 1)
    primes, roots, p = [], [], (2**31 - 2) // n * n + 1
    while len(primes) < 4:
        if (p % small).all():
            root = next(r for r in (pow(g, (p - 1) // n, p) for g in range(2, p)) if pow(r, below, p) != 1)
            primes.append(p)
            roots.append(root)
        p -= n
    return np.array(primes, dtype=np.uint64), tuple(roots)


def _known(q: int, axes) -> list:
    """
    For every place t = 0 .. len(axes), what is known there and no longer after rotation t.

    The Zs of the first state fix it, and those that commute with rotations 0 .. t - 1 fix the state after these.  A
    group shrinks by at most one generator for each rotation.  Entry t holds the rows z (with the place of a 1 that no
    row of a later entry has) that join on the way back, so entries t .. len(axes) span the group before rotation t.
    """
    size = axes.shape[1] // 2
    group = np.eye(size, dtype=np.int64)
    lost: list = []
    for axis in axes:
        c = group @ axis[:size] % q
        out = np.flatnonzero(c)
        if not len(out):
            lost.append(None)
            continue
        k = out[-1]
        lost.append(group[k])
        group = np.delete((group - np.outer(c * pow(int(c[k]), -1, q) % q, group[k])) % q, k, axis=0)
    found, basis, pivots = [], [], []
    for rows in [list(group), *([] if v is None else [v] for v in reversed(lost))]:
        new = []
        for z in rows:
            for b, p in zip(basis, pivots):
                z = (z - b * z[p]) % q
            p = int(np.flatnonzero(z)[0])
            z = z * pow(int(z[p]), -1, q) % q
            basis.append(z)
            pivots.append(p)
            new.append((z, p))
        found.append(new)
    return found[::-1]


def _smaller(q: int, axes, outputs) -> tuple:
    """
    The axes and outputs on fewer qudits, with the same law of the outputs, and which outputs commute with what is cut.

    The Zs that commute with every axis fix the state after every rotation.  So each Pauli can be multiplied with them
    until its z vanishes at their pivots, and an x that commutes with them is known from its other entries.  An output
    that does not commute with one of them is random.
    """
    size = axes.shape[1] // 2
    reduced, kept = _order._reduce(np.unique(axes[:, :size], axis=0), q)
    free = np.setdiff1d(np.arange(size, dtype=np.int64), kept)
    kept = np.array(kept, dtype=np.int64)
    # For each free qudit c there is one such Z with a 1 at c, no other free qudit, and -reduced[:, c] at the kept ones.
    links = reduced[:, free]
    even = ~((outputs[:, free] - outputs[:, kept] @ links) % q).any(axis=1)

    def cut(rows):
        z = (rows[:, size + kept] + rows[:, size + free] @ links.T) % q
        return np.hstack([rows[:, kept], z, rows[:, -1:]])

    return cut(axes), cut(outputs), even


def _expected(q: int, axes, angles, outputs) -> list:
    """
    For each output of a normal form without faults its value if every shot has the same one, None if it varies, or
    -1 if the sum is too long.

    The outputs are taken back through the rotations as sums of Paulis.  The expectation of an output in the first
    state is w^m exactly when the value is always m.  On the way, a Pauli that does not commute with one that fixes the
    state there has expectation 0 and goes, and two that differ by one that fixes the state are equal.  So a sum has at
    most as many Paulis as the open qudits have there.

    The coefficients are integers with a root of unity of order 8, 9 or q, over a power of q, and they are kept modulo
    four fixed primes p = 1 mod that order, about 124 bits together.  A value that is always m gives w^m modulo every
    prime, so None proves that the output varies.  An output that varies could only pass for a fixed one if the
    difference vanished modulo all four primes.  That isn't proved to be impossible, but no rounding and no random
    number enters, so the answer is the same everywhere.

    The outputs that do not commute with up to 12 rotations go first and together, since they mostly meet the same
    ones, and then the others one by one, the easiest first.  An output is given up when the sums have more than
    `_TERMS` Paulis and its own is the longest, or after `_TERM_STEPS` steps for all outputs.
    """
    axes, outputs = np.asarray(axes, dtype=np.int64), np.asarray(outputs, dtype=np.int64)
    values: list = [-1] * len(outputs)
    if not len(outputs) or q * q > _TERM_STEPS:  # before anything of size q
        return values
    axes, outputs, even = _smaller(q, axes, outputs)
    size = outputs.shape[1] // 2
    met = np.count_nonzero((outputs[:, :size] @ axes[:, size:-1].T - outputs[:, size:-1] @ axes[:, :size].T) % q, axis=1)
    known, left = _known(q, axes), _TERM_STEPS
    order = np.argsort(met, kind="stable")
    order, random = order[even[order]], np.flatnonzero(~even).tolist()
    easy = int(np.count_nonzero(met[order] <= 12))
    for j in random:
        values[j] = None
    for batch in ([order[:easy]] if easy else []) + [order[k:k + 1] for k in range(easy, len(order))]:
        found, left = _sums(q, axes, angles, outputs[batch], known, left)
        for j, value in zip(batch.tolist(), found):
            values[j] = value
    return values


def _sums(q: int, axes, angles, outputs, known, steps: int) -> tuple:
    """`_expected` for some outputs, with the steps left before and after."""
    values: list = [-1] * len(outputs)
    size = outputs.shape[1] // 2
    n = _ORDER.get(q, q)
    primes, roots = _primes(n)
    power = np.array([[pow(r, k, int(p)) for p, r in zip(primes.tolist(), roots)] for k in range(n)], dtype=np.uint64)
    unit = 2 if q == 2 else n // q                 # of the exponent, for one unit of the phase of a Pauli
    phases, half = (4, 0) if q == 2 else (q, (q + 1) // 2)
    inverse = np.array([pow(q, -1, p) for p in primes.tolist()], dtype=np.uint64)

    each = max(1, int(62 / np.log2(q)))
    place = q**np.arange(each, dtype=np.int64)

    owner = np.arange(len(outputs), dtype=np.int64)
    rows = (outputs[:, :-1] % q).astype(np.int16 if q < 128 else np.int64)
    coefficients = power[outputs[:, -1] * unit % n]
    lost: set = set()

    def reduced(rows, generators):
        """The rows that commute with new generators, reduced by them, and which these are."""
        keep = np.arange(len(rows), dtype=np.int64)
        for z, p in generators:
            good = rows[:, :size] @ z % q == 0
            keep, rows = keep[good], rows[good]
            factor = rows[:, size + p]
            some = np.flatnonzero(factor)
            if len(some):
                rows[some, size:] = (rows[some, size:] - np.outer(factor[some], z)) % q
        return rows, keep

    def merged(owner, rows, coefficients):
        """The sum with equal Paulis of an output put together."""
        if len(rows) < 2:
            return owner, rows, coefficients
        used = np.flatnonzero(rows.any(axis=0))
        keys = [rows[:, w].astype(np.int64) @ place[:len(w)] for w in np.split(used, range(each, len(used), each))]
        order = np.lexsort([*keys, owner])
        change = np.ones(len(order), dtype=bool)
        change[1:] = np.diff(owner[order]) != 0
        for key in keys:
            change[1:] |= np.diff(key[order]) != 0
        first = np.flatnonzero(change)
        total = np.add.reduceat(coefficients[order], first, axis=0) % primes
        live = total.any(axis=1)
        chosen = order[first[live]]
        return owner[chosen], rows[chosen], total[live]

    rows, keep = reduced(rows, known[len(axes)])
    owner, coefficients = owner[keep], coefficients[keep]
    v = np.arange(q, dtype=np.int64)
    for t in range(len(axes) - 1, -1, -1):
        axis, row = axes[t], angles[t]
        ax, az, turn = axis[:size], axis[size:-1], int(axis[-1])
        # <axis, P> for every Pauli P of the sums.
        c = (rows[:, :size] @ az - rows[:, size:] @ ax) % q
        moved = np.flatnonzero(c)
        if len(moved):
            kinds = c[moved]
            some = np.unique(kinds)
            while (len(rows) + (q - 1) * len(moved)) > _TERMS:
                count = np.bincount(owner, minlength=len(values)) + (q - 1) * np.bincount(owner[moved], minlength=len(values))
                gone = int(count.argmax())
                lost.add(gone)
                left = owner != gone
                owner, rows, coefficients, c = owner[left], rows[left], coefficients[left], c[left]
                moved = np.flatnonzero(c)
                kinds = c[moved]
            steps -= len(rows) + q * (len(moved) + q * len(some))
            if steps < 0:
                lost.update(owner.tolist())
                # An output whose sum has no Pauli left varies, and that is known.
                break
        if len(moved):
            if q <= 3:
                e = np.array([int(x) for x in row])
            else:
                a, b, d = (int(x) for x in row)
                e = ((a * v + b) % q * v + d) % q * v % q
            # U^-1 P U = sum_j P A^j (1/q) sum_v z^(e_v - e_(v + c)) w^(-v j).
            kept = np.flatnonzero(c == 0)
            old, weight = rows[moved], coefficients[moved]
            owners, new_rows, new_weights = [owner[kept]], [rows[kept]], [coefficients[kept]]
            for j in range(q):
                factor = np.zeros((q, 4), dtype=np.uint64)
                for kind in some:
                    factor[kind] = (power[(e - e[(v + kind) % q] - n // q * v % n * j) % n].sum(axis=0) % primes * inverse
                                    % primes)
                if q == 2:
                    phase = j * (turn + 2 * (old[:, size:] @ ax))
                else:
                    # The Weyl form: W(P) W(A)^j = w^(<P, A> j / 2) W(P + j A), and <P, A> = -<A, P>.
                    phase = j * turn - kinds * j % q * half
                owners.append(owner[moved])
                new_rows.append(((old + j * axis[:-1]) % q).astype(rows.dtype))
                new_weights.append(weight * factor[kinds] % primes * power[phase % phases * unit % n] % primes)
            owner, rows, coefficients = np.concatenate(owners), np.vstack(new_rows), np.vstack(new_weights)
        if known[t]:
            rows, keep = reduced(rows, known[t])
            owner, coefficients = owner[keep], coefficients[keep]
        if len(moved) or known[t]:
            owner, rows, coefficients = merged(owner, rows, coefficients)
    else:
        # Here all Zs are known, so only the identity is left of each sum.
        for j in set(range(len(values))) - lost:
            total = coefficients[owner == j].sum(axis=0) % primes
            values[j] = next((m for m in range(q) if (power[m * (n // q)] == total).all()), None)
        return values, steps
    for j in set(range(len(values))) - lost:
        values[j] = None
    return values, 0


def _remembered(q: int, axes, angles, outputs) -> list:
    """`_expected`, which a second compile of the same circuit does not repeat."""
    if not len(outputs):
        return []
    arrays = [np.ascontiguousarray(a, dtype=np.int64) for a in (axes, angles, outputs)]
    key = hashlib.sha256(repr((q, _TERMS, _TERM_STEPS, *(a.shape for a in arrays))).encode())
    for a in arrays:
        key.update(a)
    key = key.digest()
    values = _SEEN.get(key)
    if values is None:
        values = _expected(q, *arrays)
        if len(_SEEN) >= 64:
            _SEEN.clear()
        _SEEN[key] = values
    return values


def _reference(q: int, axes, angles, outputs, draw, shots: int, strict: bool = False) -> tuple:
    """
    The values that a normal form without faults fixes, and 0 for the outputs that vary: (values, unsure, vary).

    Most outputs are products of Zs of the first state that commute with every rotation, or commute with all and are
    no such product.  Of the others, `draw(first, last)` gives noiseless shots and rules out nearly all that vary.
    `_expected` then decides.  An output too large for it counts as fixed when `shots` noiseless shots agree, which are
    256 or fewer if they are slow.  That proves nothing, and `unsure` has the places of these outputs.

    With `strict`, `vary` has the places of all outputs that vary.  Else an output with a shot at 0 is left at 0, since
    its value is 0 or it varies, and `vary` is empty.
    """
    n = axes.shape[1] // 2
    outputs = outputs.astype(np.int64, copy=False)
    moved = (_order._dot(outputs[:, :n], axes[:, n:-1].T, q) - _order._dot(outputs[:, n:-1], axes[:, :n].T, q)) % q
    moved = moved.any(axis=1)
    constant = outputs[:, -1] // 2 if q == 2 else outputs[:, -1]
    fixed = np.where(outputs[:, :n].any(axis=1) | moved, 0, constant)
    left, seen, first = np.flatnonzero(moved), None, 0
    vary = set(np.flatnonzero(outputs[:, :n].any(axis=1) & ~moved).tolist())
    # Slow shots wait until the sum has failed.
    for last in (2, 4, 8, 16, 32, 64) if shots >= 64 else ():
        if not len(left):
            break
        rows = draw(first, last)
        seen = rows[0] if seen is None else seen
        same = (rows[:, left] == seen[left]).all(axis=0)
        vary.update(left[~same].tolist())
        left, first = left[same & (strict | (seen[left] != 0))], last
    unsure = []
    for j, value in zip(left.tolist(), _remembered(q, axes, angles, outputs[left])):
        if value is None:
            vary.add(j)
        elif value < 0:
            unsure.append(j)
        else:
            fixed[j] = value
    if unsure and shots:
        rows = draw(first, shots)
        seen = rows[0] if seen is None else seen
        same = (rows == seen).all(axis=0)
        vary.update(j for j in unsure if not same[j])
        unsure = [j for j in unsure if same[j]]
        fixed[unsure] = seen[unsure]
    return fixed.tolist(), unsure, sorted(vary) if strict else []


def _work(q: int, width: int, steps) -> int:
    """
    About how many ns one shot takes on one thread, from the plan alone, so that it is the same on every machine.

    This counts the products of amplitudes.  At odd q a rotation or a MEASURE that is not diagonal takes q of them for
    each amplitude, and each kind of rotation q**2 once.  At q = 2 four products count as one.  A product then has a
    fixed price by q and width, measured on one machine: 1.7 ns at large q and more at small q, where the loops are
    short, and more again for vectors that leave the caches.
    """
    work, k = 0, 0
    for place, (rotate, x) in enumerate(steps()):
        if not place and q > 2:
            work = 2 * q * q
        if rotate:
            k = len(x)
        flips = q if q > 2 and any(x) else 1
        work += q**k * flips * (1 if rotate else 2)
        k -= not rotate
    if q == 2:
        price = 40 + 10 * max(0, width - 14) + 45 * max(0, width - 20)
        return work * price // 40
    price = 17 + 130 // q
    return work * price // (10 if q**width <= 1 << 20 else 7)


def prepare(circuit, faults=(), limit: int = _LIMIT, grid: int = _GRID, isa: str = "", reference: bool = False,
            sweep=None, work: int = _WORK, raw: int = 0,
            strict: bool = False, quiet=None) -> Prepared:
    """
    The plan and the engine of a circuit.

    With `reference` the set-up also finds the values that the circuit without faults fixes.  Most are read off.  For
    the others it draws up to 256 noiseless shots, as many as fit into about a quarter of a second by the count of
    `_work`, but at least two however long they take.  That can be a minute or more at large q.  It also spends up to
    about 0.1 seconds in `_expected`.  All limits are counts from the circuit, so every machine takes the same steps.

    Args:
        limit (int): The most bytes for the vectors of one shot.
        reference (bool or sequence): Whether the engine subtracts the values that the circuit without faults fixes, so
            that the outputs are shifts from them, as in every sampler of the package. A caller that knows these values
            gives them, without the last `raw` outputs.
        sweep (sdim.magic._Sweep, optional): The circuit, if it is at hand.
        work (int): The most time of one shot in ns, by the count of `_work`.
        raw (int): The last so many outputs keep their values with `reference`.
        strict (bool): Whether the other outputs have to be fixed without faults, with `reference`.
        quiet (tuple, optional): `clashing(sweep)`, if it is at hand.

    Raises:
        MagicCircuitError: STATE_TOO_LARGE when one shot needs more than `limit` bytes or `work` steps, and
            NONDETERMINISTIC_DETECTOR with `strict`.
    """
    circuit = one_added_up(circuit)
    from .magic import MagicCircuitError, _Sweep

    q, native = circuit.dimension, _backend._native()
    slow = native is None or not hasattr(native, "MagicStateEngine")
    if slow:
        normal, _ = _state.simplify(_state.normal_form(circuit, faults))
        setup = _state.make_plan(normal, 0, limit)
        rotations = len(normal.axes)

        def steps():
            return ((isinstance(s, _state.Rotate), s.x) for s in setup.steps)

        def build(fixed):
            return Engine(setup, grid, fixed)
    else:
        sweep = _Sweep(circuit) if sweep is None else sweep
        tables = _tables(sweep) if quiet is None else quiet[0]
        setup = native_setup(native, sweep, faults, 1, 1, limit, tables)
        if setup.refused_width >= 0:
            raise _state.too_large(setup.refused_gate, setup.refused_width, q, limit)
        rotations = setup.num_rotations

        def steps():
            return ((s[0], s[3]) for s in setup.steps())

        def build(fixed):
            return native.MagicStateEngine(setup, grid, isa, fixed)
    # First a bound that needs no look at the steps.
    cost = ((rotations + 2 * setup.num_outcomes) * q**setup.width * (q if q > 2 else 1) + 2 * q * q) * 10
    cost = cost if setup.width <= 14 and cost <= _DRAWS // _SHOTS else _work(q, setup.width, steps)
    if cost > work:
        raise MagicCircuitError(
            "STATE_TOO_LARGE", f"one shot of this circuit would take about {cost} ns with a state of {setup.width} open "
            f"qudits of dimension {q}, and the limit is {work}.")
    plain = build([])
    if reference is False:
        return Prepared(plain, setup, cost)
    if reference is not True:
        fixed = [int(v) % q for v in reference] + [0] * raw
        return Prepared(build(fixed) if any(fixed) else plain, setup, cost)

    # Without faults more T gates merge, and more outputs are fixed.
    if slow:
        form, _ = _state.simplify(_state.normal_form(circuit), True)
        turn = _ORDER.get(q)
        angles = np.rint(form.phases * turn).astype(np.int64) % turn if turn else form.phases
        axes, outputs = form.axes, form.outputs
    else:
        if quiet is None:
            # A circuit without faults has merged all of them already.
            quiet = tables, *(native_setup(native, sweep, (), 2, -1, tables=tables) if len(faults) else setup).normal()[:3]
        axes, angles, outputs = quiet[1:]

    def draw(first, last):
        rows = np.empty((last - first, len(outputs)), dtype=np.uint8 if q == 2 else np.uint32)
        plain.rows(np.array([[1, 2, 3, 4]], dtype=np.uint64), first, last, None, rows, *_room(q, setup.width, 1, 1, limit)[1:])
        return rows

    shots = max(2, min(_SHOTS, _DRAWS // max(cost, 1)))
    fixed, unsure, vary = _reference(q, axes, angles, outputs[:len(outputs) - raw], draw, shots, strict)
    fixed += [0] * raw

    def names(places):
        n_det = (_Sweep(circuit) if sweep is None else sweep).num_detectors
        return [f"D{j}" if j < n_det else f"L{j - n_det}" for j in places]

    def listed(places):
        return ", ".join(names(places[:20])) + (" ..." if len(places) > 20 else "")

    if vary:
        raise MagicCircuitError(
            "NONDETERMINISTIC_DETECTOR",
            f"These detectors / observables are random without noise: {listed(vary)}. Leave them out of "
            "the circuit. If you need their values, read their measurement records as decisions.", targets=tuple(names(vary)))
    if unsure:
        warnings.warn("The noiseless values of these detectors / observables are too costly to compute: "
                      f"{listed(unsure)}. They had one value in {shots} noiseless shots, and it is taken as "
                      "their reference. If one of them does vary without noise, its shifts are from that value.",
                      RuntimeWarning, stacklevel=3)
    return Prepared(build(fixed) if any(fixed) else plain, setup, cost)


# ---------------------------------------------------------------------- the sampler
def _room(q: int, width: int, blocks: int, threads: int, limit: int, clean: float = 1.0) -> tuple:
    """
    (threads, numbers that each thread keeps, whether these are few) within `limit` bytes.

    A thread that keeps states as they come holds up to 512 vectors of one level beyond what it keeps, and its arrays
    need up to 3 times their size while they grow.  A small state is made again about as fast as it is read from
    beyond the second level cache, so with up to 32 amplitudes such a thread keeps 4 MiB, and 64 MiB with more.

    With less memory for each thread it holds two vectors and at most the given numbers.  It then keeps only the states
    that several shots of a block need, and the shots of a block stay together until they differ.  With less than 3
    vectors for that, fewer threads can be faster.  A share `clean` of the shots has no fault.  These need about a tenth
    of the work when there is room, and the others all of it.  This decides, so it depends on no time.

    The rows are always the same.
    """
    amplitudes = max(q**width, 4)
    most = max(1, min(threads, blocks, limit // (_BYTES * amplitudes)))
    keep = limit // most // 24 - 1024 * amplitudes
    if keep >= 0:
        return most, min(keep, 1 << (19 if amplitudes <= 32 else 23)), False
    fewer = max(1, min(most, limit // (8 * 10 * amplitudes)))
    if fewer * 1.0 >= most * (1 - 0.9 * clean):
        most = fewer
    return most, max(0, limit // most // 8 - 4 * amplitudes), True


class _PythonWalk:
    """`sdim._native.FaultWalk` without the extension."""

    def __init__(self, gates, columns):
        self._gates, self._columns = gates, columns

    def blocks(self, states, out, after) -> None:
        from ._fault_block import python_block

        for b, state in enumerate(states):
            out[b], after[b] = python_block(self._gates, self._columns, state)


def _cause(failures):
    """
    The exception that ended a call, or None. The engine ends the other tasks with an error of its own, which a thread can
    note before the calling thread has noted what its signal handler raised.
    """
    return next((error for error in failures if type(error) is not RuntimeError or error.args != _INTERRUPTED),
                failures[0] if failures else None)


_INTERRUPTED = ("the call was interrupted",)      # what `Watch` of native/src/magic_state.cpp says


def _run(task, count: int, threads: int, stop=None, failures=None) -> None:
    """
    Calls task(i) for i in range(count) on up to `threads` threads, the calling one included.

    As `sdim.dem._run_tasks`, but a task can be long.  The calling thread waits in short steps, so it sees a signal at
    once.  After an exception it calls `stop`, which ends the tasks that run, and it waits for them.  A thread that
    has no memory even to note its exception leaves its task undone, and that is a MemoryError.

    Args:
        failures (list, optional): An empty list for the exceptions, for tests.
    """
    places, failures = deque(range(count)), [] if failures is None else failures  # popleft needs no lock
    done = bytearray(count)  # to set a byte needs no memory

    # Apart from `work`, whose `try` would not cover the jump back of the loop on Python 3.13.
    def tasks(ended):
        while not ended[0]:
            try:
                i = places.popleft()
            except IndexError:
                return
            task(i)
            done[i] = 1

    def work(ended):
        try:
            tasks(ended)
        except BaseException as error:
            try:
                failures.append(error)
            finally:
                ended[0] = 1

    run_on_threads(work, min(threads, count) - 1, failures, stop=stop, step=0.05)
    error = _cause(failures)
    if error is None and 0 in done:
        error = MemoryError("a thread of the state engine ended without memory")
        if stop is not None:
            stop()
    if error is not None:
        raise interrupt_behind(error) or error


# What it takes to start the threads of one call and each of them, in ns, and the longest work for threads of the
# extension. Python starts them for longer work, since it can leave them behind when a signal ends the call.
_TEAM_START, _TEAM_THREAD, _TEAM_MOST = 60_000, 25_000, 40_000_000
_TEAM_LEAST = 400_000           # shorter work ends about as soon on one thread
_TEAM_LOOK = 200_000            # the time of a first look at the pace, in ns by the count of `_work`


class _Pace:
    """
    How long the shots of a sampler take, and from that how many threads a call is worth.

    Shots that share states can take a thousandth of the time that the plan says, so this is measured, on the first
    shots and again in every call.  A thread that has not worked for the sampler makes the states for itself, and that
    counts against it until the calls so far would have saved as much with it.  No row depends on any of this.
    """

    def __init__(self, cost: int):
        self.shot = None            # ns, from the last calls
        self.spent, self.shots = 0, 0   # by one thread, over the first shots
        self.warm = 0               # so many threads have their states
        self.missed = 0.0           # ns that more threads would have saved in the calls so far, had they had their states
        self.steady = 0             # so many looks in a row were hardly faster than the one before
        self.look = max(1, min(_SHOTS, _TEAM_LOOK // cost))     # the shots of the next look, 0 when there were enough

    def add(self, shots: int, spent: int, team: int) -> None:
        # Shots get faster with the states that their thread has, so the best calls tell how long they will take.
        if self.shot is None or shots >= _SHOTS or self.look:
            self.shot = spent / shots if self.shot is None else min(1.1 * self.shot, spent / shots)
        if team == 1 and self.shots < 64 * _SHOTS:
            self.spent, self.shots = self.spent + spent, self.shots + shots
        self.warm = max(self.warm, team)

    def work(self, cost: int, shots: int) -> float:
        """About the time of so many shots in ns. Until the looks are done this is by the plan, whose `cost` can be high."""
        return shots * (cost if self.look or self.shot is None else self.shot)

    def team(self, shots: int, threads: int, fresh: bool = False) -> int:
        """
        The number of threads, up to `threads`, that end so many shots first, and 1 unless they save a third.

        With `fresh` the sampler has few states, so that a thread without any is hardly behind the others.
        """
        alone = self.shot * shots
        if alone < _TEAM_LEAST:
            return 1
        # What a thread meets first, and the rarer states.
        build = 0.0 if fresh else max(0.0, self.spent - self.shots * self.shot)

        def time(n, build):
            return (alone + max(0, n - max(1, self.warm)) * build) / n + _TEAM_START + _TEAM_THREAD * n

        best = min(range(1, threads + 1), key=lambda n: time(n, build))
        if best > 1 and time(best, build) < 0.67 * alone:
            return best
        best = min(range(1, threads + 1), key=lambda n: time(n, 0.0))
        later = time(best, 0.0)
        if best == 1 or later >= 0.67 * alone:
            return 1
        self.missed += alone - later
        if self.missed < time(best, build) - later:
            return 1
        self.missed = 0.0
        return best


# The samplers of this process. A child that is forked during a call finds its lock held by a thread that it lacks.
_samplers: weakref.WeakSet = weakref.WeakSet()


def _after_fork_in_child():
    for sampler in _samplers:
        sampler._lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def framed_rows(frame, rows, q: int) -> np.ndarray:
    """frame @ rows mod q, reduced after every product, so that no q below 2**31 overflows."""
    out = np.zeros((len(frame), rows.shape[1]), dtype=np.int64)
    for c, row in enumerate(rows):
        if row.any():
            out = (out + frame[:, c, None] * row) % q
    return out


class StateSampler:
    """
    Draws the detectors and observables of a circuit whose T gates need not commute.

    Blocks, seeds and returned values are those of `sdim.magic.MagicSampler`: a row depends on the circuit, the seed
    and the number of the shot, and the values are shifts from the values that the circuit without noise fixes.

    Args:
        circuit (Circuit): The noisy circuit.
        seed: Seed of the stream, as for `MagicSampler`.
        dtype: Integer dtype of the rows, or "auto".
        limit (int): The most bytes for state vectors, over all threads.
        decisions (list, optional): Expressions over the records with absolute places. `sample` then returns their
            values as a third array. They are the values themselves, and no shifts.
        strict (bool): Refuses a detector or observable that is random without noise, as the other samplers do. The
            engine draws its values from the right law, and without `strict` it returns them.

    Detectors judged from shots. When it costs too much to compute whether a detector is fixed, up to 256 noiseless
    shots decide, and a RuntimeWarning names the detector and the number of shots. One that is fixed always passes. One
    that is random can pass as fixed if all shots agree. It is then not refused, and its shifts are from that value,
    which a noiseless shot then misses with a small probability p. For a given p the chance of this is about
    (1 - p)**256, so 8% at p = 0.01, 0.6% at p = 0.02 and 2e-6 at p = 0.05. With fewer shots it is larger. Circuits
    whose shots are slow get as few as two, and then it is about (1 - p)**2.

    Raises:
        MagicCircuitError: STATE_TOO_LARGE when one shot needs too much memory or work, and
            NONDETERMINISTIC_DETECTOR with `strict`.
    """

    def __init__(self, circuit, seed=None, dtype=np.int64, limit: int = _LIMIT, decisions=None,
                 strict: bool = False, _sweep=None, _quiet=None, _reference=None, _ports=()):
        circuit = one_added_up(circuit)         # an instruction keeps its place
        from . import dem
        from .magic import _Sweep

        self.num_decisions = None if decisions is None else len(decisions)
        if decisions:
            from ._magic_decisions import _with_targets
            circuit = _with_targets(circuit, decisions)

        sweep, faults, self._walk = _Sweep(circuit) if _sweep is None else _sweep, (), None
        if len(sweep.noise):
            from . import _fault_block
            gates = _fault_block.fault_gates(circuit, sweep)
            # A gate can hold the same unit fault twice, and each has a column of its own.
            faults = np.stack([gates.instruction, gates.qudit, gates.kind == 0, gates.kind != 0], axis=1).astype(np.int64)
        count = len(faults)
        if len(_ports):
            # A frame gives the powers of an X on each of these places (instruction, qudit), and then of a Z.
            frame = [(at, qudit, 1 - kind, kind) for kind in (0, 1) for at, qudit in _ports]
            faults = np.concatenate([np.reshape(faults, (-1, 4)), frame]).astype(np.int64)
        self.dimension = q = circuit.dimension
        self._limit = limit
        prepared = prepare(circuit, faults, limit, reference=True if _reference is None else _reference, sweep=sweep, raw=len(decisions or ()),
                           strict=strict, quiet=_quiet)
        self._clean = 1.0           # about the share of the shots without a fault
        self._engine, self.width, self._cost = prepared.engine, prepared.width, max(1, prepared.cost)
        self._frame = None          # what each coordinate of a frame adds to the digits
        if len(faults):
            columns = self._engine.fault_columns()
            self._rows = columns[0]
            if len(_ports):
                self._rows, ptr, row, value = columns
                self._frame = np.zeros((len(faults) - count, self._rows), dtype=np.int64)
                self._frame[np.repeat(np.arange(len(self._frame)), np.diff(ptr[count:])), row[ptr[count]:]] = value[ptr[count]:]
                columns = (self._rows, ptr[:count + 1], row[:ptr[count]], value[:ptr[count]])
        if count:
            self._clean = float(np.prod(1 - np.minimum(np.asarray(gates.walk[1]), 1)))
            self._gates = gates.walk
            self._walk = self._walk_over(columns)
        self.num_detectors, self.num_observables = sweep.num_detectors, sweep.num_observables - len(decisions or ())
        self._stream = dem._BlockStream(np.random.SeedSequence(seed) if not isinstance(seed, np.random.SeedSequence)
                                        else seed)
        self._next = 0
        self._pace = _Pace(self._cost)
        self._write_as(dtype)
        self._block = None  # (number, state after the faults, faults) of the last block with shots left
        self._lock = threading.RLock()      # for `under_lock`
        _samplers.add(self)

    def _write_as(self, dtype) -> None:
        """Sets the dtype of the rows, and what follows from it."""
        from . import dem

        self.dtype = dem._sample_dtype(dtype, self.dimension)
        # The numbers that one thread keeps when a short call is one call of the extension, or None where it can't be.
        self._item = {"|u1": 1, "<u4": 4, "<i8": 8}.get(self.dtype.str)
        _, keep, tight = _room(self.dimension, self.width, 1, 1, self._limit, self._clean)
        self._short = (None if tight or isinstance(self._engine, Engine) or self._item is None or not self.num_detectors
                       or not self.num_observables + (self.num_decisions or 0) else keep)

    def _walk_over(self, columns):
        """The walk over the noise gates that writes the rows of a matrix over the unit faults."""
        from . import _fault_block

        if isinstance(self._engine, Engine):
            return _PythonWalk(self._gates, columns)
        return _backend._native().FaultWalk(self._gates, columns, _fault_block.skip_tables())

    def _drawn(self, states) -> tuple:
        """(states after the faults, faults) of whole blocks."""
        if self._walk is None:
            return states, None
        after = np.empty((len(states), 4), dtype=np.uint64)
        shape = (4, np.uint64) if self.dimension == 2 else (_SHOTS, np.uint32)
        faults = np.empty((len(states), self._rows, shape[0]), dtype=shape[1])
        self._walk.blocks(states, faults, after)
        return after, faults

    def _framed(self, faults, frame, first: int, blocks: int) -> np.ndarray:
        """The faults of whole blocks with the Pauli of each shot, the shots of `frame` starting at `first`."""
        q = self.dimension
        digits = np.zeros((blocks * _SHOTS, self._rows), dtype=np.int64)
        digits[first:first + len(frame)] = framed_rows(frame, self._frame, q)
        digits = digits.reshape(blocks, _SHOTS, self._rows).transpose(0, 2, 1)
        if q == 2:
            bits = np.packbits(np.ascontiguousarray(digits, dtype=np.uint8), axis=2, bitorder="little")
            words = bits.view("<u8").astype(np.uint64)
            return np.ascontiguousarray(words if faults is None else words ^ faults)
        return np.ascontiguousarray(digits if faults is None else (digits + faults) % q, dtype=np.uint32)

    def _whole(self, number: int) -> tuple:
        """(state after the faults, faults) of one block, kept from the last call when that ended inside it."""
        if self._block is not None and self._block[0] == number:
            return self._block[1:]
        states = np.ascontiguousarray(self._stream.states(number, 1))
        return self._drawn(states)

    def _draw_whole(self, low: int, start: int, end: int, threads: int, keep: int, tight: bool, detectors, observables,
                    frame) -> None:
        """
        Writes the shots start .. end - 1, counted from the first of block `low`, to the first rows of the two arrays.

        `frame` starts at block `low`, and `start` is 0 with it.
        """
        high = low - (-end // _SHOTS)
        states = np.ascontiguousarray(self._stream.states(low, high - low))
        engine, pace = self._engine, self._pace

        def draw(a, b, *team):
            at = a // _SHOTS
            after, faults = states[at:-(-b // _SHOTS)], self._walk
            if frame is not None:
                after, faults = self._drawn(after)
                faults = self._framed(faults, frame[a:b], a - at * _SHOTS, len(after))
            return engine.rows(after, a - at * _SHOTS, b - at * _SHOTS, faults, detectors[a - start:b - start], keep, tight,
                               observables[a - start:b - start], *team)

        # With a frame, whose digits are made in Python, no pace is taken, and the parts below keep the arrays small.
        done, paced = start, frame is None and not isinstance(engine, Engine)
        if threads > 1 and not tight and paced:
            fresh = False
            while pace.look and done < end and not fresh:
                # Three looks or more, until two in a row are not much faster than the one before. One can be so by chance.
                shots, before = min(pace.look, end - done), pace.shot
                spent = draw(done, done + shots)
                pace.add(shots, spent, 1)
                done += shots
                pace.steady = pace.steady + 1 if before is not None and pace.shot > 0.85 * before else 0
                pace.look = 0 if pace.steady == 2 else 2 * pace.look
                # The next look would be long enough for threads, and most of the states are still to come.
                fresh = pace.look > 0 and spent >= _TEAM_LEAST
            if done == end:
                return
            threads = pace.team(end - done, threads, fresh)
            # For a short qubit job, estimate the time on each worker.
            # One native call then lets the workers see their full share
            # of the cache work. Each checks for signals within 16 blocks.
            limit = _TEAM_MOST
            if self.dimension == 2 and end - done <= threads * 64 * _SHOTS:
                limit *= threads
            if threads == 1 or pace.shot * (end - done) <= limit:
                pace.add(end - done, draw(done, end, threads), threads)
                return
        if threads == 1 and end <= 64 * _SHOTS and not isinstance(engine, Engine):
            pace.add(end - start, draw(start, end), 1)      # which sees a signal itself
            return
        spent = []
        # Keep a worker's qubit blocks together up to the same 64-block
        # limit as a short call. It can then estimate the reuse of the
        # states it builds. The native loop polls even on cache hits.
        parts = threads if paced and self.dimension == 2 and not tight else 4 * threads
        size = max(1, min(64, -(-(high - low) // parts))) * _SHOTS
        cuts = [done, *range((done // size + 1) * size, end, size), end]

        def task(i):
            spent.append(draw(cuts[i], cuts[i + 1]))

        _run(task, len(cuts) - 1, threads, getattr(engine, "stop", None))
        if paced:
            pace.add(end - done, sum(spent), threads)

    def sample(self, shots: int, threads: int | None = None, _frame=None) -> tuple:
        """
        The next `shots` rows of the stream: (detectors, observables), and the decisions if there are any to give.

        `_frame` is int64[shots, 2 * ports] with entries mod q, or None.
        """
        from ._magic_sample import check_threads

        threads = check_threads(threads)
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        # A call of fewer shots than a block mostly reads on in the block that `_fill` has kept.
        if (_frame is None and self._short is not None and _SHOTS <= shots <= 64 * _SHOTS
                and (threads == 1 or threads is None and shots == _SHOTS or self._pace.work(self._cost, shots) < _TEAM_LEAST)):
            rows = alone_under_lock(self._lock, self._draw_short, shots)
            if rows is not None:
                return rows
        kind = np.uint8 if self.dimension == 2 else np.uint32
        detectors = np.empty((shots, self.num_detectors), dtype=kind)
        observables = np.empty((shots, self.num_observables + (self.num_decisions or 0)), dtype=kind)
        detectors, observables = alone_under_lock(self._lock, self._fill, detectors, observables, threads, _frame)
        if self.num_decisions is None:
            return detectors, observables
        return detectors, observables[:, :self.num_observables], observables[:, self.num_observables:]

    def _draw_short(self, shots: int) -> tuple | None:
        """`sample` on one thread in one call of the extension, or None for shots of more than 64 blocks."""
        block, inside = divmod(self._next, _SHOTS)
        if inside + shots > 64 * _SHOTS:
            return None
        start, gamma = self._stream._key
        detectors, observables, spent = self._engine.whole((start + (4 * block + 1) * gamma) % (1 << 64), gamma, inside, shots,
                                                           self._walk, self.num_detectors, self._item, self._short)
        self._pace.add(shots, spent, 1)
        # The last step, so a call that raised leaves the stream as it was.
        self._next, self._block = self._next + shots, None
        if self.num_decisions is None:
            return detectors, observables
        return detectors, observables[:, :self.num_observables], observables[:, self.num_observables:]

    def _fill(self, detectors, observables, threads: int | None, frame) -> tuple:
        """The two arrays with the next rows of the stream, in the dtype of the sampler. The caller holds the lock."""
        shots = len(detectors)
        first, last = self._next, self._next + shots
        low, high = first // _SHOTS, -(-last // _SHOTS)
        if shots:
            if threads is None:
                threads, least = 1, 1 if frame is None else 4
                # About the time without shared states. `_Pace.team` gives no threads for less than `_TEAM_LEAST`.
                if high - low > least and self._cost * shots >= _TEAM_LEAST:
                    from . import dem

                    threads = dem._thread_count()
            clean = self._clean if frame is None else self._clean * float((~frame.any(axis=1)).mean())
            threads, keep, tight = _room(self.dimension, self.width, high - low, threads, self._limit, clean)
            block = None

            def part(number):
                # The shots of a block that this call or the next one splits.
                kept = self._whole(number)
                lo, hi = max(first, number * _SHOTS), min(last, (number + 1) * _SHOTS)
                faults = kept[1]
                if frame is not None:
                    faults = self._framed(faults, frame[lo - first:hi - first], lo - number * _SHOTS, 1)
                self._engine.rows(kept[0], lo - number * _SHOTS, hi - number * _SHOTS, faults,
                                  detectors[lo - first:hi - first], keep, tight, observables[lo - first:hi - first])
                return (number, *kept)

            # One call of the extension draws a split block with the others, which can be on several threads.
            whole = frame is None and not tight and not isinstance(self._engine, Engine) and shots >= _SHOTS
            if whole:
                self._draw_whole(low, first - low * _SHOTS, last - low * _SHOTS, threads, keep, tight, detectors, observables,
                                 None)
                high = low
            elif first % _SHOTS:
                block = part(low)
                low += 1
            if not whole and last % _SHOTS and low < high:
                high -= 1
                block = part(high)
            if high > low:
                self._draw_whole(low, 0, (high - low) * _SHOTS, threads, keep, tight, detectors[low * _SHOTS - first:],
                                 observables[low * _SHOTS - first:], None if frame is None else frame[low * _SHOTS - first:])
        if detectors.dtype != self.dtype:
            detectors, observables = detectors.astype(self.dtype), observables.astype(self.dtype)
        if shots and tight and hasattr(self._engine, "trim"):
            self._engine.trim(1 << 23)
        if shots:
            # The last step, so a call that raised leaves the stream as it was.
            self._next, self._block = last, block if last % _SHOTS else None
        return detectors, observables
