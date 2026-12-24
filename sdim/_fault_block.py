"""
What `FaultWalk` of native/src/fault_block.hpp reads: the noise gates of a circuit and a matrix over its unit faults.

A unit fault is an X or a Z right after a noise gate, on one of the gate's qudits. The faults are read before any
question about the T gates, so this works for each circuit whose noise `sdim.magic` can read. Every noise gate is a
mechanism of its own. None is merged and none is left out, so the draws depend on the noise of the circuit alone.

`python_block` draws a block without the C++ extension, with the same bytes. It is slow, and it is the walk that the
tests compare the extension with.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _backend
from .dem import (_CODE_TABLE, _N1_TABLE, _N2_TABLE, _PROBE_COUNT, _PROBE_KIND_FLAT, _PROBE_QUDIT_FLAT,
                  _cached_log_keep)


@dataclass(frozen=True, eq=False)
class FaultGates:
    """
    The unit faults of a circuit and the argument `gates` of `FaultWalk`.

    Unit fault u is a Pauli X (kind 0) or Z (kind 1) on qudit[u], right after circuit.operations[instruction[u]].
    A gate with class keys can hold the same unit fault more than once, in one subgroup of its split after the other.
    """

    dimension: int
    instruction: np.ndarray
    qudit: np.ndarray
    kind: np.ndarray
    walk: tuple

    @property
    def num_unit_faults(self) -> int:
        """The number of unit faults, which is the number of columns of a matrix over them."""
        return len(self.kind)


def fault_gates(circuit, sweep=None) -> FaultGates:
    """
    Reads the noise gates of a circuit for `FaultWalk`.

    Args:
        circuit (Circuit): The circuit.
        sweep (sdim.magic._Sweep | None): Its sweep, when the caller has it.

    Raises:
        ValueError: As `sdim.magic.model` raises for the noise gates of the circuit.
    """
    from . import magic
    if sweep is None:
        sweep = magic._Sweep(circuit)
    d = int(circuit.dimension)
    native = _backend._native()
    if native is not None:
        rows = getattr(sweep, "noise_rows", None)
        if rows is None:
            rows = magic._read_noise_rows(circuit, sweep)
        made = native.fault_gates(rows[5], rows[2], rows[3], rows[7], rows[9],
                                  np.asarray(sweep.noise, dtype=np.int64).reshape(-1, 3), d, _PROBE_COUNT,
                                  _PROBE_QUDIT_FLAT, _PROBE_KIND_FLAT, _N1_TABLE, _N2_TABLE, _cached_log_keep)
        if made is not None:
            walk, instruction, qudit, kind = made
            return FaultGates(d, instruction, qudit, kind, walk)
    noise = magic._read_noise(circuit, sweep)
    p = np.array(noise.pi, dtype=np.float64).reshape(-1)
    if np.isnan(p).any():
        raise ValueError("the probability of a noise gate is NaN")
    # Gates with probabilities within a factor 9/8 share a geometric walk, as in sdim.dem._sample_plan.
    live = np.flatnonzero((p > 0.0) & (p < 1.0))
    keys = p[live].view(np.int64) >> 49
    by_key = np.argsort(keys, kind="stable")
    live, keys = live[by_key], keys[by_key]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]]) if len(live) else np.zeros(0, dtype=np.int64)
    pmax = np.maximum.reduceat(p[live], starts) if len(live) else np.zeros(0)
    log_keep = np.array([_cached_log_keep(x) for x in pmax.tolist()], dtype=np.float64)
    order = np.concatenate((live, np.flatnonzero(p >= 1.0)))

    index = np.full(len(p), -1, dtype=np.int64)
    shape, keep, alias, coefficient = [], [], [], []
    number: dict = {}
    for i in order[_CODE_TABLE[noise.code_arr[order]]].tolist():
        table = noise.tables[i]
        if id(table) not in number:
            number[id(table)] = len(number)
            table.check(d)
            slots = table.alias_table()
            shape.append((table.num_alternatives, table.num_coords))
            keep.append(slots[0])
            alias.append(slots[1])
            coefficient.append(table.coefficients.reshape(-1))
        index[i] = number[id(table)]

    def joined(parts, dtype):
        return np.concatenate([np.zeros(0, dtype=dtype)] + parts).astype(dtype)

    walk = (d, p[order], noise.probe_start[order], np.diff(noise.probe_start)[order], index[order],
            np.append(starts, len(live))[1:].astype(np.int64), log_keep,
            np.array(shape, dtype=np.int64).reshape(-1), joined(keep, np.uint64), joined(alias, np.int64),
            joined(coefficient, np.int64))
    return FaultGates(d, noise.instruction[noise.probe_gate], noise.probe_qudit, noise.probe_kind, walk)


def matrix_columns(matrix, d: int) -> tuple:
    """The argument `columns` of `FaultWalk` for a dense matrix of integers, one row per output and one column per unit fault."""
    matrix = np.asarray(matrix, dtype=np.int64) % d
    column, row = np.nonzero(matrix.T)
    ptr = np.zeros(matrix.shape[1] + 1, dtype=np.int64)
    np.cumsum(np.bincount(column, minlength=matrix.shape[1]), out=ptr[1:])
    return matrix.shape[0], ptr, row.astype(np.int64), np.ascontiguousarray(matrix[row, column])


def skip_tables() -> tuple:
    """The argument `logs` of `FaultWalk`."""
    from . import _geometric
    from .dem_fast import _INV_C, _LN2, _LN_C
    return (_LN_C, _geometric._LN_C_LO, _INV_C, _geometric._INV_K_HI, _geometric._INV_K_LO, float(_LN2),
            float(_geometric._LN2_LO))


_WORD = (1 << 64) - 1


class _Stream:
    """xoshiro256** from the four words of its state, in Python integers."""

    def __init__(self, state):
        self.state = [int(x) for x in state]

    def __call__(self) -> int:
        s = self.state
        x = s[1] * 5 & _WORD
        out = ((x << 7 | x >> 57) & _WORD) * 9 & _WORD
        t = s[1] << 17 & _WORD
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = (s[3] << 45 | s[3] >> 19) & _WORD
        return out

    def halves(self):
        """The upper and then the lower 32 bits of each draw."""
        while True:
            r = self()
            yield r >> 32
            yield r & 0xFFFFFFFF

    def uppers(self):
        """The upper 32 bits of each draw."""
        while True:
            yield self() >> 32


def _below(n: int, words) -> int:
    """A uniform number below n from 32-bit words, by Lemire's method."""
    while True:
        prod = next(words) * n
        if prod & 0xFFFFFFFF >= (1 << 32) % n:
            return prod >> 32


def _skip_draw(r: int, log_keep: float, limit: int) -> int:
    """The gates that a bin passes over after the draw r, or `limit` when there are no more than that."""
    from ._geometric import _skip
    t = r >> 11
    n = 2 * t + 1 if t < 1 << 52 else 2 * (t + (t & 1))
    return int(min(_skip(np.uint64(n), log_keep, limit), limit))


def python_block(walk: tuple, columns: tuple, state) -> tuple:
    """
    One block of 256 shots, as `FaultWalk.block` of native/src/fault_block.hpp draws it.

    Args:
        walk (tuple): `FaultGates.walk`.
        columns (tuple): The matrix, as `matrix_columns` gives it.
        state: The four words of the generator at the start of the block.

    Returns:
        tuple: (rows, after). At q = 2 rows is a (rows, 4) uint64 array with shot s at bit s & 63 of word s >> 6,
            and at the other q a (rows, 256) uint32 array. `after` holds the generator past the last draw, as uint64.
    """
    d, p, first, count, index, ends, log_keep, shape, keep, alias, coefficient = walk
    num_rows, ptr, row, value = columns
    stream = _Stream(state)
    fault = np.zeros((len(ptr) - 1, 256), dtype=np.int64)
    shape = shape.reshape(-1, 2)
    slots = np.concatenate(([0], np.cumsum(shape[:, 0])))
    offsets = np.concatenate(([0], np.cumsum(shape[:, 0] * shape[:, 1])))

    def fire(i, s, free):
        a, k, t = int(first[i]), int(count[i]), int(index[i])
        if t >= 0:
            n = int(shape[t, 0])
            pick = 0
            if n > 1:
                pick = _below(n, stream.uppers())
                if stream() >= int(keep[slots[t] + pick]):
                    pick = int(alias[slots[t] + pick])
            fault[a:a + k, s] += coefficient[offsets[t] + pick * k:offsets[t] + (pick + 1) * k]
        elif d == 2:
            fault[a:a + k, s] += [free >> j & 1 for j in range(k)]
        else:
            words = stream.halves()
            fault[a:a + k, s] += [_below(d, words) for _ in range(k)]

    # The gates that act in every shot. At q = 2 a word holds the coins of 64 shots.
    for i in range(int(ends[-1]) if len(ends) else 0, len(p)):
        if d == 2 and index[i] < 0:
            for u in range(int(first[i]), int(first[i] + count[i])):
                words = np.array([stream() for _ in range(4)], dtype=np.uint64)
                fault[u] = (words[:, None] >> np.arange(64, dtype=np.uint64) & np.uint64(1)).reshape(-1)
        else:
            for s in range(256):
                fire(i, s, 0)
    start = 0
    for end, lk in zip(ends.tolist(), log_keep.tolist()):
        size, pmax = end - start, float(p[start:end].max())
        total = 256 * size
        pos = _skip_draw(stream(), lk, total)
        while pos < total:
            s, i = pos // size, start + pos % size
            fires = p[i] >= pmax or ((stream() >> 11) + 0.5) * (1.0 / 9007199254740992.0) * pmax < p[i]
            r = stream()
            pos += 1 + _skip_draw(r, lk, total - 1 - pos)
            if fires:
                fire(i, s, r)
        start = end

    fault %= d
    out = np.zeros((num_rows, 256), dtype=np.int64)
    for u in range(len(ptr) - 1):
        a, b = ptr[u], ptr[u + 1]
        # A column can hold a row more than once.
        np.add.at(out, row[a:b], value[a:b, None] * fault[u] % d)
        out[row[a:b]] %= d
    after = np.array(stream.state, dtype=np.uint64)
    if d != 2:
        return out.astype(np.uint32), after
    bits = out.reshape(num_rows, 4, 64).astype(np.uint64) << np.arange(64, dtype=np.uint64)
    return np.bitwise_or.reduce(bits, axis=2), after
