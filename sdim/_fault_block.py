"""
What `FaultWalk` of native/src/fault_block.hpp reads: the noise gates of a circuit and a matrix over its unit faults.

A unit fault is an X or a Z right after a noise gate, on one of the gate's qudits. The faults are read before any
question about the T gates, so this works for each circuit whose noise `sdim.magic` can read. Every noise gate is a
mechanism of its own. None is merged and none is left out, so the draws depend on the noise of the circuit alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dem import _CODE_TABLE, _cached_log_keep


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
    noise = magic._read_noise(circuit, magic._Sweep(circuit) if sweep is None else sweep)
    d = int(circuit.dimension)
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
