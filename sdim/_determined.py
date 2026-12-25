"""
How many measurements of a Clifford circuit are determined.

A combination sum c_r rec_r mod q of the records is fixed by the circuit when its detecting region
commutes with every measurement, every reset and the start.  Each of those gives one linear
condition on c, so the number of determined records is the number of records minus the rank of the
conditions.
"""

from __future__ import annotations

import numpy as np

from ._lazy_jit import _kernel
from ._primes import isprime
from ._program_arrays import program_arrays
from ._regions import _merge
from .circuit import Circuit
from ._signals import whole_tuple

__all__ = ["count_determined_measurements"]


@_kernel
def _take(pool, offset, length, k, part, event, out, count):
    """
    Zeroes column `part` of qudit k, writing (event, record, value) for each entry that was not
    zero.  Returns the rows and their number.
    """
    n = 0
    for i in range(offset[k], offset[k] + length[k]):
        if pool[i, part] != 0:
            if count == out.shape[0]:
                grown = np.empty((2 * count, 3), np.int64)
                grown[:count] = out
                out = grown
            out[count, 0], out[count, 1], out[count, 2] = event, pool[i, 0], pool[i, part]
            count += 1
            pool[i, part] = 0
        if pool[i, 1] != 0 or pool[i, 2] != 0:
            pool[offset[k] + n] = pool[i]
            n += 1
    length[k] = n
    return out, count


@_kernel
def _conditions(q, n, gate, qa, qb, scalar, records, zero_start):
    """The (event, record, value) rows of the conditions, and their number."""
    pool = np.empty((max(64, 4 * n), 3), np.int64)
    offset = np.arange(n) * 4
    capacity = np.full(n, 4)
    length = np.zeros(n, np.int64)
    used = 4 * n
    scratch = np.empty((2 * records + 1, 3), np.int64)
    source = np.empty((1, 3), np.int64)
    out = np.empty((1024, 3), np.int64)
    count, event, record = 0, 0, records
    for i in range(gate.shape[0] - 1, -1, -1):
        g, a, b = gate[i], qa[i], qb[i]
        if g == 5 or g == 6 or g == 7 or g == 8 or g == 22:
            c, inverse = scalar[i], 0
            if g == 22:
                u, r, x0, x1 = q, c, 0, 1
                while r:
                    quotient = u // r
                    u, r = r, u - quotient * r
                    x0, x1 = x1, x0 - quotient * x1
                inverse = x0 % q
            for e in range(offset[a], offset[a] + length[a]):
                x, z = pool[e, 1], pool[e, 2]
                if g == 5:
                    pool[e, 1], pool[e, 2] = z, -x % q
                elif g == 6:
                    pool[e, 1], pool[e, 2] = -z % q, x
                elif g == 7:
                    pool[e, 2] = (z - x) % q
                elif g == 8:
                    pool[e, 2] = (z + x) % q
                else:
                    pool[e, 1], pool[e, 2] = x * inverse % q, z * c % q
        elif g == 14 or g == 15 or g == 16:
            out, count = _take(pool, offset, length, a, 2 if g == 15 else 1, event, out, count)
            event += 1
            if g == 16:
                length[a] = 0
            else:
                record -= 1
                source[0, 0], source[0, 1], source[0, 2] = record, 0, 1
                pool, used = _merge(q, pool, used, offset, length, capacity, a, 1 if g == 15 else 2,
                                    source, 2, -1 if g == 15 else 1, scratch)
        elif g == 9 or g == 10:
            sign = 1 if g == 9 else -1
            here = pool[offset[a]:offset[a] + length[a]]
            pool, used = _merge(q, pool, used, offset, length, capacity, b, 1, here, 1, -sign, scratch)
            here = pool[offset[b]:offset[b] + length[b]]
            pool, used = _merge(q, pool, used, offset, length, capacity, a, 2, here, 2, sign, scratch)
        elif g == 11 or g == 12:
            sign = 1 if g == 11 else -1
            here = pool[offset[b]:offset[b] + length[b]]
            pool, used = _merge(q, pool, used, offset, length, capacity, a, 2, here, 1, -sign, scratch)
            here = pool[offset[a]:offset[a] + length[a]]
            pool, used = _merge(q, pool, used, offset, length, capacity, b, 2, here, 1, -sign, scratch)
        elif g == 13:
            offset[a], offset[b] = offset[b], offset[a]
            length[a], length[b] = length[b], length[a]
            capacity[a], capacity[b] = capacity[b], capacity[a]
    for k in range(n):
        # |0> fixes Z; an unknown start fixes nothing, so there the Z part must vanish too.
        out, count = _take(pool, offset, length, k, 1, event, out, count)
        event += 1
        if not zero_start:
            out, count = _take(pool, offset, length, k, 2, event, out, count)
            event += 1
    return out, count


def _rank(q: int, rows: np.ndarray) -> int:
    """The rank over Z_q of the sparse matrix with entries (row, column, value), rows together."""
    if not len(rows):
        return 0
    starts = np.flatnonzero(np.diff(rows[:, 0])) + 1
    columns = rows[:, 1].tolist()
    bounds = [0, *starts.tolist(), len(rows)]
    pivots: dict = {}
    if q == 2:
        for lo, hi in zip(bounds, bounds[1:]):
            row = 0
            for column in columns[lo:hi]:
                row ^= 1 << column
            while row:
                top = row.bit_length() - 1
                other = pivots.get(top)
                if other is None:
                    pivots[top] = row
                    break
                row ^= other
        return len(pivots)
    values = rows[:, 2].tolist()
    for lo, hi in zip(bounds, bounds[1:]):
        row = dict(zip(columns[lo:hi], values[lo:hi]))
        while row:
            top = max(row)
            other = pivots.get(top)
            if other is None:
                scale = pow(row[top], -1, q)
                pivots[top] = {column: value * scale % q for column, value in row.items()}
                break
            factor = row[top]
            for column, value in other.items():
                left = (row.get(column, 0) - factor * value) % q
                if left:
                    row[column] = left
                else:
                    del row[column]
    return len(pivots)


def count_determined_measurements(circuit: Circuit, *, unknown_input: bool = False) -> int:
    """
    The number of independent determined combinations of the measurement records.

    This is the number of measurements whose result is fixed once the earlier ones are known, when
    every qudit starts in |0>, or nothing is known of the start with `unknown_input`.  At q = 2 it
    is `stim.Circuit.count_determined_measurements`, except that a result fixed by the outcome a
    RESET throws away does not count here, since no record holds that outcome.

    Args:
        circuit (Circuit): A Clifford circuit of prime dimension.  Noise is ignored.
        unknown_input (bool): Assume nothing about the start instead of |0> on every qudit.

    Returns:
        int: Between 0 and the number of M and M_X.

    Raises:
        ValueError: For a gate that is not Clifford, or a composite dimension.
    """
    q = int(circuit.dimension)
    if not isprime(q):
        raise ValueError(f"counting determined measurements needs a prime dimension, not {q}")
    gate, qa, qb, scalar = program_arrays(circuit, "count_determined_measurements")
    records = int(np.count_nonzero((gate == 14) | (gate == 15)))
    out, count = whole_tuple(_conditions(q, circuit.num_qudits, gate, qa, qb, scalar, records, not unknown_input))
    return records - _rank(q, out[:count])
