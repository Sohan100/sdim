"""
Relations between the measurement records at composite q, by the rules of `docs/design/measurement-records.md`.

Each prime power Q of q has a search of its own, on the gates mod Q. Its relation for a record m_j reads
t m_j + sum_k b_k m_k = c mod Q, where t divides Q and is as small as it can be. The Chinese remainder theorem makes one relation
mod q out of those for the same record, and its factor T of m_j is the product of the t. The other terms and the constant add up
to a multiple of T in every shot. Given the noise and the earlier records, m_j is uniform on T values with the distance q / T.
So T = 1 is a fixed record and T = q a random one.
"""

from __future__ import annotations

import numpy as np

from ._circuit_object import circuit_core
from ._prime_powers import prime_powers


def join(q: int, records: int, parts: list) -> tuple:
    """
    The relations mod q, as columns (ends, records, factors) with the factor T of the leading record last.

    Args:
        q (int): The dimension.
        records (int): The number of records.
        parts (list): (Q, ends, records, factors) for each prime power Q of q, with factors mod Q.
    """
    # The factor of each leading record, for each part. A record without a relation has Q.
    leads = []
    for size, ends, rows, coefs in parts:
        lead = np.full(records, size, dtype=np.int64)
        lead[rows[ends[1:] - 1]] = coefs[ends[1:] - 1]
        leads.append(lead)
    total = np.ones(records, dtype=np.int64)
    for lead in leads:
        total *= lead
    owners, terms, values = [], [], []
    for (size, ends, rows, coefs), lead in zip(parts, leads):
        owner = np.repeat(rows[ends[1:] - 1], np.diff(ends))
        kept = total[owner] < q
        owner, rows, coefs = owner[kept], rows[kept], coefs[kept]
        # 1 mod this part and 0 mod the others.
        rest = q // size
        unit = rest * pow(rest, -1, size) if rest > 1 else 1
        owners.append(owner)
        terms.append(rows)
        values.append(total[owner] // lead[owner] % size * coefs % size * unit % q)
    owner, rows, values = map(np.concatenate, (owners, terms, values))
    order = np.lexsort((rows, owner))
    owner, rows, values = owner[order], rows[order], values[order]
    first = np.flatnonzero(np.r_[True, (owner[1:] != owner[:-1]) | (rows[1:] != rows[:-1])][:len(owner)])
    if len(first):
        # At most one value for each of the at most nine parts, each below 2**31.
        owner, rows, values = owner[first], rows[first], np.add.reduceat(values, first) % q
    kept = values != 0
    owner, rows, values = owner[kept], rows[kept], values[kept]
    counts = np.bincount(owner, minlength=records)
    return np.r_[0, np.cumsum(counts[counts > 0])].astype(np.int64), rows, values


def relations_of(q: int, gates, factors, most: int, search) -> tuple | None:
    """
    The relations mod q, or None if there are more than `most` terms. search(p, e, gates, factors, most) gives the columns for a prime
    power p**e, or None.
    """
    parts = []
    for p, e in prime_powers(q):
        found = search(p, e, gates, factors % p ** e, most)
        if found is None:
            return None
        parts.append((p ** e, *found[:3]))
    codes = gates[::3]
    made = join(q, int(np.count_nonzero((codes >= 14) & (codes <= 16))), parts)
    return made if len(made[1]) <= most else None


def constants_of(circuits: list, initial, n: int, q: int, relations: tuple, records: int) -> np.ndarray:
    """
    The constants of the relations, from one shot without noise. `records` is the number of records that the relations were
    made for. The program has n qudits, which can be more than the circuits have. A signal handler can add gates before the shot. The records before them are the same, since the shot draws nothing.
    """
    from ._measurement_records import _shot

    found = None
    if any(circuit.num_qudits != n for circuit in circuits):
        if initial is None:
            from .tableau.tableau_composite import WeylTableau

            initial = WeylTableau(n, q)      # the qudit -1 of a circuit is the last one of the tableau
    elif initial is None:
        circuit = circuits[0]
        for more in circuits[1:]:
            circuit = circuit + more
        found = circuit_core().composite_reference(circuit)
    if found is None:
        values, fixed = _shot(circuits, initial, records)
    else:
        values, fixed = (part[:records] for part in found.arrays()[1:])
    ends, rows, coefs = relations
    lead = np.full(len(values), q, dtype=np.int64)
    lead[rows[ends[1:] - 1]] = coefs[ends[1:] - 1]
    if len(ends) == 1:
        constants = np.empty(0, dtype=np.int64)
    else:
        constants = np.add.reduceat(coefs * (values[rows] % q) % q, ends[:-1]) % q
    if not np.array_equal(lead == 1, fixed.astype(bool)):
        raise RuntimeError("the relations between the records are not those of the tableau")
    return constants
