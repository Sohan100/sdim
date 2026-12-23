"""
Shots of all records of a noiseless circuit of prime dimension q from one run with symbols, in the form that
Program.sample_measurements returns them.  sample_measurements(program, ...) keeps the run with the
program.  Its shots are those of sdim._measurement_records, which finds relations between the records instead.
At odd q method="phase_space" is faster for many shots of a prepared circuit.
"""

from __future__ import annotations

import operator
import random

import numpy as np

from ._frame_forward import _draw_seed
from ._primes import isprime
from ._sampling import _check_bit_packed, _sample_dtype
from ._symbol_run import SymbolRun, TooManyTerms, circuit_arrays
from .program import _check_simulation, _circuit_locks, _open_store
from .tableau.tableau_prime import ExtendedTableau, PendingIdentity

# Where another sampler takes over.  A term takes 12 bytes, so the forms take 192 MiB at most.  The run itself keeps up
# to one number for each qudit and record.
MOST_TERMS = 2 ** 24
MOST_WORK = 2 ** 28         # bytes

_CLIFFORD = frozenset((*range(17), 19, 20, 21, 22))       # gate ids without noise, T gates and feedback


def forms_for(circuit) -> SymbolRun | None:
    """The run to sample from, to be kept for later calls, or None if the forms do not serve this circuit."""
    if not isprime(circuit.dimension) or not _CLIFFORD.issuperset({op.gate_id for op in circuit.operations}):
        return None
    return SymbolRun(circuit)


def sample_records(run: SymbolRun, shots: int, seed: int, *, first: int = 0, dtype=np.int64,
                   bit_packed: bool = False) -> np.ndarray:
    """
    The array of Program.sample_measurements, with a column for each M, M_X and RESET.

    Same law, other values under the same seeds.  Shot s depends on the seed and s only, so that chunks can be
    drawn apart with `first`.

    Args:
        run (SymbolRun): From forms_for.
        shots, seed, first, bit_packed: As in SymbolRun.sample.
        dtype ("auto" or an integer dtype): Of the values, "auto" is the smallest of uint8,
            uint16 and uint32 that holds q - 1.
    """
    values = run.sample(shots, seed, first=first, bit_packed=bit_packed)
    return values if bit_packed or dtype == "auto" else values.astype(np.dtype(dtype), copy=False)


def _program_arrays(program, n, q):
    """The arrays of circuit_arrays for all circuits of a program one after the other, or None if one does not fit."""
    parts = []
    for circuit in program.circuits:
        if circuit.num_qudits != n or circuit.dimension != q:
            return None
        try:
            parts.append(circuit_arrays(circuit))
        except ValueError:      # noise or a gate that is not Clifford
            return None
        if (parts[-1][1] == 33).any():      # a Program refuses FEEDBACK with its own message
            return None
    if len(parts) == 1:
        return parts[0]
    before = np.cumsum([0] + [len(part[2]) for part in parts[:-1]])
    parts = [(part[0] + shift, *part[1:]) for part, shift in zip(parts, before)]
    return tuple(np.concatenate(columns) for columns in zip(*parts))


def _starts_at_zero(program) -> bool:
    initial = program._shot_initial()
    if type(initial) is PendingIdentity:
        return True
    return type(initial) is ExtendedTableau and not (initial.x_block % initial.dimension).any() \
        and not (initial.phase_vector % (4 if initial.dimension == 2 else initial.dimension)).any()


def program_forms(program) -> SymbolRun | None:
    """
    The run of a program, from its last call if the gates are the same, or None if the forms do not serve it: they
    take a prime q, noiseless Clifford circuits and the start |0...0>.  It is also None if the forms or the run could
    take more memory than MOST_TERMS and MOST_WORK allow.
    """
    n, q = program._tableau_size()
    if q >= 2 ** 31 or not isprime(q) or not program.circuits or not _starts_at_zero(program):
        return None
    kept, stores = program.__dict__.get("_forms"), None
    if all(circuit.num_qudits == n and circuit.dimension == q for circuit in program.circuits):
        # An open store only grows, so the same one of the same length has the same gates.
        stores = [_open_store(circuit) for circuit in program.circuits]
        stores = None if None in stores else [(store, store.count()) for store in stores]
    if kept is not None and kept[0] == (n, q) and stores is not None and kept[3] is not None \
            and len(stores) == len(kept[3]) and all(a is b and k == m for (a, k), (b, m) in zip(stores, kept[3])):
        return kept[2]
    arrays = _program_arrays(program, n, q)
    if arrays is None:
        return None
    if kept is not None and kept[0] == (n, q) and all(map(np.array_equal, kept[1], arrays)):
        return kept[2]
    _check_simulation(program.circuits)
    ends, gates = arrays[:2]
    records = int(np.diff(ends, prepend=0)[(gates >= 14) & (gates <= 16)].sum())
    bits = 1 if q == 2 else 2 if q == 3 else 8 if q < 128 else 16 if q < 32768 else 32
    run = None
    if n * records * bits <= 8 * MOST_WORK:
        try:
            run = SymbolRun._of_arrays(n, q, arrays, program.circuits[0].gate_data, most_terms=MOST_TERMS)
        except TooManyTerms:
            pass
    program.__dict__["_forms"] = (n, q), tuple(a.copy() for a in arrays), run, stores
    return run


def sample_measurements(program, shots: int, dtype=np.int64, bit_packed: bool = False, *, seed: int | None = None,
                        first: int = 0) -> np.ndarray | None:
    """
    Program.sample_measurements from the forms, or None if they do not serve the program.

    Without a seed it takes one from `np.random`, and one draw from `random` that has no effect on the shots, as
    sdim._measurement_records does.  Shot first + s depends on the seed and first + s only, however the shots are
    split into calls.  It does
    not set measurement_results or stabilizer_tableau, and does not check the records that detectors name.
    """
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
    with program._lock, _circuit_locks(program.circuits):
        run = program_forms(program)
        if run is None:
            return None
        dtype = _sample_dtype(dtype, run.dimension)
        if bit_packed:
            _check_bit_packed(run.dimension)
        if seed is None:
            seed = _draw_seed()
            random.getrandbits(64)
        return sample_records(run, shots, seed, first=first, dtype=dtype, bit_packed=bool(bit_packed))
