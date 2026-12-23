"""
Shots of all records of a noiseless qubit circuit from one run with symbols, in the form that
Program.sample_measurements returns them.  sample_measurements(program, ...) keeps the run with the
program.  Nothing in sdim calls it yet, since the values under a seed differ from those of the frame sampler.
At odd q method="phase_space" is faster on a prepared circuit, so the forms serve q = 2 only.
"""

from __future__ import annotations

import operator
import random

import numpy as np

from ._sampling import _sample_dtype
from ._symbol_run import SymbolRun, circuit_arrays
from .program import _check_simulation, _circuit_locks
from .tableau.tableau_prime import ExtendedTableau, PendingIdentity

_CLIFFORD = frozenset((*range(17), 19, 20, 21, 22))       # gate ids without noise, T gates and feedback


def forms_for(circuit) -> SymbolRun | None:
    """The run to sample from, to be kept for later calls, or None if the forms do not serve this circuit."""
    if circuit.dimension != 2 or not _CLIFFORD.issuperset({op.gate_id for op in circuit.operations}):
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
        dtype ("auto" or an integer dtype): Of the values, "auto" is uint8.
    """
    values = run.sample(shots, seed, first=first, bit_packed=bit_packed)
    return values if bit_packed or dtype == "auto" else values.astype(np.dtype(dtype), copy=False)


def _program_arrays(program, n):
    """The arrays of circuit_arrays for all circuits of a program one after the other, or None if one does not fit."""
    parts = []
    for circuit in program.circuits:
        if circuit.num_qudits != n or circuit.dimension != 2:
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
    return type(initial) is ExtendedTableau and not (initial.x_block % 2).any() and not (initial.phase_vector % 4).any()


def program_forms(program) -> SymbolRun | None:
    """
    The run of a program, from its last call if the gates are the same, or None if the forms do not serve it: they
    take qubits, noiseless Clifford circuits and the start |0...0>.
    """
    n, q = program._tableau_size()
    if q != 2 or not program.circuits or not _starts_at_zero(program):
        return None
    arrays = _program_arrays(program, n)
    if arrays is None:
        return None
    # first and second (arrays 4 and 5) do nothing at q = 2 without FEEDBACK.
    kept = program.__dict__.get("_forms")
    if kept is not None and kept[0] == n and all(map(np.array_equal, kept[1], arrays)):
        return kept[2]
    _check_simulation(program.circuits)
    run = SymbolRun._of_arrays(n, 2, arrays, program.circuits[0].gate_data)
    program.__dict__["_forms"] = n, tuple(a.copy() for a in arrays[:4]), run
    return run


def sample_measurements(program, shots: int, dtype=np.int64, bit_packed: bool = False) -> np.ndarray | None:
    """
    Program.sample_measurements from the forms, or None if they do not serve the program.

    It takes one draw from `random` and one from `np.random` for its seed, so both seeds change the shots.  It does
    not set measurement_results or stabilizer_tableau, and does not check the records that detectors name.
    """
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
    with program._lock, _circuit_locks(program.circuits):
        run = program_forms(program)
        if run is None:
            return None
        dtype = _sample_dtype(dtype, 2)
        seed = random.getrandbits(64) ^ int(np.random.randint(0, 2 ** 64, dtype=np.uint64))
        return sample_records(run, shots, seed, dtype=dtype, bit_packed=bool(bit_packed))
