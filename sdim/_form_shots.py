"""
Shots of all records of a noiseless qubit circuit from one run with symbols, in the form that
Program.sample_measurements returns them.  Nothing in sdim calls this yet.  At odd q
method="phase_space" is faster on a prepared circuit, so the forms serve q = 2 only.
"""

from __future__ import annotations

import numpy as np

from ._symbol_run import SymbolRun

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
