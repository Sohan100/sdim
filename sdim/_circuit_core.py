"""
The circuit object of the extension (native/circuit-core.md) for tests and timings. Nothing in the library uses it yet.

`noiseless_shot` and `frame_shots` run a new circuit in one call into the extension. They give the rows of
`_symbol_run.one_shot` and of the forward frame sampler for the same seed, or None for a circuit that those have to take.
"""
from __future__ import annotations

from functools import lru_cache

from . import _backend
from . import _frame_draws as rules
from ._frame_forward import _digits, _plain_rate, _slow_count

_GATE_IDS = {"I": 0, "X": 1, "X_INV": 2, "Z": 3, "Z_INV": 4, "H": 5, "H_INV": 6, "P": 7, "P_INV": 8, "CNOT": 9, "CNOT_INV": 10,
             "CZ": 11, "CZ_INV": 12, "SWAP": 13, "M": 14, "M_X": 15, "RESET": 16, "N1": 17, "N2": 18, "TICK": 21}


def new_core(num_qudits: int, dimension: int):
    """An empty circuit object, or None without the extension."""
    native = _backend._native()
    return None if native is None else native._CircuitCore(num_qudits, dimension)


def core_of_text(text: str, dimension: int = 2):
    """Stim's text as a circuit object, or None for text that `sdim.stim_io.from_stim` has to read."""
    native = _backend._native()
    return None if native is None else native._CircuitCore.from_text(text, dimension)


def noiseless_shot(core, seed: int, shot: int = 0, resets: bool = True):
    return core.noiseless_shot(seed, shot, resets, _backend.native_isa())


@lru_cache(maxsize=64)
def _facts(q: int, dtype) -> tuple:
    from .dem import _sample_dtype
    dtype = _sample_dtype(dtype, q)
    return dtype, dtype.itemsize, (_plain_rate, _slow_count, *_digits(q), rules.MAX_BLOCK_WORK)


def frame_shots(core, shots: int, seed: int, dtype="auto"):
    return core.frame_shots(shots, seed, *_facts(core.dimension, dtype), _backend.native_isa())
