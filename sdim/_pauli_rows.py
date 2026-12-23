"""
Many chosen Pauli strings through a Clifford circuit at once, each with its phase, at every prime q.

`rows_after` and `rows_before` take k strings through the words of a `sdim._pauli_run.PauliRun`.  They cost k
strings and no more: no tableau of 2 n rows, and no inverse of one.  To get the stabilizers of a state U|0>, for
example, take Z_1, ..., Z_n through U.

sdim._native runs tiles of 512 strings at q = 2 and 3 (native/src/pauli_tiles.cpp), or of 16 to 128 strings above
(native/src/pauli_digits.cpp), each through the whole circuit, on as many threads as asked for.  Without the extension
the strings go one by one through the numba kernels of sdim._pauli_run.  The results are equal, and the tests hold
them against native/src/pauli_rows.cpp, the same in fewer lines.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _backend
from ._pauli_direct import run_tiles
from ._pauli_run import PauliRun

# Strings per part of the work are a multiple of this, the largest tile.
_TILE = 512


def _state_type(q: int):
    return np.uint64 if q == 2 else np.uint8 if q < 128 else np.uint16 if q < 2 ** 15 else np.uint32


def run_rows(run: PauliRun, x: np.ndarray, z: np.ndarray, phase: np.ndarray, *, inverse: bool = False,
             threads: int = 1, letters: np.ndarray | None = None) -> bool:
    """
    Takes k strings through a circuit in place.

    Args:
        run (PauliRun): The packed circuit.
        x, z (np.ndarray): C-contiguous.  At q = 2 uint64 of shape (k, ceil(n / 64)), qudit a in bit a % 64 of
            word a // 64, else of shape (k, n) and uint8 at q < 128, uint16 at q < 2**15 and uint32 above.
            Entries are reduced mod q, which is not checked here.
        phase (np.ndarray): The exponents of zeta, k of them, uint8 at q = 2 and else int64.
        inverse (bool): U^dagger P U instead of U P U^dagger.
        threads (int): At most this many at once.
        letters (np.ndarray): If given, int64 of the shape of phase, for the phases in front of the Weyl operators
            W(x, z), at q = 2 in front of the letters.  The extension has them at no cost.

    Returns:
        bool: Whether letters is filled.
    """
    n, q = run.num_qudits, run.dimension
    dtype, width = _state_type(q), (n + 63) // 64 if q == 2 else n
    count = len(phase)
    for name, array, kind, shape in (("x", x, dtype, (count, width)), ("z", z, dtype, (count, width)),
                                     ("phase", phase, np.uint8 if q == 2 else np.int64, (count,))):
        if (type(array) is not np.ndarray or array.shape != shape or array.dtype != kind
                or not array.flags.c_contiguous or not array.flags.writeable):
            raise ValueError(f"{name} must be a writeable C-contiguous {kind.__name__} array of shape {shape}.")
    if threads < 1:
        raise ValueError("threads must be at least 1.")
    module = _backend._choose(run._backend)
    if module is None:
        _run_one_by_one(run, x, z, phase, inverse)
        return False
    part = run_tiles(module, run, x, z, phase, inverse, _backend.native_isa(), letters=letters)
    _in_parts(part, count, _TILE, threads)
    return letters is not None


def _in_parts(part, count, tile, threads):
    """part(first, end) for all of 0 .. count, in multiples of a tile, on at most this many threads."""
    tiles = (count + tile - 1) // tile
    threads = min(threads, tiles)
    if threads <= 1:
        part(0, count)
        return
    cuts = [min(count, tiles * i // threads * tile) for i in range(threads + 1)]
    with ThreadPoolExecutor(threads) as pool:
        for done in [pool.submit(part, *cut) for cut in zip(cuts, cuts[1:])]:
            done.result()


def _run_one_by_one(run, x, z, phase, inverse):
    n, q = run.num_qudits, run.dimension
    for k in range(len(phase)):
        if q == 2:
            bits = [np.unpackbits(row.astype("<u8").view(np.uint8), count=n, bitorder="little") for row in (x[k], z[k])]
            state = bits[0] | bits[1] << 1
        else:
            state = np.stack([x[k], z[k]], axis=1).astype(np.uint32)
        phase[k] = (int(phase[k]) + run.run(state, inverse=inverse)) % run.phase_order
        if q == 2:
            _pack(state & 1, x[k])
            _pack(state >> 1, z[k])
        else:
            x[k], z[k] = state[:, 0], state[:, 1]


def _pack(bits, words):
    """Bits (..., n) into words (..., ceil(n / 64))."""
    packed = np.packbits(bits, axis=-1, bitorder="little")
    words[...] = 0
    padded = np.zeros((*words.shape[:-1], 8 * words.shape[-1]), dtype=np.uint8)
    padded[..., :packed.shape[-1]] = packed
    words[...] = padded.view("<u8")


def _unpack(words, n):
    """The uint8 bits (..., n) of words (..., ceil(n / 64))."""
    return np.unpackbits(words.astype("<u8").view(np.uint8), axis=-1, count=n, bitorder="little")


def _conjugate(run, x, z, phase, inverse, threads):
    n, q = run.num_qudits, run.dimension
    x, z = np.asarray(x), np.asarray(z)
    for name, part in (("x", x), ("z", z)):
        if part.ndim != 2 or part.shape[1] != n or part.dtype.kind not in "iub":
            raise ValueError(f"{name} must hold rows of {n} integers.")
    if len(x) != len(z):
        raise ValueError("x and z must have as many rows.")
    # A bool or unsigned array must not go through q as an int of its own type.
    x, z = (part % np.uint64(q) if part.dtype == np.uint64 else part.astype(np.int64) % q for part in (x, z))
    phase = np.broadcast_to(np.asarray(phase), (len(x),)) % run.phase_order
    phase = phase.astype(np.uint8 if q == 2 else np.int64)
    if q == 2:
        shape = len(x), (n + 63) // 64
        states = np.empty(shape, dtype=np.uint64), np.empty(shape, dtype=np.uint64)
        _pack(x.astype(np.uint8), states[0])
        _pack(z.astype(np.uint8), states[1])
    else:
        states = tuple(np.ascontiguousarray(part, dtype=_state_type(q)) for part in (x, z))
    run_rows(run, *states, phase, inverse=inverse, threads=threads)
    if q == 2:
        states = tuple(_unpack(part, n) for part in states)
    return *(part.astype(np.int64) for part in states), phase.astype(np.int64)


def rows_after(run: PauliRun, x, z, phase=0, *, threads: int = 1) -> tuple:
    """
    (x, z, phase) of U P U^dagger for each row, the string P = zeta^phase X^x Z^z in front of the circuit U.

    Args:
        run (PauliRun): The circuit U.
        x, z (array-like): Of shape (k, n), any integers.
        phase (array-like): k exponents of zeta, or one for all.
        threads (int): At most this many at once.

    Returns:
        tuple: x and z in [0, q) and phase in [0, run.phase_order), as int64 arrays.
    """
    return _conjugate(run, x, z, phase, False, threads)


def rows_before(run: PauliRun, x, z, phase=0, *, threads: int = 1) -> tuple:
    """(x, z, phase) of U^dagger P U for each row, the string in front of the circuit that becomes P after it."""
    return _conjugate(run, x, z, phase, True, threads)
