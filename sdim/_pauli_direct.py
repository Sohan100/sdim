"""
The short ways of sdim._pauli_run and sdim._pauli_rows through the C++ extension.

* `store_words` makes the words of a PauliRun straight from the flat arrays of a circuit.
* `string_through` takes one string through a circuit that is used once, without making words, and `through_once`
  does so for int64 arrays.
* `run_tiles` takes many strings through a PauliRun as bits, at q = 2 and q = 3.
* `generators` gives U X_k U^dagger or U Z_k U^dagger for every k, at q = 2 as rows of bits.

The first four return None for what they leave to the code of those files.  The results are equal.
"""

from __future__ import annotations

import numpy as np

from . import _backend

# Fewer strings than this go through the older kernel at q = 3, where joining the words has to pay first.
_JOIN_FROM = 32
_MAX_TRIT_PLACES = (1 << 24) - 1


def _store(circuit, backend):
    """(extension, circuit store) if the extension can read the circuit from its arrays, else (None, None)."""
    module = _backend._choose(backend)
    store = circuit.__dict__.get("operations")
    if module is None or not _backend.is_store(store):
        return None, None
    store._packed()
    return (None, None) if store.odd else (module, store)


def store_words(circuit, n: int, q: int, backend: str = "auto"):
    """(words, count, last, scalars) of a PauliRun, or None."""
    module, store = _store(circuit, backend)
    if module is None:
        return None
    if q == 2:
        from ._pauli_run import _qubit_tables

        last = np.zeros(n, dtype=np.uint8)
        made = module.pauli_store_words_qubits(store, _qubit_tables()[0].reshape(-1), last)
        return made and (*made, last, None)
    made = module.pauli_store_words_qudits(store, n, q)
    return made and (made[0], made[1], None, made[2])


def string_through(circuit, state: np.ndarray, *, inverse: bool = False, backend: str = "auto"):
    """
    Takes one string through a circuit in place and returns the phase it gains.

    Args:
        circuit (Circuit): Of prime dimension and at most PauliRun's number of qudits, which is not checked here.
        state (np.ndarray): As in PauliRun.run.
        inverse (bool): U^dagger P U instead of U P U^dagger.
        backend (str): As in PauliRun.

    Returns:
        int or None: None if a PauliRun has to do it.  The state is then not to be used.
    """
    module, store = _store(circuit, backend)
    if module is None:
        return None
    if circuit.dimension == 2:
        phase = module.pauli_store_string_qubits(store, state, inverse)
    else:
        phase = module.pauli_store_string_qudits(store, state, circuit.dimension, inverse)
    return None if phase < 0 else phase


def through_once(circuit, x, z, phase, inverse: bool):
    """(x, z, phase) of PauliRun(circuit).after or before for reduced int64 arrays x and z, or None."""
    n, q = len(x), circuit.dimension
    if circuit.num_qudits != n or n > 1 << 27:
        return None
    if q == 2:
        state = x.astype(np.uint8) | z.astype(np.uint8) << 1
    else:
        state = np.empty((n, 2), dtype=np.uint32)
        state[:, 0], state[:, 1] = x, z
    gain = string_through(circuit, state, inverse=inverse)
    if gain is None:
        return None
    x, z = (state & 1, state >> 1) if q == 2 else (state[:, 0], state[:, 1])
    return x.astype(np.int64), z.astype(np.int64), (phase + gain) % (4 if q == 2 else q)


def _joined(module, run):
    """The arguments of pauli_tiles_trits for the words of a run at q = 3, kept with the run."""
    made = run.__dict__.get("_joined")
    if made is None:
        words = np.empty(run.count + 16, dtype=np.uint64)
        last, where = np.empty(run.num_qudits, dtype=np.uint16), np.empty(run.num_qudits, dtype=np.int32)
        count = module.pauli_trit_words(run.words, run.count, run.scalars, words, last, where)
        made = run._joined = words[:count + 16].copy(), count, last, where
    return made


def run_tiles(module, run, x, z, phase, inverse: bool, isa: str, start: int = 0):
    """
    What `run_rows` asks for the strings first .. end, as a function of them, or None.

    With start 1 or 2 string k is X_k or Z_k, and x, z and phase are only written.
    """
    if run.dimension == 2:
        from ._pauli_run import _qubit_tables

        table = _qubit_tables()[4 if inverse else 3]
        return lambda first, end: module.pauli_tiles_qubits(run.words, run.count, run.last, table, x, z, phase, first,
                                                            end, inverse, start, isa)
    if run.dimension == 3 and len(phase) >= _JOIN_FROM and run.num_qudits <= _MAX_TRIT_PLACES:
        joined = _joined(module, run)
        return lambda first, end: module.pauli_tiles_trits(*joined, x, z, phase, first, end, inverse, start, isa)
    return None


def generators(run, kind: str = "Z", *, inverse: bool = False, threads: int = 1) -> tuple:
    """
    (x, z, phase) of U P_k U^dagger for P_k = X_k or Z_k and k = 0 .. n - 1, in the arrays of `run_rows`.  The Z
    are the stabilizers of U|0...0>.

    Args:
        run (PauliRun): The circuit U.
        kind (str): "X" or "Z".
        inverse (bool): U^dagger P U instead.
        threads (int): At most this many at once.
    """
    from ._pauli_rows import _TILE, _in_parts, _state_type, run_rows

    n, q = run.num_qudits, run.dimension
    if kind not in ("X", "Z"):
        raise ValueError(f"kind must be 'X' or 'Z', not {kind!r}.")
    if threads < 1:
        raise ValueError("threads must be at least 1.")
    shape, dtype = (n, (n + 63) // 64 if q == 2 else n), _state_type(q)
    module = _backend._choose(run._backend)
    if module is not None:
        x, z = np.empty(shape, dtype=dtype), np.empty(shape, dtype=dtype)
        phase = np.empty(n, dtype=np.uint8 if q == 2 else np.int64)
        part = run_tiles(module, run, x, z, phase, inverse, _backend.native_isa(), 1 if kind == "X" else 2)
        if part is not None:
            _in_parts(part, n, _TILE, threads)
            return x, z, phase
    x, z = np.zeros(shape, dtype=dtype), np.zeros(shape, dtype=dtype)
    k = np.arange(n)
    (x if kind == "X" else z)[k, k >> 6 if q == 2 else k] = np.uint64(1) << (k & 63).astype(np.uint64) if q == 2 else 1
    phase = np.zeros(n, dtype=np.uint8 if q == 2 else np.int64)
    run_rows(run, x, z, phase, inverse=inverse, threads=threads)
    return x, z, phase


def generator_arrays(run, kind: str) -> tuple:
    """`generators` as the int64 arrays of a PauliString."""
    x, z, phase = generators(run, kind)
    if run.dimension == 2:
        x, z = (np.unpackbits(part.astype("<u8", copy=False).view(np.uint8), axis=1, count=run.num_qudits,
                              bitorder="little") for part in (x, z))
    return x.astype(np.int64), z.astype(np.int64), phase.astype(np.int64)
