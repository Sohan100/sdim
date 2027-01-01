"""
The short ways of sdim._pauli_run and sdim._pauli_rows through the C++ extension.

* `store_words` makes the words of a PauliRun straight from the flat arrays of a circuit.
* `string_through` takes one string through a circuit that is used once, without making words.
* `run_tiles` takes many strings through a PauliRun, as bits at q = 2 and q = 3 and as integers above.

`store_words` and `string_through` return None for what they leave to the code of those files.  The results are equal.
"""

from __future__ import annotations

import numpy as np

from . import _backend
from .circuit import operations_of

# Fewer strings than this go through the older kernel at q = 3, where joining the words has to pay first.
_JOIN_FROM = 32
_MAX_TRIT_PLACES = (1 << 24) - 1


def _store(circuit, backend):
    """(extension, circuit store) if the extension can read the circuit from its arrays, else (None, None)."""
    module = _backend._choose(backend)
    store = operations_of(circuit)
    if module is None or not _backend.is_store(store):
        return None, None
    store._packed()
    return (None, None) if store.odd else (module, store)


def _array(words):
    """The uint64 array of words, which come as a bytearray when they are few."""
    return np.frombuffer(words, np.uint64) if type(words) is bytearray else words


def store_words(circuit, n: int, q: int, backend: str = "auto"):
    """(words, count, last, scalars) of a PauliRun, or None."""
    module = _backend._choose(backend)
    made = None if module is None else module.circuit_words(circuit, n, q, _backend._default_isa)
    if made is not None:
        words, count, last, scalars = made
        return _array(words), count, None if last is None else np.frombuffer(last, np.uint8), scalars
    module, store = _store(circuit, backend)
    if module is None:
        return None
    if q == 2:
        last = np.zeros(n, dtype=np.uint8)
        made = module.pauli_store_words_qubits(store, last)
        return made and (_array(made[0]), made[1], last, None)
    made = module.pauli_store_words_qudits(store, n, q)
    return made and (_array(made[0]), made[1], None, made[2])


def string_through(circuit, state: np.ndarray, *, inverse: bool = False, letters: bool = False,
                   backend: str = "auto"):
    """
    Takes one string through a circuit in place and returns the phase it gains.

    Args:
        circuit (Circuit): Of prime dimension and at most PauliRun's number of qudits, which is not checked here.
        state (np.ndarray): As in PauliRun.run.
        inverse (bool): U^dagger P U instead of U P U^dagger.
        letters (bool): At q = 2, the phase that the string of letters I, X, Y and Z gains, as a power of i.
        backend (str): As in PauliRun.

    Returns:
        int or None: None if a PauliRun has to do it.  The state is then not to be used.
    """
    q = circuit.dimension
    module = _backend._choose(backend)
    if module is not None:
        phase = module.circuit_string(circuit, q, state, inverse, letters, _backend._default_isa)
        if phase is not None:
            return None if phase < 0 else phase
    module, store = _store(circuit, backend)
    if module is None:
        return None
    if q == 2:
        phase = module.pauli_store_string_qubits(store, state, inverse, letters)
    else:
        phase = module.pauli_store_string_qudits(store, state, q, inverse)
    return None if phase < 0 else phase


def _joined(module, run):
    """The arguments of pauli_tiles_trits for the words of a run at q = 3, kept with the run."""
    made = run.__dict__.get("_joined")
    if made is None:
        words = np.empty(run.count + 16, dtype=np.uint64)
        last, where = np.empty(run.num_qudits, dtype=np.uint16), np.empty(run.num_qudits, dtype=np.int32)
        count = module.pauli_trit_words(run.words, run.count, run.scalars, words, last, where)
        made = run._joined = words[:count + 16].copy(), count, last, where
    return made


def run_tiles(module, run, x, z, phase, inverse: bool, isa: str, start: int = 0, letters=None):
    """
    What `run_rows` asks for the strings first .. end, as a function of them.

    With start 1 or 2 string k is X_k or Z_k, and x, z and phase are only written.  letters as in `run_rows`.
    """
    letters = np.empty(0, dtype=np.int64) if letters is None else letters
    if run.dimension == 2:
        return lambda first, end: module.pauli_tiles_qubits(run.words, run.count, run.last, x, z, phase, first,
                                                            end, inverse, start, isa, letters)
    if run.dimension == 3 and len(phase) >= _JOIN_FROM and run.num_qudits <= _MAX_TRIT_PLACES:
        joined = _joined(module, run)
        return lambda first, end: module.pauli_tiles_trits(*joined, x, z, phase, first, end, inverse, start, isa,
                                                           letters)
    return lambda first, end: module.pauli_tiles_digits(run.words, run.count, run.scalars, x, z, phase, run.dimension,
                                                        first, end, inverse, start, isa, letters)
