"""
The short ways of sdim._pauli_run and sdim._pauli_rows through the C++ extension.

* `store_words` makes the words of a PauliRun straight from the flat arrays of a circuit.
* `string_through` takes one string through a circuit that is used once, without making words, and `through_once`
  does so for a row of `run_rows`.
* `run_tiles` takes many strings through a PauliRun, as bits at q = 2 and q = 3 and as integers above.
* `generators` gives U X_k U^dagger or U Z_k U^dagger for every k, at q = 2 as rows of bits.

`store_words` and `string_through` return None for what they leave to the code of those files.  The results are equal.
"""

from __future__ import annotations

import numpy as np

from . import _backend
from ._circuit_object import ready_core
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
    if _backend._choose(backend) is not None:
        # An object that is there already has the gates in one piece, and a circuit from a text then needs no arrays.
        core = ready_core(circuit)
        made = None if core is None else core.pauli_words()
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
    core = ready_core(circuit) if _backend._choose(backend) is not None else None
    # At q > 2 the arrays, once they are there, are as fast, and they need no memory for words.
    if core is not None and len(state) == core.num_qudits and (q == 2 or circuit.__dict__["operations"].unread is not None):
        phase = (core.pauli_string(state, inverse, letters, _backend.native_isa()) if q == 2
                 else core.pauli_string_qudits(state, inverse))
        return None if phase < 0 else phase
    module, store = _store(circuit, backend)
    if module is None:
        return None
    if q == 2:
        phase = module.pauli_store_string_qubits(store, state, inverse, letters)
    else:
        phase = module.pauli_store_string_qudits(store, state, q, inverse)
    return None if phase < 0 else phase


def through_once(circuit, x, z, phase: int, inverse: bool) -> tuple:
    """
    (x, z, phase, letters) of one string after a circuit or before it, or a PauliRun of one, for x and z as single
    rows of `run_rows`.  The number and the dimension of the qudits have to fit, which is not checked here.
    letters is the phase in front of the Weyl operator, or None at q > 2.
    """
    from ._pauli_rows import _pack, _state_type, _unpack
    from ._pauli_run import PauliRun

    n, q = circuit.num_qudits, circuit.dimension
    module = _backend._native() if q == 2 else None

    def start():
        if module is not None:
            state = np.empty(n, dtype=np.uint8)
            module.pauli_bits_states(x, z, state)
            return state
        if q == 2:
            return _unpack(x, n) | _unpack(z, n) << 1
        return np.stack([x, z], axis=1).astype(np.uint32, copy=False)

    state, gain = start(), None
    if not isinstance(circuit, PauliRun):
        if n <= 1 << 27:
            gain = string_through(circuit, state, inverse=inverse)
        if gain is None:
            state, circuit = start(), PauliRun(circuit)
    if gain is None:
        gain = circuit.run(state, inverse=inverse)
    if q == 2:
        made = np.empty((2, *x.shape), dtype=np.uint64)
        phase = phase + gain & 3
        if module is not None:
            both = module.pauli_bits_of_states(state, made)
        else:
            _pack(state & 1, made[0])
            _pack(state >> 1, made[1])
            both = np.count_nonzero(state == 3)
        return made[0], made[1], phase, phase - both & 3
    x, z = state[:, 0].astype(_state_type(q)), state[:, 1].astype(_state_type(q))
    return x, z, (phase + gain) % q, None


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


def generators(run, kind: str = "Z", *, inverse: bool = False, threads: int = 1,
               letters: np.ndarray | None = None) -> tuple:
    """
    (x, z, phase) of U P_k U^dagger for P_k = X_k or Z_k and k = 0 .. n - 1, in the arrays of `run_rows`.  The Z
    are the stabilizers of U|0...0>.

    Args:
        run (PauliRun): The circuit U.
        kind (str): "X" or "Z".
        inverse (bool): U^dagger P U instead.
        threads (int): At most this many at once.
        letters (np.ndarray): As in `run_rows`, only written with the extension.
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
        _in_parts(run_tiles(module, run, x, z, phase, inverse, _backend.native_isa(), 1 if kind == "X" else 2,
                            letters), n, _TILE if q <= 3 else 128, threads)
        return x, z, phase
    x, z = np.zeros(shape, dtype=dtype), np.zeros(shape, dtype=dtype)
    k = np.arange(n)
    (x if kind == "X" else z)[k, k >> 6 if q == 2 else k] = np.uint64(1) << (k & 63).astype(np.uint64) if q == 2 else 1
    phase = np.zeros(n, dtype=np.uint8 if q == 2 else np.int64)
    run_rows(run, x, z, phase, inverse=inverse, threads=threads)
    return x, z, phase
