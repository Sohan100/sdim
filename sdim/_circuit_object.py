"""
The object of the extension (native/circuit-core.md) that a circuit keeps. sdim._circuit_core has the rest. This module is small and
needs nothing that `sdim.program` hasn't loaded, for the first call of a new process.
"""
from __future__ import annotations

from . import _backend
from . import circuit as _circuit
from ._locks import load_first
from ._signals import raised_by_signal_handler
from .gatedata import _held_params


class NotLoaded(Exception):
    """A call that holds locks needs sdim._circuit_core, which isn't loaded yet."""


def _engine_kind(gate: int, params: dict, q: int, objects: list, locked: bool = False):
    """(channel, p, factor, inverse, slot) of an N1, N2 or MUL. The params of a table go to `objects`. None for other values."""
    if gate == 22:
        factor = params.get("a", params.get("scalar"))
        if type(factor) is not int:
            return None
        factor %= q
        return "", 0.0, factor, pow(factor, -1, q), -1
    if params.get("pauli_probs") is not None or params.get("prob_dist") is not None:
        objects.append(params)
        return "t", 0.0, 0, 0, len(objects) - 1
    if gate not in (17, 18):
        if locked and _loaded_core is None:
            raise NotLoaded
        return circuit_core()._other_kind(gate, params, q, objects)
    p, channel = params["prob"], params["noise_channel"] if gate == 17 else ""
    return (channel, float(p), 0, 0, -1) if type(p) in (int, float) and type(channel) is str else None


_loaded_core = None     # sdim._circuit_core, once a call has needed it


def circuit_core():
    """
    sdim._circuit_core, which is loaded when the first call needs it. A call that holds locks by then should have asked before (see
    `load_first` of sdim._locks).
    """
    if _loaded_core is None:
        load_first(_load_core)
    return _loaded_core


# The modules with the numba kernels of the calls of a program, which only a process without the extension needs. Numba takes about
# 0.1 s to load.
_KERNELS = ("_jit", "_jit_words", "_tasks", "_workers", "_poisson_draw", "_poisson_tables", "_frame_forward_kernel", "frame_packed",
            "_measurement_records_kernel", "_phase_shots", "_matmul_mod")
_MODEL = ("dem", "_dem_event_sampler")      # seeded outcomes come from here in Python. About 12 ms
_ERRORS = ("_jit", "_jit_words", "_tasks", "_workers", "_poisson_draw", "_poisson_tables", "_frame_forward_kernel")
ready = set()       # the kinds of calls whose modules are all loaded


def load_for_calls(call: str, kind: type, composite: bool, has_noise) -> None:
    """
    Loads what the first call of a kind needs, before it takes a lock, and notes in `ready` that later ones on a program with this
    type of tableau need nothing. `composite` is for a q that is not prime. `has_noise()` says whether the circuits have noise, and
    is only asked where that changes the modules. `call` is one of
        shot        simulate() with one shot, or with a tableau for each
        shown       the same with an option for which the tableau runs in Python in any case
        shots       simulate() with frames
        tableau     sample_measurements() with this method
        records     any other sample_measurements()
        detectors   sample_detectors()
    """
    native, sampler, noise = _backend._native() is not None, call in ("records", "detectors"), True
    if not sampler and (not native or call == "shown"):
        try:
            noise = has_noise()
        except Exception:       # the call itself raises for such a circuit
            pass
    if native:
        names = ("_circuit_core",) if composite == (call != "detectors") else ()
        if composite and call == "shown":
            names += ("_composite_shot", *(_ERRORS if noise else ()), *_MODEL)
    elif sampler or call == "shots":
        names = _KERNELS if call == "detectors" or not composite else ("_circuit_core", *_KERNELS)
        if composite and call == "shots":
            names += ("_composite_shot", *_MODEL)
    elif composite:
        names = ("_composite_shot", *(_ERRORS if noise else ()), *_MODEL)
    else:
        names = _KERNELS[:2] if noise or call == "tableau" else (*_KERNELS[:4], *_MODEL)
    if names:
        load_first(lambda: _load(names))
    if native and call != "shown" or sampler or noise == composite or call == "tableau" and not composite:
        ready.add((call, kind))         # these are all that such a call needs with or without noise
    if native and call != "detectors":
        ready.add(("simulate", kind))   # any call of simulate() that isn't "shown"


def _load(names) -> None:
    from importlib import import_module

    for name in names:
        import_module(f".{name}", __package__)
    if "_circuit_core" in names:
        _load_core()
    if "_jit" in names:
        # What numba makes and loads for its first kernel and the first array, under locks of its own.
        import numba
        import numpy as np

        if _backend._native() is not None:
            numba.typeof(np.empty((1, 1), dtype=np.int64))
        if not numba.config.DISABLE_JIT:
            from numba.core.registry import cpu_target
            cpu_target.typing_context
            cpu_target.target_context


def _load_core() -> None:
    global _loaded_core
    from . import _circuit_core     # this waits for another thread's import

    _loaded_core = _circuit_core


def core_of_store(store, num_qudits: int, dimension: int, labels: bool = False, locked: bool = False):
    """
    (core, objects) of an open store, or None if an object can't hold it. `objects` has the params that the fields of a row don't
    say, such as those of noise gates with a table. They are the ones of the store, so a call sees a change of them. The object
    has nothing else for the instructions. An engine refuses an object with gates that it doesn't know, such as T. Labels of
    detectors and observables are in `objects` too with `labels`, and give None without it. With `locked` it raises
    NotLoaded for a circuit that needs a module which isn't loaded yet, for a caller that holds locks.
    """
    native = _backend._native()
    if native is None or type(num_qudits) is not int or type(dimension) is not int:
        return None
    objects: list = []

    def kind_of(gate, head, value):
        return _engine_kind(gate, _held_params(head, value), dimension, objects, locked)

    try:
        # Nobody can change the store while this thread has its lock. A store whose loops have been written out has them elsewhere.
        whole = store.readers and store.lock._is_owned() and not store.pending and (store.folded or store.short is None)
        core = native._CircuitCore.from_store(store if whole else store.folded_store(), num_qudits, dimension, kind_of, labels)
    except (KeyError, TypeError, ValueError, RuntimeError):     # the last is a cast in C++, for the arrays of a damaged pickle
        return None
    return None if core is None else (core, objects)


def held_core(circuit, locked: bool = False):
    """
    (core, objects, known) of core_of_store or core_of_chp for a circuit as it is now, or None. The store keeps it until it changes,
    and a circuit that has only been read from a text has it already. `known` is a dict for what is found out about the object.
    After a few noiseless shots of such a circuit the object gets the forms that sdim._symbol_run keeps for later ones. `locked` is
    that of core_of_store.
    """
    n, q = circuit.num_qudits, circuit.dimension
    while True:
        store = _circuit.operations_of(circuit)
        if type(store) is not _circuit._OperationStore or store.closed:
            return None
        unread = store.unread
        if unread is not None:
            core = unread[1][0]
            if core.num_qudits == n and core.dimension == q:
                if call := core.wants_forms():
                    from ._symbol_run import keep_forms

                    keep_forms(core, unread, call)
                return unread[1]
            store._read_in()
        kept = store.kept_core
        if kept is not None and kept[:2] == (store.version, len(store.rows)) and not store.pending:
            found = kept[2]
            if found is None or found[0].num_qudits == n and found[0].dimension == q:
                return found
        seen = store.version, len(store.rows)
        if store.pending:
            store._pack()
            continue
        found = core_of_store(store, n, q, locked=locked)
        if found is not None:
            found = *found, {}
        if seen == (store.version, len(store.rows)) and not store.pending:
            store.kept_core = *seen, found
            return found


def arrays_of(unread):
    """
    The arrays of a circuit that has only been read as an object, from the `unread` of its store, with the loops written out, or None.
    They are a store of their own, so the one of the circuit stays unread and the samplers keep to the object.
    """
    made = None
    try:
        made = unread[0]()
        if made.pending or made.folded:
            made._packed()
    except (ValueError, OverflowError, MemoryError) as error:       # the object makes the shots without them
        if raised_by_signal_handler(error):
            raise
        return None
    return made


def ready_core(circuit):
    """The object that the store of a circuit has already for the circuit as it is now, or None. It makes none and reads no text."""
    native = _backend._native()
    return None if native is None else native.ready_core(circuit)
