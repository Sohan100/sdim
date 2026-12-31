"""
The object of the extension (native/circuit-core.md) that a circuit keeps. sdim._circuit_core has the rest. This module is small and
needs nothing that `sdim.program` hasn't loaded, for the first call of a new process.
"""
from __future__ import annotations

from . import _backend
from . import circuit as _circuit
from ._signals import raised_by_signal_handler
from .gatedata import _held_params


def _engine_kind(gate: int, params: dict, q: int, objects: list):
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
        from ._circuit_core import _other_kind

        return _other_kind(gate, params, q, objects)
    p, channel = params["prob"], params["noise_channel"] if gate == 17 else ""
    return (channel, float(p), 0, 0, -1) if type(p) in (int, float) and type(channel) is str else None


def core_of_store(store, num_qudits: int, dimension: int, labels: bool = False):
    """
    (core, objects) of an open store, or None if an object can't hold it. `objects` has the params that the fields of a row don't
    say, such as those of noise gates with a table. They are the ones of the store, so a call sees a change of them. The object
    has nothing else for the instructions. An engine refuses an object with gates that it doesn't know, such as T. Labels of
    detectors and observables are in `objects` too with `labels`, and give None without it.
    """
    native = _backend._native()
    if native is None or type(num_qudits) is not int or type(dimension) is not int:
        return None
    objects: list = []

    def kind_of(gate, head, value):
        return _engine_kind(gate, _held_params(head, value), dimension, objects)

    try:
        core = native._CircuitCore.from_store(store.folded_store(), num_qudits, dimension, kind_of, labels)
    except (KeyError, TypeError, ValueError, RuntimeError):     # the last is a cast in C++, for the arrays of a damaged pickle
        return None
    return None if core is None else (core, objects)


def held_core(circuit):
    """
    (core, objects, known) of core_of_store or core_of_chp for a circuit as it is now, or None. The store keeps it until it changes,
    and a circuit that has only been read from a text has it already. `known` is a dict for what is found out about the object.
    After a few noiseless shots of such a circuit the object gets the forms that sdim._symbol_run keeps for later ones.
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

                    keep_forms(core, arrays_of(unread), call)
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
        found = core_of_store(store, n, q)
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
