"""
_loops.py -- circuits that keep their loops, for `LogicalErrorRate.build` and `NoiseModel.apply`.

Internal: the names may change. sdim 2.1 keeps a repeated part of a circuit as one body with a count. Written out, as reading
`circuit.operations` does, such a circuit has the instructions of today, each with parameters of its own in every pass. An older
sdim has no such loops, and then everything here says None.
"""

from __future__ import annotations

from typing import Any

from sdim import Circuit
from sdim import circuit as _circuit_module

# With fewer passes than this a loop is written out. Building, noise and id of the ler circuits with d = 3 and 5 took as long
# either way at 5 rounds and 40 % less with the loop at 10 rounds (4 cores, Python 3.13).
_FEWEST = 8
_has_loops = getattr(_circuit_module, "_has_loops", None)


def _sdim_loops() -> Any | None:
    """sdim's module for loops, or None for an sdim without one."""
    try:
        from sdim import _repeat
    except ImportError:
        return None
    return _repeat if hasattr(_repeat, "of_lists") else None


def keeps_loops(passes: int) -> bool:
    """Whether a loop of so many passes is worth keeping and sdim can."""
    return passes >= _FEWEST and _sdim_loops() is not None


def join(num_qudits: int, dimension: int, parts: list) -> Circuit | None:
    """
    The circuit of `parts`, pairs (passes, items), where the items are instructions or such pairs again. It keeps a loop for
    each part of several passes. No other code may have the instructions. None where sdim has no such loops.
    """
    loops = _sdim_loops()
    return None if loops is None else loops.of_lists(num_qudits, dimension, parts)


def closed_parts(circuit: Circuit) -> list | None:
    """
    The instructions of a circuit as pairs (passes, items), where an item is an instruction and, for a loop with loops inside, a
    list of such pairs again. None for a circuit without a loop of `_FEWEST` passes and for one with a loop that is not closed.

    A loop is closed if a TICK or the start of the circuit stands right before it and its body ends with a TICK. Then every
    pass starts right after a TICK, and so does what follows the loop. See `NoiseModel._apply_by_parts`.
    """
    # First what an ordinary circuit needs, which loads no module.
    if _has_loops is None or not _has_loops(circuit) or "_ancilla" in circuit.__dict__:
        return None
    loops = _sdim_loops()
    if loops is None:
        return None
    parts = _closed(loops, loops.walk(circuit), False)
    return parts if parts is not None and any(passes >= _FEWEST for passes, _ in parts) else None


def _closed(loops: Any, items: Any, is_body: bool) -> list | None:
    parts, now = [], []
    after_tick = True
    for item in items:
        if type(item) is loops.CircuitRepeatBlock:
            inner = _closed(loops, loops.walk(item.body_copy()), True) if after_tick else None
            if inner is None:
                return None
            parts += [(1, now), (item.repeat_count, inner)]
            now = []
        else:
            if item.name == "LOGICAL_OBSERVABLE" and hasattr(item, "_stim_index"):
                return None         # `_observable_sums.carry` reads the list
            if any(type(value) is dict for value in (item.params or {}).values()):
                return None         # a `pauli_probs`, which the noisy circuit shares with this one, also after an edit
            now.append(item)
            after_tick = item.name == "TICK"
    if is_body and not after_tick:
        return None
    parts.append((1, now))
    return parts
