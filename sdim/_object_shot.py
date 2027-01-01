"""
A tableau shot of the object of the extension that a circuit keeps, for `sdim.program`: the draws and rows of the tableau of sdim 2.0.

sdim.program loads this module at its import, so it imports nothing that isn't there by then. A module that loads in the middle of a
call can leave a forked child waiting for it forever (see `load_first` of sdim._locks).
"""
from __future__ import annotations

import random
from functools import lru_cache
from types import BuiltinMethodType, MethodType

import numpy as np

from . import _backend, _form_shots, _frame_forward, _measurement_records
from ._circuit_object import NotLoaded, arrays_of, held_core
from ._locks import load_first
from ._sampling import _sample_dtype
from ._frame_forward import _NAMES, PendingFrame
from .circuit import Circuit, _OperationStore, operations_of
from .gatedata import _is_prime_dimension
from .pauli_channel import pauli_table_sampler
from .tableau import tableau_runner
from .tableau._draws import measurement_outcome, outcome_generator, stock_getrandbits
from .tableau.tableau_prime import PendingIdentity


_PYTHON_BYTES = random._inst.randbytes
_PYTHON_DRAWS = random._inst.random, random._inst.uniform, random._inst.randint, random._inst.getrandbits


# What a call returns that needs numpy.random before it is loaded, so that its caller can give the locks back, load it with
# `load_random` and start again. Nothing has been drawn or changed then, but for the key that
# `with_random` hands over.
LOAD = object()


def lacks_random() -> bool:
    """Whether numpy.random is still to be loaded, which takes about 5 ms."""
    return "random" not in vars(np)


def load_random() -> None:
    load_first(_load_random)


def with_random(program, call, *args):
    """`call(*args)` again after a LOAD. A shot that had drawn its key by then takes that one."""
    try:
        load_random()
        return call(*args)
    finally:
        program.__dict__.pop("_given_key", None)


def _load_random() -> None:
    import numpy.random  # noqa: F401


def _same_draw(draw, stock) -> bool:
    """A fresh binding of a stock method is fine. Never ask a replacement how it compares."""
    kind = type(draw)
    if kind is not type(stock):
        return False
    if kind is MethodType:
        # Method equality can call __eq__ on a user-provided callable bound to the generator.
        return draw.__self__ is stock.__self__ and draw.__func__ is stock.__func__
    # A built-in wrapper compares the function and bound receiver in C.
    return kind is BuiltinMethodType and draw == stock


def _own_outcomes() -> bool:
    """Whether the outcomes of a tableau shot come from Python's own global generator, and nobody replaced it."""
    return (outcome_generator() is random and stock_getrandbits(measurement_outcome) is not None
            and _same_draw(random.random, _PYTHON_DRAWS[0]) and _same_draw(random.uniform, _PYTHON_DRAWS[1])
            and _same_draw(random.randint, _PYTHON_DRAWS[2]) and _same_draw(random.getrandbits, _PYTHON_DRAWS[3]))


def _own_generators() -> bool:
    """Whether the noise of a tableau shot comes from Python's and NumPy's own global generators, and nobody replaced them."""
    # Keep NumPy's random module lazy even if the object engine is imported to read a circuit.
    if lacks_random():
        load_random()       # for a caller that has not looked at LOAD
    draws = np.random
    own = draws.mtrand._rand
    # Before get_bit_generator there was no way to set another one.
    kind = getattr(draws, "get_bit_generator", None)
    return (_own_outcomes()
            and _same_draw(draws.uniform, own.uniform) and _same_draw(draws.randint, own.randint)
            and (kind is None or type(kind()) is draws.MT19937))


def _table_of(params, qudits: int, q: int):
    """The bounds and powers of a noise gate with a table (NoiseTable of noisy_shot.hpp), or None if the older ways take it."""
    try:
        if params.get("pauli_probs") is not None:
            sampler = pauli_table_sampler(params["pauli_probs"], q, qudits)
            cumulative, powers, uniform = sampler.cumulative, sampler.exponents, sampler.uniform
        elif qudits == 2:
            p = np.asarray(params["prob_dist"], dtype=float).reshape(-1)
            if p.size != q ** 4:
                return None
            np.random.RandomState(0).choice(p.size, p=p)        # raises for what isn't a distribution
            cumulative = p.cumsum()
            cumulative /= cumulative[-1]
            powers, uniform = np.stack(np.unravel_index(np.arange(p.size), (q,) * 4), axis=1), False
        else:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    if len(cumulative) == 0:        # a table without entries still draws its number
        cumulative, powers = np.zeros(1), np.zeros((1, 2 * qudits), np.int64)
    # u < c for u = k / 2^53 is k < ceil(2^53 c).
    bounds = np.ceil(np.ldexp(cumulative, 53)).astype(np.uint64)
    padded = np.zeros((len(bounds), 4), np.uint32)
    padded[:, :2 * qudits] = powers
    return bounds.tobytes(), padded.tobytes(), bool(uniform)


def noisy_records(core, objects=()):
    """
    One shot with noise, by the draws of a tableau shot of sdim 2.0, for the tests against it: `row()` is the array that
    `Program(circuit).sample_measurements(1, method="tableau")` gives, `arrays()` and `results(...)` have the qudits and flags.
    Python's `random` and NumPy's global generator are left as that shot leaves them. The object keeps the errors, so a
    `LazyTableau` with it as `records` makes the tableau at the end of the shot when that is read. `objects` are those of the
    HeldCircuit, for noise with a table. None, with nothing drawn, where the older ways have to run.
    """
    noise = core.has_noise()
    if not _is_prime_dimension(core.dimension) or not (_own_generators() if noise else _own_outcomes()):
        return None
    if not noise:       # NumPy's generator isn't read, and loading it takes some ms
        return core.noisy_shot(_PYTHON_BYTES, _PYTHON_BYTES, [], _backend.native_isa(), getrandbits=_PYTHON_DRAWS[3])
    tables = []
    if objects:
        tables = [None] * len(objects)
        for slot, qudits in core.tables():
            tables[slot] = _table_of(objects[slot], qudits, core.dimension)
    return core.noisy_shot(_PYTHON_BYTES, np.random.mtrand._rand.bytes, tables, _backend.native_isa())


def tableau_shot(circuit, initial):
    """
    (LazyTableau, records) of a shot of `noisy_records` from the default tableau `initial`, for a circuit whose gates have been
    checked. None, with nothing drawn, where the older ways have to run.
    """
    unread = getattr(circuit.__dict__.get("operations"), "unread", None)
    if unread is not None and (kept := unread[0].__dict__.get("shot_arrays")) is not None:
        core = unread[1][0]
        if (core.num_qudits == circuit.num_qudits == initial.num_qudits and core.dimension == circuit.dimension == initial.dimension
                and (ran := tableau_runner.flat_shot(kept[0], initial, True, kept[1])) is not None):
            return ran
    if not (tableau_runner._NATIVE_RUN and tableau_runner.JIT_ENABLED and tableau_runner._BIT_ROWS):
        return None
    held = held_core(circuit)
    if held is None or (held[0].num_qudits, held[0].dimension) != (initial.num_qudits, initial.dimension):
        return None
    if unread is not None and unread[1] is held and _keeps_shot_arrays(unread):
        return tableau_shot(circuit, initial)
    lazy = tableau_runner.LazyTableau.after(initial)
    if lazy is None or (records := noisy_records(*held[:2])) is None:
        return None
    if "left_out" not in held[2]:
        held[2]["left_out"] = records.left_out()
    lazy.records = records
    return lazy, records


def _keeps_shot_arrays(unread) -> bool:
    """
    Makes the arrays of a noiseless circuit that has only been read as an object, once, if its tableau shots take less time with them.
    At q = 2 the object runs these shots as fast without arrays.
    Not for the first shot, which costs less without them and shows how many operations of repeated rounds are left out. They stay
    with the function that reads the store, so they go when it is read.
    """
    core, _, known = unread[1]
    if core.dimension == 2 or "left_out" not in known or "shot_arrays" in known:
        return False
    arrays = None if core.has_noise() or not core.worth_arrays(known["left_out"], 2) else arrays_of(unread)
    known["shot_arrays"] = arrays is not None
    if arrays is None:
        return False
    from .program import _records_needed_cached

    unread[0].shot_arrays = arrays, _records_needed_cached
    return True


def first_row(program, dtype, bit_packed: bool, reset_columns: bool = True, locked: bool = False):
    """
    The array of `Program.sample_measurements(1)` for the first call of a program with one circuit at a prime q, or None for a call
    that a plan has to answer, with nothing drawn. The row and the draws are those of `few_records` of sdim._measurement_records,
    which makes a plan for many shots first. The second call makes it. Call it with the program's lock. `locked` says that the
    caller has that of the circuit too, which a circuit needs that has not only been read from a text. NotLoaded of
    sdim._circuit_object goes to the caller, who loads the module once it has given the locks back. A pair (seed, core) is for
    `planned_row`, for a shot with many random outcomes.
    """
    state = program.__dict__
    if ("_first_row" in state or "_record_plan" in state or "_record_refused" in state or type(dtype) not in (type, str)
            or type(bit_packed) is not bool):
        return None
    initial, circuits = state.get("initial_tableau"), program.circuits
    if type(initial) is not PendingIdentity or type(circuits) is not list or len(circuits) != 1:
        return None
    circuit, q = circuits[0], initial.dimension
    store = operations_of(circuit) if type(circuit) is Circuit else None
    if type(store) is not _OperationStore or store.closed or circuit.dimension != q or not _is_prime_dimension(q) or bit_packed and q != 2:
        return None
    unread = store.unread       # which another thread may take away
    if unread is not None:
        core = unread[1][0]
    elif not locked or len(store.rows) >> 5 > _MOST_ROWS or store.odd or store.exposed():
        return None
    elif q == 2 and len(store.rows) >> 5 > 1 << 12 and not store.pending and _backend._native().store_has_gate(
            store, _measurement_records._NOISE_BYTES) is False:
        return None         # a dense one has a faster way without an object
    else:
        held = held_core(circuit, True)
        if held is None:
            return None
        core = held[0]
    if core.num_qudits != initial.num_qudits or core.dimension != q or program._tableau_size() != (initial.num_qudits, q):
        return None
    wide = dtype is np.int64 and not bit_packed
    if not wide:
        dtype = _sample_dtype(dtype, q)
    state["_first_row"] = True      # also after a None, which can take as long as a shot
    native, isa, row = _backend._native(), _backend.native_isa(), None
    if unread is not None and q == 2 and not core.has_noise():      # in less time than `shot_row`, and for longer circuits, without noise
        records, forms = _measurement_records, _form_shots
        limits = (_frame_forward._LONG, forms.MOST_WORK, *forms._MOST_TERMS, records._MOST_REACHED, records._FEWEST_QUDITS, records._PROBED,
                  records._PROBED_PER)
        row = native.text_row(core, limits, isa, _frame_forward._draw_seed, lacks_random(), wide, reset_columns)
    if row is None and core.totals()[0] <= _frame_forward._LONG:
        row = native.shot_row(core, _ways(q), isa, _frame_forward._draw_seed, wide or q > 256, reset_columns)
    if row is None:
        return None
    if type(row) is int:
        return row, core
    return _left(program, core, row, dtype, bit_packed)


def planned_row(program, seed: int, core, dtype, bit_packed: bool, reset_columns: bool):
    """
    The array that `first_row` began with the draw `seed` and left since a plan takes less time. A circuit that has changed
    since then, and one that gets no plan, have the whole shot. Call it with the locks of the program and its circuits.
    """
    records, circuits, plan = _measurement_records, program.circuits, None
    n, q = core.num_qudits, core.dimension
    if type(circuits) is list and len(circuits) == 1 and type(program.__dict__.get("initial_tableau")) is PendingIdentity:
        try:
            held = held_core(circuits[0], True)
            if held is not None and held[0] is core and program._tableau_size() == (n, q):
                plan = records._kept_plan(program, circuits, n, q, None, reset_columns, True)
        except NotLoaded:       # for another circuit
            pass
    dtype = np.dtype(np.uint8) if bit_packed else np.dtype(dtype) if dtype is np.int64 else _sample_dtype(dtype, q)
    if plan is None:
        row = _backend._native().shot_row(core, _ways(q), _backend.native_isa(), seed, dtype == np.int64 or q > 256, reset_columns)
        return _left(program, core, row, dtype, bit_packed)
    key = records._seed_key(seed)
    records._leave(program, plan, None)
    plan.expect(1)
    out = _backend.output_empty((1, plan.packed_width if bit_packed else plan.columns), dtype)
    plan.fill(key, 0, out, bit_packed)
    return out


def _left(program, core, row, dtype, bit_packed: bool):
    """The row of a shot in the format of the call, with the shot without noise that the call leaves."""
    state = program.__dict__
    state.update(_pending_reference=PendingShot(core, program._reference_seed()), _reference_records=None, _measurement_results=None,
                 _stabilizer_tableau=None)
    state.pop("_lazy_tableau", None)
    return np.packbits(row, axis=1, bitorder="little") if bit_packed else row if dtype is np.int64 else row.astype(dtype, copy=False)


# `shot_row` takes at most this many operations.
_MOST_ROWS = 1 << 15


@lru_cache(maxsize=64)
def _ways(q: int) -> tuple:
    forward = _frame_forward
    return forward._plain_rate, forward._slow_count, *forward._digits(q), forward.rules.MAX_BLOCK_WORK


MEASURE_RESET = 1000        # the row of MR in circuit_core.hpp, an M and a RESET for each qudit in turn


class PendingShot(PendingFrame):
    """The reference shot of a call on an object, which later changes of the circuit don't reach."""

    def __init__(self, core, seed: int):
        self.core, self.seed, self.initial = core, seed, None

    plan = property(lambda self: self)

    n = property(lambda self: self.core.num_qudits)
    q = property(lambda self: self.core.dimension)

    @property
    def size(self):
        return self.core.num_qudits, self.core.dimension

    def circuit(self):
        """The circuit without its noise and its detectors."""
        core = self.core

        def add(to, first, end):
            while first < end:
                gate, *rest = core.row(first)
                first += 1
                if gate == -1:
                    rounds, body, _ = rest
                    one = Circuit(core.num_qudits, core.dimension)
                    add(one, first, first + body)
                    for _ in range(rounds):
                        to += one
                    first += body
                elif gate == MEASURE_RESET:
                    for qudit in rest[1]:
                        to.add_gate("M", qudit)
                        to.add_gate("RESET", qudit)
                elif 1 <= gate <= 16:
                    words = rest[1]
                    to.add_gates(_NAMES[gate], *((words[::2], words[1::2]) if 9 <= gate <= 13 else (words,)))
                elif gate == 22:
                    to.add_gates("MUL", rest[1], a=rest[4])

        out = Circuit(core.num_qudits, core.dimension)
        add(out, 0, core.rows())
        return out
