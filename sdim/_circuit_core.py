"""
The circuit object of the extension (native/circuit-core.md). The library takes it for .chp files and for calls of a few shots.

`HeldCircuit` holds the object with the Python values that go with it, makes the list of instructions, and keeps track of
what other circuits share. `held_of` reads a circuit into it and `circuit_of` goes back. `noiseless_shot` and `frame_shots`
run a new circuit in one call into the extension. They give the rows of `_symbol_run.one_shot` and of the forward frame
sampler for the same seed, or None for a circuit that those have to take.
"""
from __future__ import annotations

import copy
import random
import sys
from array import array
from functools import lru_cache
from threading import RLock
from types import BuiltinMethodType, MethodType

import numpy as np

from . import _backend
from . import _frame_draws as rules
from . import circuit as _circuit
from . import gatedata
from ._circuit_object import _engine_kind, arrays_of, core_of_store, held_core, ready_core  # noqa: F401
from ._lazy_jit import thread_count
from ._locks import under_lock
from ._sampling import _sample_dtype
from .pauli_channel import pauli_table_sampler
from ._prime_powers import part_seeds, prime_powers
from .gatedata import GateData, _held_params, _is_prime_dimension, _pauli_product, parse_pauli_product
from .tableau import tableau_runner
from .tableau._draws import measurement_outcome, outcome_generator, stock_getrandbits, with_private_draws

_GATE_IDS = {"I": 0, "X": 1, "X_INV": 2, "Z": 3, "Z_INV": 4, "H": 5, "H_INV": 6, "P": 7, "P_INV": 8, "CNOT": 9, "CNOT_INV": 10,
             "CZ": 11, "CZ_INV": 12, "SWAP": 13, "M": 14, "M_X": 15, "RESET": 16, "N1": 17, "N2": 18, "TICK": 21}
_ALL_IDS = {**_GATE_IDS, "DETECTOR": 19, "LOGICAL_OBSERVABLE": 20, "MUL": 22, "T": 23, "T_INV": 24, "CS": 25, "CS_INV": 26,
            "CCZ": 27, "CH": 28, "TPP": 29, "TPP_INV": 30, "SPP": 31, "SPP_INV": 32, "FEEDBACK": 33, "OUTPUT_QUBITS": 34,
            "DECISION": 35}
_NAMES = {number: name for name, number in _ALL_IDS.items()}
_MEASURE_RESET = 1000
# CoreShape of circuit_core.hpp.
_NONE, _ONE, _TWO, _RECORDS, _TERMS, _LOOP, _THREE, _PRODUCT, _FEEDBACK, _DECISION, _QUDITS = range(11)
_PAULIS = {"X": "X", "X_INV": "x", "Z": "Z", "Z_INV": "z", "Y": "Y"}
_PAULI_NAMES = {letter: name for name, letter in _PAULIS.items()}


def new_core(num_qudits: int, dimension: int):
    """An empty circuit object, or None without the extension."""
    native = _backend._native()
    return None if native is None else native._CircuitCore(num_qudits, dimension)


def core_of_text(text: str, dimension: int = 2):
    """Stim's text as a circuit object, or None for text that `sdim.stim_io.from_stim` has to read."""
    from . import stim_io       # which takes long to import
    native = _backend._native()
    if (native is None or gatedata._TAGS or stim_io._INDEX_EVERY_TEXT or isinstance(dimension, bool)
            or not _is_prime_dimension(int(dimension))):
        return None
    return native._CircuitCore.from_text(text, dimension, min(int(stim_io.MAX_INSTRUCTIONS), 2 ** 61))


def noiseless_shot(core, seed: int, shot: int = 0, resets: bool = True):
    if not _is_prime_dimension(core.dimension):
        return None
    from ._symbol_run import _check_shots

    _check_shots(seed, shot, shot + 1)
    return core.noiseless_shot(seed, shot, resets, _backend.native_isa())


_PYTHON_BYTES = random._inst.randbytes
_PYTHON_DRAWS = random._inst.random, random._inst.uniform, random._inst.randint, random._inst.getrandbits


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


def reference_records(core, seed: int):
    """
    The outcomes of every M, M_X and RESET, in the order of the circuit, of the shot without noise that a tableau gives when its outcomes
    are drawn from random.Random(seed) (with_private_draws of sdim.tableau._draws). None where the older ways have to run.
    """
    rng = random.Random(seed)
    if not _is_prime_dimension(core.dimension) or with_private_draws(rng, lambda: stock_getrandbits(measurement_outcome)) is None:
        return None
    records = core.noisy_shot(rng.randbytes, rng.randbytes, [], _backend.native_isa(), noise=False, getrandbits=rng.getrandbits)
    return None if records is None else records.row()[0]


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


def noisy_shot(core, objects=()):
    records = noisy_records(core, objects)
    return None if records is None else records.row()


def counted_records(core, seed: int, objects=()):
    """
    `noisy_records` with the counter based numbers of a 64-bit seed, and nothing drawn from a generator. The errors are those of
    shot 0 of the forward frame sampler, and the random outcomes shot 0 of the fills of docs/design/measurement-records.md.
    """
    if not _is_prime_dimension(core.dimension):
        return None
    facts = _facts(core.dimension, "auto")[2]
    records = core.counted_shot(seed, facts, None, _backend.native_isa())
    if records is not False:
        return records
    plan = _plan_of(core, objects, False)
    return None if plan is None else core.counted_shot(seed, facts, plan.native, _backend.native_isa())


def composite_records(core, seed: int, objects=()):
    """
    `counted_records` at any q, by the prime powers of q (sdim._prime_powers).  The errors are those of shot 0 of the forward
    frame sampler, drawn once mod q.  Each part has a stream of random outcomes of its own.  `P` is that of WeylTableau, so at an
    odd prime q these are not the records of `counted_records` for a circuit with a P.
    """
    q = core.dimension
    parts = [(p, e, own, _facts(p ** e, "auto")[2][4]) for (p, e), own in zip(prime_powers(q), part_seeds(q, seed))]
    facts = _facts(q, "auto")[2]
    records = core.parted_shot(seed, facts, None, parts, _backend.native_isa())
    if records is not False:
        return records
    plan = _plan_of(core, objects, False)
    return None if plan is None else core.parted_shot(seed, facts, plan.native, parts, _backend.native_isa())


def composite_reference(circuit, seed: int | None = None):
    """
    The records of a shot without noise whose random outcomes are those of sdim._prime_powers.least_outcomes, or those of its
    seeded_outcomes for a seed, from |0...0>. None if the tableau has to run it.
    """
    if _backend._native() is None or (found := any_core(circuit)) is None:
        return None
    q = circuit.dimension
    if seed is None:
        parts = [(p, e, 0, 0) for p, e in prime_powers(q)]
    else:
        parts = [(p, e, own, _facts(p ** e, "auto")[2][4]) for (p, e), own in zip(prime_powers(q), part_seeds(q, seed))]
    return found[0].parted_reference(parts, _backend.native_isa())


def _plan_of(core, objects, frames: bool):
    """
    The ForwardPlan of the object for noise with tables and large rates, whose first events need tables that Python makes. Without
    `frames` it is for the errors alone. None if ForwardPlan refuses the noise.
    """
    from ._frame_forward import ForwardPlan, _Kinds, _Unusual

    kinds = _Kinds(core.dimension)

    def kind_of(gate, channel, p, slot):
        if channel == "t":
            params = objects[slot]
        else:
            params = {"prob": p, "noise_channel": channel}
        return kinds.noise(params, gate == 18)

    native = _backend._native().FrameForward(core.num_qudits, core.dimension)
    try:
        if not core.read_kinds(native, frames, kind_of):
            return None
    except (_Unusual, IndexError):
        return None
    return ForwardPlan(core.num_qudits, core.dimension, native, None, kinds, native.counts(len(kinds.kinds)))


def in_blocks(circuit, shots: int, bit_packed: bool, table: bool) -> bool:
    """
    Whether the detectors of a call come from object_plan, in blocks of columns. `table` says whether the call has enough shots for the
    table of the arrays, which is faster for circuits that it can be made for. But a long text that nobody has read into arrays stays
    unread, as reading it takes longer than the shots.
    """
    store = _circuit.operations_of(circuit)
    if type(store) is not _circuit._OperationStore or store.closed:
        return False
    unread = store.unread
    if unread is not None:
        operations, _, _, detectors, observables = unread[1][0].totals()
    else:
        if not store.folded:
            return False            # its loops, if it had any, are written out
        if store.pending:
            store._pack()
        # Only the tuples of `odd` have the gates of its rows. The counts of the others don't need an object.
        counts = None if store.odd else _backend._native().store_counts(store)
        if counts is None:
            held = held_core(circuit)
            if held is None:
                return False
            operations, _, _, detectors, observables = held[0].totals()
        else:
            operations, detectors, observables = counts
    if operations > _MOST_WRITTEN:
        return True
    if operations > _MOST_WRITTEN_FOR_FEW and (unread or not table):
        return True
    # Few shots are packed here in place of an array of whole numbers.
    return not table and bit_packed and shots * (detectors + observables) > _MOST_UNPACKED


def object_plan(circuit, n: int, detectors: bool, blocks: bool = False):
    """
    (core, ForwardPlan) for the shots of a circuit with n qudits, or None for a circuit that the object or its frames can't take. The
    columns are the detectors and observables, or else the M, M_X and RESET outcomes. The plan stays with the object. Detectors are left
    to the arrays and their table unless the circuit is too long to write its loops out, or `blocks` (see in_blocks).
    """
    held = held_core(circuit)
    if held is None or stock_getrandbits(measurement_outcome) is None:
        return None
    core, objects, known = held
    if core.num_qudits != n or not _is_prime_dimension(core.dimension):
        return None
    # The other way compares its plan with tables that somebody could change.
    if objects and circuit.__dict__["operations"].unread is None:
        return None
    if detectors and not blocks and core.totals()[0] <= _MOST_WRITTEN:
        return None
    if "plans" not in known:
        plan = _plan_of(core, objects, True)
        if plan is not None:
            sums = copy.copy(plan)
            plan.of_core = sums.of_core = plan.of_records = True
            plan.widths, sums.widths = (plan.records, 0), core.totals()[3:]
            plan = plan, sums
        known["plans"] = plan
    plans = known["plans"]
    return None if plans is None else (core, plans[detectors])


def core_frame(core, shots: int, objects=(), drawn: bool = True):
    """
    The _CoreFrame of an object for a call of so many shots, or None where FrameForward gives up too. It has the table if the
    calls of this object have asked for enough shots, which count from this call on with `drawn`. Nobody can change `objects`.
    """
    if not _is_prime_dimension(core.dimension):
        return None
    facts = _facts(core.dimension, "auto")[2]
    frame = core.frame(shots, facts, None, 0.0, drawn)
    if frame is False and (plan := _plan_of(core, objects, True)) is not None:
        frame = core.frame(shots, facts, plan.native, plan.expected, drawn)
    return frame or None


def _is_unread(circuit) -> bool:
    """Whether the circuit has only been read from a text, as an object, and not into arrays."""
    store = _circuit.operations_of(circuit)
    return type(store) is _circuit._OperationStore and store.unread is not None


def text_frame(circuit, n: int, shots: int):
    """
    (core, _CoreFrame) for the detectors of a circuit with n qudits that has only been read from a text, or None. The arrays, which
    nobody has made yet, are not needed then.
    """
    if shots < 1 or not _is_unread(circuit):
        return None
    held = held_core(circuit)
    # Another thread can have read the text into arrays since, whose tables somebody could change.
    if held is None or not _is_unread(circuit) or held[0].num_qudits != n or held[2].get("frames") is False:
        return None
    core, objects, known = held
    frame = core_frame(core, shots, objects)
    known["frames"] = frame is not None
    return None if frame is None else (core, frame)


def counted_shot(core, seed: int, objects=()):
    records = counted_records(core, seed, objects)
    return None if records is None else records.row()


# A call of many shots writes the loops of at most this many operations out. Longer circuits run as they are.
_MOST_WRITTEN = 1 << 26
# The same for a call of few shots, and the most entries that such a call draws before it packs them. Nothing above
# 4.1 million operations was timed for it.
_MOST_WRITTEN_FOR_FEW = 1 << 22
_MOST_UNPACKED = 1 << 20


def _share_shots(draw, count: int, size: int, *facts) -> None:
    """Calls draw(first, end) for `count` shots on some threads, by the rule of ForwardShots.fill. `facts` go to _work_ns."""
    # Thread capacity matters only when the cost model can use a second
    # worker. Querying it can involve a filesystem lookup on every draw.
    _, forward = _shot_modules()
    capacity = int(forward._work_ns(count, *facts) / forward._THREAD_NS)
    if capacity <= 1 or (threads := min(thread_count(), capacity)) <= 1:
        draw(0, count)
        return
    from .dem import _run_tasks     # which takes long to import
    groups = -(-count // size)
    parts = min(4 * threads, groups)
    edges = [min(count, groups * i // parts * size) for i in range(parts + 1)]
    _run_tasks(lambda i: draw(edges[i], edges[i + 1]), parts, threads)


@lru_cache(maxsize=64)
def _facts(q: int, dtype) -> tuple:
    from ._frame_forward import _digits, _plain_rate, _slow_count

    dtype = _sample_dtype(dtype, q)
    return dtype, dtype.itemsize, (_plain_rate, _slow_count, _share_shots, *_digits(q), rules.MAX_BLOCK_WORK, _MOST_WRITTEN)


def frame_shots(core, shots: int, seed: int, dtype="auto", objects=(), fixed: bool = False, bit_packed: bool = False):
    """
    (detectors, observables) of shots 0 .. shots - 1, the rows of FrameForward for this seed. `objects` are those of the
    HeldCircuit, for noise with a table, and `fixed` says that nobody can change them. None where FrameForward gives up too, or for a detector that isn't a sum of records.
    """
    q = core.dimension
    if not _is_prime_dimension(q):
        return None
    kind, item, params = _facts(q, dtype)
    if bit_packed:
        item = 0
    if objects and not fixed:
        core = core.copy()      # which keeps the plan of this call, as the tables can be others at the next one
    out = core.frame_shots(shots, seed, kind, item, params, _backend.native_isa(), None, 0.0)
    if out is not False:
        return out
    plan = _plan_of(core, objects, True)
    out = plan and core.frame_shots(shots, seed, kind, item, params, _backend.native_isa(), plan.native, plan.expected)
    return out or None


# A call as a row, and a row as calls.


def _sum_words(expr, q: int):
    """(shape, words) of a text that is a sum of records counted from its place, or None."""
    from .dem import _LINEAR_SOURCE, _linear_terms
    if type(expr) is not str:
        return None
    if expr == "0":
        return _RECORDS, []
    if _LINEAR_SOURCE.fullmatch(expr) is None:
        return None
    terms = _linear_terms(expr, q)
    if terms is None or not terms[1]:
        return None
    needed, _, records, coefs = terms
    pairs = sorted((record - needed, coef) for record, coef in zip(records, coefs))
    if not pairs or pairs[0][0] != -needed:
        return None         # the record that is needed cancels
    if all(coef == 1 for _, coef in pairs):
        return _RECORDS, [record for record, _ in pairs]
    return _TERMS, [x for pair in pairs for x in pair]


def _row_of(gate_id: int, controls, targets, params: dict, q: int):
    """(shape, words, channel, p, factor, inverse, tag) of a call. None if the object has no form for it."""
    channel, p, factor, inverse, tag = "", 0.0, 0, 0, ""
    if gate_id in (17, 18):
        if params.get("pauli_probs") is not None or params.get("prob_dist") is not None:
            channel = "t"
        else:
            channel, p = params["noise_channel"] if gate_id == 17 else "", float(params["prob"])
    if gate_id == 22:
        factor = int(params.get("a", params.get("scalar"))) % q
        inverse = pow(factor, -1, q)
    if gate_id == 33:
        shape, words, channel = _FEEDBACK, [x for qudit in controls for x in (params["rec"], qudit)], _PAULIS[params["pauli"]]
    elif targets is not None:
        shape, words = _TWO, [x for pair in zip(controls, targets, strict=True) for x in pair]
    elif controls[0] is not None:
        shape, words = _ONE, list(controls)
    elif gate_id in (19, 20):
        shape, words = _sum_words(params.get("expr"), q) or (_NONE, [])
    elif gate_id == 27:
        shape, words = _THREE, list(params["qudits"])
    elif 29 <= gate_id <= 32:
        product = parse_pauli_product(params["pauli"], q)
        shape, words = _PRODUCT, [int(product.negated), *(x for factor_ in product.factors for x in factor_)]
    elif gate_id == 34:
        shape, words, tag = _QUDITS, list(params["qudits"]), params["name"]
    elif gate_id == 35:
        shape, words = _DECISION, [params["index"], params["rec"]]
    elif gate_id == 21:
        shape, words = _NONE, []
    else:
        return None
    return shape, words, channel, p, factor, inverse, tag


def _params_of(gate_id: int, shape: int, words, channel: str, p: float, factor: int, tag: str, q: int) -> dict:
    """The params that a row without a slot stands for."""
    if gate_id == 17:
        # Before Python 3.12 a letter made in C++ isn't the object of the literal, and a pickle would write it again. The caller
        # can have given a string of another class, such as np.str_, which can't be interned.
        return {"noise_channel": sys.intern(channel) if type(channel) is str else channel, "prob": p}
    if gate_id == 18:
        return {"prob": p}
    if gate_id == 22:
        return {"a": factor}
    if gate_id in (19, 20):
        pairs = words if shape == _TERMS else [x for record in words for x in (record, 1)]
        return _circuit._terms_params((None, None, None, None, ("expr",), (None,)), pairs)
    if shape == _THREE:
        return {"qudits": tuple(words)}
    if shape == _PRODUCT:
        factors = tuple(tuple(words[i:i + 3]) for i in range(1, len(words), 3))
        # Read back, since the calls of a product share the text that this keeps.
        return {"pauli": parse_pauli_product(_pauli_product(factors, bool(words[0]), q).text, q).text}
    if shape == _FEEDBACK:
        return {"rec": words[0], "pauli": _PAULI_NAMES[channel]}
    if shape == _DECISION:
        return {"index": words[0], "rec": words[1]}
    if shape == _QUDITS:
        return {"name": tag, "qudits": tuple(words)}
    return {}


def _same(a, b) -> bool:
    """Whether two values of params are the same, with types and the order of keys. False for types that it doesn't know."""
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a.items(), b.items()))
    if type(a) is tuple:
        return len(a) == len(b) and all(map(_same, a, b))
    if type(a) is float:
        return a.hex() == b.hex()
    return type(a) in (int, str) and a == b


def _copied(value, copies: dict):
    """
    A copy of params with the tables and arrays in them, so that a later change of `value` doesn't reach it. `copies` has the
    copies of a circuit by the id of what was copied, which it also holds. The same object then gives the same copy again, as
    long as it hasn't changed.
    """
    kind = type(value)
    if kind not in (dict, list, tuple, np.ndarray):
        return value
    known = copies.get(id(value))
    if known is not None and _unchanged(*known):
        return known[1]
    if kind is dict:
        made = {key: _copied(x, copies) for key, x in value.items()}
    elif kind is np.ndarray:
        made = value.copy(order="K")
        made.flags.writeable = value.flags.writeable
    else:
        made = kind([_copied(x, copies) for x in value])
    copies[id(value)] = value, made
    return made


def _unchanged(value, made) -> bool:
    if type(value) is not type(made):
        return False
    if type(value) is dict:
        return len(value) == len(made) and all(a is b and _unchanged(x, y) for (a, x), (b, y) in zip(value.items(), made.items()))
    if type(value) in (list, tuple):
        return len(value) == len(made) and all(map(_unchanged, value, made))
    if type(value) is np.ndarray:
        return value.dtype == made.dtype and value.shape == made.shape and value.tobytes() == made.tobytes()
    return value is made


class _Part:
    """
    Rows whose instructions belong to several circuits. `instructions` makes them once, for whichever circuit reads its list
    first. Code can change them from then on, so a circuit that holds this object is then read through its list.
    """
    __slots__ = ("_rows", "made")
    _lock = RLock()

    def __init__(self, *rows):
        self._rows, self.made = rows, None

    def instructions(self) -> list:
        return under_lock(_Part._lock, self._instructions)

    def _instructions(self):
        if self.made is None:
            self.made = _instructions(*self._rows)
            self._rows = None
        return self.made


def _node_list(nodes) -> list:
    made = []
    for node in nodes:
        made += node.instructions() if type(node) is _Part else _node_list(node[0]) * node[1]
    return made


def _any_made(nodes) -> bool:
    return any([node.made is not None if type(node) is _Part else _any_made(node[0]) for node in nodes])


def _instructions(core, gate_data, heads, objects) -> list:
    """The CircuitInstructions of all rows, sharing what those of the store share."""
    q = core.dimension

    def calls(row):
        gate_id, shape, words, channel, p, factor, slot, head, own, tag = row
        if gate_id == _MEASURE_RESET:
            return [call for qudit in words for gate in (14, 16)
                    for call in calls((gate, _ONE, [qudit], "", 0.0, 0, -1, head, own, ""))]
        size = {_THREE: 3, _FEEDBACK: 2}.get(shape)
        if size and len(words) > size and (own or shape == _THREE):
            return [call for i in range(0, len(words), size) for call in calls((*row[:2], words[i:i + size], *row[3:]))]
        table, given, name = (gate_data, None, None) if head < 0 else heads[head]
        if name is None:
            name = table.get_gate_name(gate_id)
        params = dict(objects[slot]) if slot >= 0 else _params_of(gate_id, shape, words, channel, p, factor, tag, q)
        controls = words if shape == _ONE else words[::2] if shape == _TWO else words[1::2] if shape == _FEEDBACK else (None,)
        targets = words[1::2] if shape == _TWO else None
        kind = (controls[0:1] != (None,)) | (targets is not None) << 1 | (_circuit._OWN_VALUES if own else 0)
        return [(controls, targets, gate_id, kind, params, table, (given or name).upper(), name)]

    def run(first, end):
        made = []
        while first < end:
            row = core.row(first)
            first += 1
            if row[0] != -1:
                new = _circuit._block_instructions(calls(row))
                if row[0] == 20 and row[5]:
                    for op in new:
                        op._stim_index = row[5] - 1
                made += new
                continue
            _, rounds, body, own = row
            if own:
                for _ in range(rounds):
                    made += run(first, first + body)
            else:
                made += run(first, first + body) * rounds
            first += body
        return made

    return run(0, core.rows())


class HeldCircuit:
    """
    A circuit object with what Python has to keep for it: the gate tables and names of calls that don't have the usual ones
    (`heads`) and the params that the object has no numbers for (`objects`). Rows have indices into both lists, which only
    grow. `nodes` lists what the first `covered` rows are made of when other circuits share their instructions, a _Part or a
    pair (nodes, repetitions).

    Appends, joins and copies take the lock. An engine runs `core`, which doesn't change under it.
    """
    __slots__ = ("core", "gate_data", "heads", "objects", "nodes", "covered", "lock", "_slots", "_copies", "_head_slots", "_joined")

    def __init__(self, core, gate_data=None):
        self.core = core
        self.gate_data = gate_data or GateData(core.dimension)
        self.heads, self.objects, self.nodes, self.covered, self.lock = [], [], [], 0, RLock()
        self._slots, self._copies, self._head_slots, self._joined = {}, {}, {}, {}

    def append(self, block, number: int = 0) -> bool:
        """
        Appends a call as `_OperationStore.blocks` gives it. False, with no change, if the object can't hold it: a gate that
        isn't in the usual table, a negative qudit, or a number that has no int32. `number` is the index of an observable in
        Stim's text + 1, or 0.
        """
        controls, targets, gate_id, kind, params, gate_data, gate_name, name = block
        q = self.core.dimension
        if _NAMES.get(gate_id) != name or type(params) is not dict or not controls:
            return False
        if any(type(qudit) is not int or qudit < 0 for qudit in (*(controls if kind & 1 else ()), *(targets or ()))):
            return False
        try:
            row = _row_of(gate_id, controls, targets, params, q)
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        if row is None or (gate_id in (17, 18) and row[2] not in ("", "f", "p", "d", "t")) or (number and gate_id != 20):
            return False
        if number:
            row = *row[:4], number, *row[5:]
        return under_lock(self.lock, self._append, gate_id, kind, params, gate_data, gate_name, name, row, number)

    def _append(self, gate_id, kind, params, gate_data, gate_name, name, row, number):
        head = -1
        if gate_data is not self.gate_data or gate_name != name or gate_data.get_gate_name(gate_id) is not name:
            key = (id(gate_data), gate_name, id(name))
            head = self._head_slots.get(key, len(self.heads))
            if head == len(self.heads):
                self.heads.append((gate_data, gate_name, name))
                self._head_slots[key] = head
        own = bool(kind & _circuit._OWN_VALUES)
        if self._put(gate_id, row, params, head, own):
            return True
        # A sum that reaches before the first record. It can still be right in a longer circuit.
        return gate_id in (19, 20) and self._put(gate_id, (_NONE, [], "", 0.0, number, 0, ""), params, head, own)

    def _put(self, gate_id, row, params, head, own) -> bool:
        shape, words, channel, p, factor, inverse, tag = row
        slot = -1
        if channel == "t" or not _same(params, _params_of(gate_id, shape, words, channel, p, factor, tag, self.core.dimension)):
            params = _copied(params, self._copies)
            slot = self._slots.get(id(params), len(self.objects))
            if slot == len(self.objects):
                self.objects.append(params)
                self._slots[id(params)] = slot
        try:
            self.core.append_row(gate_id, shape, words, channel, p, factor, inverse, slot, head, own, tag)
        except (IndexError, ValueError, OverflowError, RuntimeError):
            return False
        return True

    def share(self) -> tuple:
        """The nodes of the circuit, with all its rows in them from then on."""
        return under_lock(self.lock, self._share)

    def _share(self):
        rows = self.core.rows()
        if self.covered < rows:
            self.nodes.append(_Part(self.core.part(self.covered, rows), self.gate_data, self.heads, self.objects))
            self.covered = rows
        return tuple(self.nodes)

    def exposed(self) -> bool:
        """Whether code has been given instructions that this circuit shares. It may have changed them, so the list counts."""
        return _any_made(self.nodes)

    def instructions(self) -> list:
        """A new list of the instructions, which are the same objects each time and in each circuit that shares them."""
        return _node_list(self.share())

    def copy(self) -> "HeldCircuit":
        return under_lock(self.lock, self._copy)

    def _copy(self):
        nodes = self._share()
        made = HeldCircuit(self.core.copy(), self.gate_data)
        made.heads, made.objects, made.nodes, made.covered = self.heads[:], self.objects[:], list(nodes), self.covered
        made._slots, made._copies = self._slots.copy(), self._copies.copy()
        made._head_slots, made._joined = self._head_slots.copy(), self._joined.copy()
        return made

    def join(self, other: "HeldCircuit", times: int = 1) -> None:
        """Appends the calls of another circuit, or of this one, `times` in a row. Both share the instructions."""
        nodes, core, objects, count = under_lock(other.lock, other._snapshot)
        if times < 1 or not nodes:
            return
        under_lock(self.lock, self._join, nodes, core, objects, count, times)

    def _snapshot(self):
        return self._share(), self.core.copy(), self.objects, len(self.objects)

    def _join(self, nodes, core, objects, count, times):
        self._share()
        base = 0
        if objects is not self.objects:
            _, base, known = self._joined.get(id(objects), (None, 0, -1))
            if known != count:
                base = len(self.objects)
                self.objects += objects[:count]
                self._joined[id(objects)] = objects, base, count
        self.core.join_rows(core, 0, core.rows(), times, base)
        self.nodes += nodes if times == 1 else [(nodes, times)]
        self.covered = self.core.rows()


def _other_kind(gate: int, params: dict, q: int, objects: list):
    """
    _engine_kind and (shape, words, tag) for a gate that no engine runs and for a detector whose text isn't a sum. The params go
    to `objects` where the rest doesn't say them. The words of a gate with qudits of its own aren't these.
    """
    two = gate in (25, 26, 28)
    if gate in (19, 20):
        row = _NONE, [], "", 0.0, 0, 0, ""
    else:
        row = _row_of(gate, (0,) if two or gate in (23, 24, 33) else (None,), (0,) if two else None, params, q)
    if row is None:
        return None
    shape, words, channel, p, factor, inverse, tag = row
    slot = -1
    if gate in (19, 20) or not _same(params, _params_of(gate, shape, words, channel, p, factor, tag, q)):
        objects.append(params)
        slot = len(objects) - 1
    return channel, p, factor, inverse, slot, shape, words, tag


_ENGINE_PARAMS = {"prob", "noise_channel", "pauli_probs", "prob_dist", "a", "scalar", "expr"}


def core_of_chp(text: str, skip: int, declared: int, dimension: int, read_line):
    """
    (core, objects) of the text of a .chp file behind its first `skip` lines, as core_of_store gives them. `declared` is the
    number of qudits in its header, or 0. read_line(line) gives (gate name, qudits, params or None, line), and is called once
    for each kind of line, as are the checks of add_gate. None for a file that has anything else than the engines can run, such
    as a line that is refused. The way through a circuit then raises the error.
    """
    native = _backend._native()
    if native is None:
        return None
    objects: list = []

    def kind_of(line):
        name, qudits, params, _ = read_line(line)
        one = _circuit.Circuit(2, dimension)
        one.add_gate(name, *range(len(qudits)), **(params or {}))
        operations = one.operations
        if len(operations) != 1:
            return None
        op, count = operations[0], len(qudits)
        params = op.params or {}
        if not params.keys() <= _ENGINE_PARAMS:
            return None         # a tag, say, which a switch allows
        if (op.qudit_index, op.target_index) != ((None, None), (0, None), (0, 1))[count]:
            return None
        if op.gate_id in (17, 18, 22):
            kind = _engine_kind(op.gate_id, params, dimension, objects)
            return kind and (op.gate_id, kind, count)
        if op.gate_id > 22 or params.keys() - ({"expr"} if op.gate_id in (19, 20) else set()):
            return None
        return op.gate_id, ("", 0.0, 0, 0, -1), count

    try:
        core, _ = native._CircuitCore.from_chp(text, skip, declared, dimension, kind_of)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return None if core is None else (core, objects)


def any_core(circuit):
    """(core, objects) of held_core, or of held_of for a circuit whose instructions somebody has listed. None without an object."""
    if (kept := held_core(circuit)) is not None:
        return kept[:2]
    held = held_of(circuit)
    return None if held is None else (held.core, held.objects)


def framed_columns(circuit) -> int | None:
    """The detectors and observables of a circuit whose frames an earlier call has made, else None."""
    held = held_core(circuit)
    return sum(held[0].totals()[3:]) if held is not None and held[2].get("frames") else None


@lru_cache(maxsize=1)
def _shot_modules():
    # Both modules import the forward sampler. Keep the imports lazy and
    # resolve the seed function and the reference class anew on each call.
    from . import _core_reference, _frame_forward
    return _core_reference, _frame_forward


def repeat_text(circuit, store, shots, n, q, dtype, packed, more, reference_seed, calls):
    """Recheck a compiled text once for the width, block and shot decisions."""
    if (few_detectors is not _FEW_FROM_OBJECT or in_blocks is not _IN_BLOCKS
            or type(circuit) is not _circuit.Circuit or not (unread := store.unread)):
        return None
    core, objects, known = unread[1]
    if (not known.get("frames") or core.num_qudits != n or core.dimension != q or circuit.num_qudits != n
            or circuit.dimension != q or store.closed or circuit.__dict__.get("operations") is not store):
        return None
    operations, _, _, detectors, observables = core.totals()
    columns = detectors + observables
    reference, forward = _shot_modules()
    if (operations > _MOST_WRITTEN_FOR_FEW or operations > _MOST_WRITTEN
            or (packed and shots < forward._TABLE_SHOTS[q > 2] and shots * columns > _MOST_UNPACKED)
            or (more and not forward.is_small(shots, columns, dtype, packed, 0))):
        return None
    draw = forward._draw_seed
    seed = draw(calls) if draw is forward._DEFAULT_DRAW_SEED else draw()
    rows = frame_shots(core, shots, seed, dtype, objects, True, packed)
    return *rows, reference.PendingShot(core, reference_seed())


def few_detectors(circuit, shots: int, n: int, dtype, bit_packed: bool, reference_seed):
    """
    (detectors, observables, pending reference) of sdim._frame_forward.few_detectors from the object of the circuit, after a draw
    from NumPy's generator and the call reference_seed() for the seed of the reference shot. None, with nothing drawn, for a circuit that the object or its frames can't take.
    """
    held = held_core(circuit)
    if held is None:
        return None
    core, objects, known = held
    if core.num_qudits != n:
        return None
    # The other way keeps its plan of tables that somebody could change, and compares them.
    if objects and circuit.__dict__["operations"].unread is None:
        return None
    if (ready := known.get("frames")) is None:
        # Whether the frames can run doesn't depend on the seed. They stay with the object.
        ready = known["frames"] = core_frame(core, shots, objects, False) is not None
    if not ready:
        return None
    reference, forward = _shot_modules()
    rows = frame_shots(core, shots, forward._draw_seed(), dtype, objects, True, bit_packed)
    return *rows, reference.PendingShot(core, reference_seed())


_FEW_FROM_OBJECT, _IN_BLOCKS = few_detectors, in_blocks


def held_of(circuit):
    """
    The circuit as a HeldCircuit with its loops, or None if the object can't hold it. It makes instructions of its own, equal
    to those of the circuit. Operations next to each other that share a params dict share one again.
    """
    core = new_core(circuit.num_qudits, circuit.dimension) if circuit.num_qudits <= 2 ** 29 else None
    if core is None:
        return None
    held, operations = HeldCircuit(core, circuit.gate_data), _circuit.operations_of(circuit)
    if type(operations) is not _circuit._OperationStore:
        return held if all(held.append(*call) for call in _calls_of(operations)) else None
    view, ends, row = operations.folded_store(), [], 0
    if view.open_loops:
        return None
    rows = list(_circuit._ROW.iter_unpack(bytes(view.rows)))
    while row < len(rows) or ends:
        while ends and ends[-1] == row:
            core.close_loop()
            ends.pop()
        if row == len(rows):
            break
        gate_id, _, _, times, kind, body = rows[row]
        row += 1
        if gate_id != _circuit._LOOP_GATE:
            if not held.append(_call_at(view, row - 1), body):
                return None
        elif times and body:
            core.open_loop(times, not kind & _circuit._SHARED_ROUNDS)
            ends.append(row + body)
        else:
            row += body
    return held


def readable_core(circuit):
    """
    (core, objects) of a circuit for code that reads its rows, or None if no object can hold it. It is the one that the circuit
    keeps, or a new one where its operations are a list.
    """
    kept = held_core(circuit)
    if kept is not None:
        return kept[:2]
    held = held_of(circuit)
    return held and (held.core, held.objects)


def _call_at(view, row: int) -> tuple:
    """`_OperationStore._tuples` for one row of a store whose loops stay as they are."""
    if row in view.odd:
        return view.odd[row]
    _, head, end, _, kind, _ = _circuit._ROW.unpack_from(view.rows, 32 * row)
    start = _circuit._ROW.unpack_from(view.rows, 32 * row - 32)[2] if row else 0
    gate_data, gate_id, name, gate_name, _, _ = view.heads[head]
    return (array("q", view.qudits[8 * start:8 * end]).tolist() if kind & 1 else (None,),
            array("q", view.targets[8 * start:8 * end]).tolist() if kind & 2 else None,
            gate_id, kind & (3 | _circuit._OWN_VALUES), view._params(row), gate_data, gate_name.upper(), name)


_FIELDS = ["gate_data", "gate_name", "qudit_index", "target_index", "gate_id", "name", "params"]
_INDEXED = [*_FIELDS, "_stim_index"]


def _calls_of(operations):
    """The arguments of `append` for the calls of a list of instructions. A call without qudits for a list with something else in it."""
    calls, last = [], None
    for op in operations:
        number, fields = 0, list(vars(op)) if type(op) is _circuit.CircuitInstruction else ()
        if fields == _INDEXED and op.gate_id == 20 and type(op._stim_index) is int and op._stim_index >= 0:
            number, fields = op._stim_index + 1, _FIELDS
        if fields != _FIELDS:
            return [(((), None, None, 0, None, None, None, None), 0)]
        control, target = op.qudit_index, op.target_index
        kind = (control is not None) | (target is not None) << 1
        if (last is not None and kind and last[3] == kind and last[4] is op.params and last[5] is op.gate_data
                and last[6] is op.gate_name and last[2] == op.gate_id and last[7] is op.name):
            last[0].append(control)
            if kind & 2:
                last[1].append(target)
            continue
        last = ([control], [target] if kind & 2 else None, op.gate_id, kind, op.params, op.gate_data, op.gate_name, op.name)
        calls.append((last, number))
    return calls


def circuit_of(held: HeldCircuit):
    """A circuit whose list has the instructions of `held`. Its pickles are those of the circuit that `held` was read from."""
    made = _circuit.Circuit(held.core.num_qudits, held.core.dimension, None, held.gate_data)
    made.operations = held.instructions()
    return made
