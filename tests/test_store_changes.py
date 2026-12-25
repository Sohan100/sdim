"""
Something uses a circuit before each line of circuit.py that a change or read of the same circuit runs, as a
signal handler can.  Each circuit must have the calls of the one or the other order of the two.

    python tests/test_store_changes.py          every operation on every circuit, some minutes
    python tests/test_store_changes.py 0 4      the first of four parts of that

A test run takes each line of each operation, but with some of the handlers and on some of the circuits.  With
SDIM_STORE_CHANGES_FULL=1 it takes far more of them, about half an hour on one core.
"""
import dis
import functools
import inspect
import itertools
import linecache
import os
import random
import signal
import sys
import time

import pytest

import sdim.circuit as module
from sdim import Circuit, _ancilla, _backend
from sdim.circuit import _OperationStore
from sdim.stim_io import from_stim

# The first append stores the extension in the list that a test here replaces.
Circuit(1, 2).add_gate("H", 0)


def _written_out(operations):
    """The calls of a circuit's operations, without a change of a store: of a copy of its arrays."""
    if type(operations) is _OperationStore:
        copy = _OperationStore()
        for name in ("rows", "qudits", "targets", "terms", "term_ends", "heads", "params", "pending", "odd"):
            setattr(copy, name, getattr(operations, name).copy())
        copy.params = [dict(p) if type(p) is dict else p for p in copy.params]
        copy.folded = operations.folded
        operations = copy.instructions()
    return tuple([(op.gate_name, op.qudit_index, op.target_index, str(op.params)) for op in operations])


def _calls(circuit):
    return _written_out(circuit.__dict__["operations"])


def _in_arrays(circuit, calls):
    """Whether what the compile passes read has these calls too.  Also of a copy, which starts from the arrays."""
    for store in (circuit.__dict__["operations"], circuit.copy().__dict__["operations"]):
        if type(store) is not _OperationStore:
            continue
        arrays = store.block_arrays()
        if arrays is None:                          # a qudit that the arrays do not hold
            continue
        _, gates, kinds, params, size, qudits, targets, ends = arrays
        names, found, start = {block[2]: block[6] for block in store._tuples()}, [], 0
        for block, end in enumerate(ends):
            for k in range(start, end):
                found.append((names[gates[block]], int(qudits[k]) if kinds[block] & 1 else None,
                              int(targets[k]) if kinds[block] & 2 else None, str(params[block])))
            start = end
        if tuple(found) != tuple([(name.upper(), *rest) for name, *rest in calls]) or size != len(calls):
            return False
    return True


def _stim():
    return from_stim("REPEAT 5 {\nH 0\nM 0\n}\nM 0\n")


def _stim_nested():
    return from_stim("H 0\nREPEAT 2 {\nM 0 1\nREPEAT 3 {\nCX 0 1\nM 1\nDETECTOR rec[-1] rec[-2]\n}\n"
                     "X_ERROR(0.25) 1\n}\nDETECTOR rec[-1]\n")


def _plain():
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("N1", 1, prob=0.125, noise_channel="d")
    circuit.add_gate("X", 2 ** 70)                  # a call that the arrays do not hold
    circuit.add_gate("M", [0, 1])
    return circuit


def _held():
    """_plain without the call that the arrays do not hold."""
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("N1", 1, prob=0.125, noise_channel="d")
    circuit.add_gate("M", [0, 1])
    circuit = circuit + _piece()
    circuit *= 2
    circuit.add_gate("CNOT", 0, 1)
    return circuit


def _joined():
    circuit = _plain() + _piece()
    circuit += _plain()
    circuit.add_gate("P", 1)
    return circuit


def _looped():
    circuit = _joined() * 3
    circuit.add_gate("CNOT", 0, 1)
    return circuit


def _read_before(make):
    def made():
        circuit = make()
        circuit.__dict__["operations"].count()      # its loops are written out, and kept
        circuit.add_gate("P", 0)
        return circuit
    made.__name__ = make.__name__ + "_read"
    return made


def _empty():
    return Circuit(2, 2)


def _piece():
    circuit = Circuit(3, 2)     # wider than the others
    circuit.add_gate("P", 0)
    circuit.add_gate("N1", 0, prob=0.5, noise_channel="d")
    return circuit


def _late():
    circuit = Circuit(4, 2)
    circuit.add_gate("X", 1)
    circuit.add_gate("M", 1)
    return circuit


def _twice():
    circuit = _joined()
    circuit += _piece()                             # the next one makes a loop
    return circuit


def _with_ancilla(more):
    def made():
        return from_stim("MPP X0*X1\nM 0\nMPP Z0*Z1\n" + more)
    made.__name__ = "_ancilla" + ("_loop" if more else "")
    return made


CIRCUITS = {make.__name__.strip("_"): make for make in (
    _stim, _stim_nested, _plain, _held, _joined, _looped, _twice, _read_before(_stim), _read_before(_looped), _empty,
    _with_ancilla(""), _with_ancilla("REPEAT 3 {\nMPP X0*X1\n}\n"))}


def _iadd(circuit):
    circuit += _piece_of[0]


def _imul(circuit):
    circuit *= 2


def _join(circuit):
    if not store_of(circuit).join(store_of(_piece_of[0]).share()):
        circuit.operations.extend(_piece_of[0].operations)      # as Circuit.__iadd__ does


def _clear(circuit):
    circuit.operations.clear()


def store_of(circuit):
    return circuit.__dict__["operations"]


def _state(circuit):
    """The calls, the number of qudits and the ancilla.  It makes the instructions."""
    return _calls(circuit), circuit.num_qudits, _ancilla.ancilla_of(circuit)


_piece_of = [None]
# What is done: the work, the calls of its result (or None) and of the circuit afterwards, given those of the circuit.
OPERATIONS = {
    "copy": (lambda c: c.copy(), lambda a, p: a, lambda a, p: a),
    "sum": (lambda c: c + _piece_of[0], lambda a, p: a + p, lambda a, p: a),
    "sum_behind": (lambda c: _piece_of[0] + c, lambda a, p: p + a, lambda a, p: a),
    "product": (lambda c: c * 3, lambda a, p: 3 * a, lambda a, p: a),
    "iadd": (_iadd, None, lambda a, p: a + p),
    "imul": (_imul, None, lambda a, p: 2 * a),
    "cover": (lambda c: store_of(c)._cover() and None, None, lambda a, p: a),
    "join": (_join, None, lambda a, p: a + p),
    "count": (lambda c: store_of(c).count(), None, lambda a, p: a),
    "text": (lambda c: str(store_of(c)), None, lambda a, p: a),
    "arrays": (lambda c: store_of(c).block_arrays() and None, None, lambda a, p: a),
    "runs_gate": (lambda c: store_of(c).runs_gate({29}) and None, None, lambda a, p: a),
    "gate": (lambda c: c.add_gate("P", 0), None, None),
    "list": (lambda c: list(c.operations), lambda a, p: a, lambda a, p: a),
    "clear": (_clear, None, None),
}
OF_A_STORE = ("cover", "join", "count", "text", "arrays", "runs_gate")
HANDLERS = ("read", "copy", "join", "gate", "list", "arrays", "product")
# The same with an exception of its own afterwards, and one that only raises.
RAISING = ("raise", *[name + " raise" for name in HANDLERS])
FULL = os.environ.get("SDIM_STORE_CHANGES_FULL", "0") != "0"
# In the short form a handler has one of so many lines, at most as many as there are handlers, which have the rest.
EVERY = {"native": 3, "python": 7}
# And where a test goes on from line to line, it takes so many at a time.
STEP = 1 if FULL else 3


def _before_first(*case):
    """What a test's line number starts from, so that with STEP added its cases begin at different lines."""
    return 1 - STEP + sum(len(str(part)) for part in case) % STEP


class _Stop(Exception):
    """What a handler raises here."""


def _act(handler, circuit):
    """What a handler does with a circuit, and what it gets from it."""
    store = store_of(circuit)
    if handler == "read":
        return str(store) if type(store) is _OperationStore else str(circuit)
    if handler == "copy":
        return circuit.copy()
    if handler == "product":
        return circuit * 2
    if handler == "join":
        circuit.__iadd__(_late())
    elif handler == "gate":
        circuit.add_gate("X", 0)
    elif handler == "list":
        circuit.operations
    elif handler and type(store) is _OperationStore:
        store.block_arrays()
    return None


def free_module_locks(line):
    """
    Gives back a lock of sdim.circuit that an exception of a trace function has left held on the way out of its
    `with`, where no signal handler runs.  This thread would not notice, and those of a later test would wait forever.
    """
    for lock in module._FORK_MODULE_LOCKS:
        while lock._is_owned():
            assert line.startswith("with ") or " with " in line, line
            lock.release()


@pytest.fixture(autouse=True)
def nothing_stays_handled():
    before = sys.exception()
    yield
    assert sys.exception() is before


_CATCHES = {}


def _catches(frame):
    """
    Whether the frame is at the first or the last step of an except block.  No signal handler runs there, and an
    exception raised there would leave the caught one in sys.exception() for good.
    """
    code = frame.f_code
    if code not in _CATCHES:
        _CATCHES[code] = {step.offset for step in dis.get_instructions(code) if step.opname in ("PUSH_EXC_INFO", "POP_EXCEPT")}
    return frame.f_lasti in _CATCHES[code]


def _at_line(number, act, work, files=(module.__file__,)):
    """Runs work() with act() before the line `number` that circuit.py runs in it.  (the line or None, the result)"""
    seen, line = [0], [None]

    def trace(frame, event, _):
        if frame.f_code.co_filename not in files:
            return None
        if event == "line" and not _catches(frame):
            seen[0] += 1
            if seen[0] == number:
                line[0] = f"{frame.f_lineno} {linecache.getline(module.__file__, frame.f_lineno).strip()[:100]}"
                sys.settrace(None)
                act()
        return trace
    old = sys.gettrace()
    sys.settrace(trace)
    try:
        made = work()
    finally:
        sys.settrace(old)
        free_module_locks(line[0] or "")
    return line[0], made


def _check(make, operation, handler, step=1, first=1, viewed=False, numbers=None):
    """
    The number of lines, and those before which `handler` gave a circuit other calls than it should have.  With
    `viewed` something views the rows meanwhile, so that they can't grow in their place.  With `numbers` only the
    lines of these numbers, where one behind the last line is no error.
    """
    raises = handler.endswith("raise")
    handler = handler.removesuffix("raise").strip()
    work, result, after = OPERATIONS[operation]
    base, piece, late, gate = _calls(make()), _calls(_piece()), _calls(_late()), ()
    apart = "_ancilla" in make().__dict__       # its calls move to another qudit next to a wider circuit
    alone = make()
    _piece_of[0] = _piece()
    work(alone)
    if after is None:           # what the operation adds, or all gone
        end = _calls(alone)
        done = (lambda a, p: a + end[len(base):]) if operation == "gate" else None
    else:
        done = after
        assert apart or _calls(alone) == after(base, piece)
    if handler == "gate":
        one = Circuit(2, 2)
        one.add_gate("X", 0)
        gate = _calls(one)
    more = {"join": late, "gate": gate}.get(handler, ())
    results = {result(a, piece) for a in (base, base + more)} if result else None
    if operation == "sum_behind":
        results = {piece + a for a in (base, base + more)}
    if operation == "count":        # of calls, not of operations
        rows = store_of(make()).count()
        results = {rows, rows + {"join": 2, "gate": 1}.get(handler, 0)}
    if done is None:
        finals = {(), more}
    else:
        finals = {done(base + more, piece), done(base, piece) + more}
    # The states that the one or the other order leaves, and those of what the operation returns.
    states, made_states = set(), set()
    for order in ("work", "act work", "work act") + (("", "act") if raises else ()):
        circuit, _piece_of[0], made = make(), _piece(), None
        for step_of in order.split():
            if step_of == "work" and (type(store_of(circuit)) is _OperationStore or operation not in OF_A_STORE):
                made = work(circuit)
            elif step_of == "work":
                if operation == "join":
                    circuit.operations.extend(_piece_of[0].operations)
            else:
                _act(handler, circuit)
        states.add(_state(circuit))
        if type(made) is Circuit:
            made_states.add(_state(made))
    if apart:
        finals = {calls for calls, _, _ in states}
        results = {calls for calls, _, _ in made_states} if result else None
    # What the handler can find: the circuit before or after the operation, or its list without all of its calls.
    wrong, number = [], first
    for number in itertools.count(first, step) if numbers is None else numbers:
        circuit, taken = make(), []
        _piece_of[0] = _piece()
        view = memoryview(store_of(circuit).rows) if viewed else None

        def act():
            taken.append(_act(handler, circuit))
            if raises:
                raise _Stop
        try:
            line, made = _at_line(number, act, lambda: work(circuit))
            raised = False
        except _Stop as error:
            line, made, raised = _line_of(error), None, True
        if view is not None:
            view.release()
        if line is None:
            break
        now = _calls(circuit)
        # An exception comes out, and leaves the calls as they were before or after the operation.
        good = (now in finals or raised and now == base + more) and raises == raised and _in_arrays(circuit, now)
        good = good and _calls(circuit * 2) == 2 * now and _calls(circuit) == now
        if results is not None and not raised:
            got = made if type(made) is int else _written_out(made) if type(made) is list else _calls(made)
            good = good and (got in results or apart and type(made) is not Circuit) and (type(made) is not Circuit or _in_arrays(made, got))
        if handler in ("copy", "product"):
            times, got = 1 + (handler == "product"), _calls(taken[0])
            good = good and got in {times * base, times * finals_of(base, piece, done)} and _in_arrays(taken[0], got)
        elif handler == "read":
            good = good and taken[0].count("\n") + bool(taken[0]) in {_operations(base), _operations(finals_of(base, piece, done))}
        good = good and _calls(_piece_of[0]) == piece and _state(circuit) in states
        if type(made) is Circuit:
            good = good and _state(made) in made_states
        if not good:
            wrong.append((number, line, len(base), len(now)))
    return number - 1, wrong


@functools.cache
def _places(python, operation, names):
    """
    For each line of circuit.py that an operation runs, in order, where: the circuit and the number of the line there,
    of the first and of the last time in each circuit.  `python` is only for the cache.
    """
    places = {}
    for name in names:
        circuit, first, last, number = CIRCUITS[name](), {}, {}, 0
        _piece_of[0] = _piece()

        def trace(frame, event, _):
            nonlocal number
            if frame.f_code.co_filename != module.__file__:
                return None
            if event == "line" and not _catches(frame):
                number += 1
                first.setdefault(frame.f_lineno, number)
                last[frame.f_lineno] = number
            return trace
        old = sys.gettrace()
        sys.settrace(trace)
        try:
            OPERATIONS[operation][0](circuit)
        finally:
            sys.settrace(old)
        for line in first:
            places.setdefault(line, []).extend((name, number) for number in sorted({first[line], last[line]}))
    return [places[line] for line in sorted(places)]


def _check_some(mode, operation, handler, names=tuple(CIRCUITS), viewed=False):
    """
    _check before some of the lines.  The handlers share the lines of an operation, so that all of them together have
    each line that it runs, and change the circuit from line to line.
    """
    every, turn, chosen = EVERY[mode], (HANDLERS + RAISING).index(handler), {}
    for k, places in enumerate(_places(mode == "python", operation, names)):
        if k % every == turn % every:
            name, number = places[(k // every + turn) % len(places)]
            chosen.setdefault(name, []).append(number)
    for name, numbers in chosen.items():
        lines, wrong = _check(CIRCUITS[name], operation, handler, viewed=viewed, numbers=numbers)
        assert not wrong, name


def _line_of(error):
    trace, line = error.__traceback__, None
    while trace is not None:
        if trace.tb_frame.f_code.co_filename == module.__file__:
            line = f"{trace.tb_lineno} {linecache.getline(module.__file__, trace.tb_lineno).strip()[:100]}"
        trace = trace.tb_next
    return line or "?"


def finals_of(base, piece, done):
    return () if done is None else done(base, piece)


def _operations(calls):
    return len(calls)


@pytest.fixture(params=["native", "python"])
def mode(request, monkeypatch):
    if request.param == "native" and module._NATIVE_STORE[0] is None:
        pytest.skip("needs the C++ extension")
    if request.param == "python":
        monkeypatch.setattr(module, "_NATIVE_STORE", [None])
        monkeypatch.setattr(module, "_append_known", module._no_append_known)
    monkeypatch.setattr(module, "_SMALL_CALLS", -1)
    return request.param


@pytest.mark.parametrize("handler", RAISING)
@pytest.mark.parametrize("operation", OPERATIONS)
def test_an_exception_at_every_line_goes_out(mode, operation, handler):
    if not FULL:
        return _check_some(mode, operation, handler)
    names = list(CIRCUITS)
    for k, name in enumerate(names):
        lines, wrong = _check(CIRCUITS[name], operation, handler, 11, 1 + (3 * k + len(operation) + len(handler)) % 11)
        assert not wrong, name


@pytest.mark.parametrize("handler", HANDLERS + ("raise", "gate raise"))
@pytest.mark.parametrize("operation", ["join", "iadd", "gate"])
def test_rows_that_something_views(mode, operation, handler):
    if not FULL:
        return _check_some(mode, operation, handler, ("plain", "held", "joined"), viewed=True)
    for name in ("plain", "held", "joined"):
        lines, wrong = _check(CIRCUITS[name], operation, handler, viewed=True)
        assert not wrong, name


def _lines_back():
    """The lines of _take_behind from its first `except` to the one that takes back the rows and nodes."""
    lines, first = inspect.getsourcelines(_OperationStore._take_behind)
    names = [text.strip() for text in lines]
    last = max(k for k, name in enumerate(names) if name.startswith("else: del self.nodes[past]"))
    return range(first + names.index("except BufferError:"), first + last + 1)


_WAY_BACK = _lines_back()


def test_no_handler_before_the_way_back():
    """Only `cut` is called there, which is C++, and nothing jumps back."""
    code = [step for step in dis.get_instructions(_OperationStore._take_behind)
            if step.positions.lineno in _WAY_BACK and step.opname not in ("RESUME", "NOP")]
    calls = [step for step in code if step.opname.startswith("CALL") and "INTRINSIC" not in step.opname]
    assert len(calls) == 1 and not [step for step in code if "BACKWARD" in step.opname]
    assert [step for step in code if step.argval == "cut"]


@pytest.mark.parametrize("handler", HANDLERS)
def test_a_join_that_fails_half_way(mode, handler, monkeypatch):
    """
    An error in the last line of a join, as out of memory, with a use of the circuit before each line.  Not
    between the error and the call that takes back what the line has done: a signal handler runs after a call, at the
    start of a function or at a jump back, and test_no_handler_before_the_way_back sees that there is none.  The
    lines after that call, which take the entries out of the dicts, have a use of the circuit before them too.
    """
    lines, first = inspect.getsourcelines(_OperationStore._take_behind)
    loops = {first + k for k, text in enumerate(lines) if text.strip().startswith(("for table, key in", "for key, value in"))}
    take, base, late, piece = _OperationStore._take_behind, _calls(_held()), _calls(_late()), None
    one = Circuit(2, 2)
    one.add_gate("X", 0)
    after = {"join": late, "gate": _calls(one)}.get(handler, ())
    held, wrong, skipped, number, line, seen = None, [], [], 0, "", set()

    def take_behind(store, tail, *args, **given):
        if store is held:
            tail.joined = [5]               # no dict takes it, after the rows and nodes have grown
        return take(store, tail, *args, **given)
    monkeypatch.setattr(_OperationStore, "_take_behind", take_behind)
    while line is not None:
        number, circuit, piece = number + 1, _held(), _held()
        held, nodes = store_of(circuit), store_of(piece).share()

        def work():
            try:
                assert held.join(nodes) is False and handler == "list"      # a list takes no nodes
            except TypeError:
                pass

        def act():
            nonlocal held
            frame = sys._getframe(1).f_locals["frame"]
            if frame.f_code is take.__code__ and frame.f_lineno in _WAY_BACK:
                skipped.append(number)
                return
            if frame.f_code is take.__code__:
                seen.add(frame.f_lineno)
            store, held = held, None        # the handler's own join is a good one
            _act(handler, circuit)
            held = store
        line, _ = _at_line(number, act, work)
        now, held = _calls(circuit), None
        good = now == base + (after if line is not None and number not in skipped else ()) and _in_arrays(circuit, now)
        circuit.add_gate("X", 0)
        circuit += piece
        now += _calls(one) + _calls(piece)
        good = good and _calls(circuit) == now and _in_arrays(circuit, now) and _operations(circuit.operations) == len(now)
        if not good:
            wrong.append((number, line))
    assert number > 10 and skipped and not wrong
    assert len(loops) == 2 and loops <= seen


def test_the_same_nodes_joined_while_a_join_is_taken_back(mode, monkeypatch):
    """What a signal handler joins stays whole when the join that it has interrupted takes the same entries back."""
    take, piece, hit = _OperationStore._take_behind, _held(), 0
    failing = None

    def take_behind(store, tail, *args, **given):
        if store is failing:
            tail.joined = [*tail.joined, 5]
        return take(store, tail, *args, **given)
    monkeypatch.setattr(_OperationStore, "_take_behind", take_behind)
    line, number = "", 0
    while line is not None:
        number, circuit = number + 1, _plain()
        base, store, nodes, acted = _calls(circuit), store_of(circuit), store_of(piece).share(), False
        failing = store

        def act():
            nonlocal failing, acted
            frame = sys._getframe(1).f_locals["frame"]
            if frame.f_code is take.__code__ and frame.f_lineno > _WAY_BACK[-1]:
                failing, acted = None, True
                assert store.join(nodes)
                failing = store

        def work():
            with pytest.raises(TypeError):
                store.join(nodes)
        line, _ = _at_line(number, act, work)
        failing, hit = None, hit + acted
        inside = {id(node) for node in store.nodes if type(node) is module._Shared}
        assert inside <= set(store.leaves) and (acted or inside == set(store.leaves)), line      # one more does no harm
        now = base + (_calls(piece) if acted else ())
        assert _calls(circuit) == now and _in_arrays(circuit, now), line
    assert hit > 3


class _Half:
    """The `joined` of a tail, which a dict takes whole before the error."""
    def __init__(self, table):
        self.table = table

    def __iter__(self):
        return iter(self.table)

    def __getitem__(self, key):
        if key is None:
            raise MemoryError
        return self.table[key]

    def keys(self):
        return [*self.table, None]


def _after_a_failed_join(monkeypatch, make, change):
    """
    Lets a join fail behind its entries in `joined`, with change(circuit) before each line after the cut in turn.  For
    each: the line, the circuit before and after, and the circuit whose nodes were joined.
    """
    take, failing, line, number = _OperationStore._take_behind, None, "", 0

    def take_behind(store, tail, *args, **given):
        if store is failing and args:       # with nodes, so not where the store packs calls of its own
            tail.joined = _Half(tail.joined)
        return take(store, tail, *args, **given)
    monkeypatch.setattr(_OperationStore, "_take_behind", take_behind)
    while line is not None:
        number, (circuit, more), acted = number + 1, make(), False
        base, store, nodes = _calls(circuit), store_of(circuit), store_of(more).share()
        failing, views = store, [memoryview(store.terms), memoryview(store.term_ends)]

        def act():
            nonlocal failing, acted
            frame = sys._getframe(1).f_locals["frame"]
            if frame.f_code is take.__code__ and frame.f_lineno > _WAY_BACK[-1]:
                failing, acted = None, True
                change(circuit)

        def work():
            with pytest.raises(MemoryError):
                store.join(nodes)
        line, _ = _at_line(number, act, work)
        failing = None
        del views
        if acted:
            yield line, base, circuit, more


SUMS = "M 0 1\nDETECTOR(%d) rec[-1]\nDETECTOR(%d) rec[-1] rec[-2]\n"


def _with_sums():
    return from_stim(SUMS % (1, 2)), from_stim("H 0\n" + SUMS % (3, 4))


def _with_sums_joined():
    """A circuit that has the nodes of the other one between two others."""
    circuit, more = _with_sums()
    circuit += more
    circuit += from_stim("X 0\n" + SUMS % (5, 6))
    return circuit, more


def test_an_entry_that_stays_after_a_failed_join_is_whole(mode, monkeypatch):
    """A gate that a signal handler adds keeps the join from taking its entries back."""
    one, hit = Circuit(2, 2), 0
    one.add_gate("X", 0)
    for line, base, circuit, more in _after_a_failed_join(monkeypatch, _with_sums, lambda circuit: circuit.add_gate("X", 0)):
        store = store_of(circuit)
        assert set(store.joined) <= set(store.leaves), line
        circuit += more
        now = base + _calls(one) + _calls(more)
        assert _in_arrays(circuit, now) and _calls(circuit) == now, line
        hit += 1
    assert hit > 3


def test_no_old_entry_comes_back_without_its_node(mode, monkeypatch):
    """`_keep` lets the nodes go, and another one can get the id of one of them."""
    hit = 0
    for line, base, circuit, more in _after_a_failed_join(monkeypatch, _with_sums_joined, lambda circuit: store_of(circuit)._keep(0)):
        store = store_of(circuit)
        assert set(store.joined) <= set(store.leaves), line
        circuit += more
        now = base + _calls(more)
        assert _in_arrays(circuit, now) and _calls(circuit) == now, line
        hit += "self.joined[key] = value" in line
    assert hit


@pytest.mark.parametrize("again", [False, True])
def test_the_width_of_a_join_that_a_handler_has_finished_stays(again, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the C++ extension")
    more, other, make, calls = from_stim("X 4\nM 4", 2), from_stim("Z 0", 2), module._store_from, []
    other += more                       # the node of `more` keeps arrays alone now, of which Python makes a store
    node, = store_of(more).nodes
    assert type(node._store) is tuple
    circuit = Circuit(2, 2)

    def store_from(arrays):
        if not calls:
            calls.append(1)
            if again:
                circuit.__iadd__(more)
            raise KeyboardInterrupt
        return make(arrays)
    monkeypatch.setattr(module, "_store_from", store_from)
    with pytest.raises(KeyboardInterrupt):
        circuit += more
    assert calls and _calls(circuit) == (_calls(more) if again else ())
    assert circuit.num_qudits == (5 if again else 2)


@pytest.mark.parametrize("handler", ["join", "gate raise", "join raise"])
@pytest.mark.parametrize("operation", [name for name in OPERATIONS if name not in OF_A_STORE])
def test_small_circuits_at_every_line(operation, handler):
    """With _SMALL_CALLS as it is, where the lists of small circuits are joined."""
    for name in ("empty", "plain", "ancilla"):
        lines, wrong = _check(CIRCUITS[name], operation, handler, 3)
        assert not wrong, name


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
@pytest.mark.parametrize("operation", ["iadd", "imul"])
def test_an_exception_of_a_signal_handler_goes_out(mode, operation):
    text = "REPEAT 2 {\n" + "M 0\nDETECTOR rec[-1]\n" * 200 + "}\nM 0\n"
    piece = from_stim("H 0\n" + "M 0\n" * 60)

    def work(circuit):
        if operation == "imul":
            circuit *= 3
        else:
            circuit += piece

    def handler(*_):
        came[0] += 1
        raise _Stop
    came, raised, spread = [0], 0, random.Random(1)
    after = 3 * 801 if operation == "imul" else 801 + 61
    old = signal.signal(signal.SIGALRM, handler)
    try:
        for _ in range(300):
            circuit = from_stim(text)
            try:
                signal.setitimer(signal.ITIMER_REAL, spread.uniform(1e-6, 2e-4))
                work(circuit)
                time.sleep(0.05)
            except _Stop:
                raised += 1
            signal.setitimer(signal.ITIMER_REAL, 0)
            assert raised == came[0]
            store = store_of(circuit)
            assert len(store) in (801, after) and store.readers == 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@pytest.mark.parametrize("change", ["join", "gate", "product"])
@pytest.mark.parametrize("body", ["held", "stim_nested"])
def test_a_circuit_is_used_after_an_exception(mode, change, body):
    """What a change has written when an exception stops it counts for nothing in the reads and changes that follow."""
    def gates(count, first):
        circuit = Circuit(2, 2)
        for k in range(count):
            circuit.add_gate("HPX"[k % 3], (first + k) % 2)
            if k % 4 == 1:
                circuit.add_gate("CNOT", 0, 1)
        return circuit

    def work():
        if change == "join":
            circuit.__iadd__(other)
        elif change == "gate":
            circuit.add_gates("H", [0, 1, 1])
        else:
            circuit.__imul__(2)

    def stop():
        raise _Stop
    start, late, number, line = CIRCUITS[body]() * 3, gates(7, 1), _before_first(mode, change, body), ""
    before, more = _calls(start), _calls(late)
    one = Circuit(2, 2)
    one.add_gate("X", 1)
    done = start.copy()
    circuit, other = done, gates(16, 0)
    work()
    done = _calls(done)
    while line is not None:
        number += STEP
        circuit, other = start.copy(), gates(16, 0)
        str(store_of(circuit))
        try:
            line, _ = _at_line(number, stop, work)
        except _Stop:
            pass
        now = _calls(circuit)
        assert now in (before, done), number
        str(store_of(circuit))
        circuit.add_gate("X", 1)
        circuit += late
        assert _calls(circuit) == now + _calls(one) + more and _in_arrays(circuit, _calls(circuit)), number
        assert _calls(circuit * 2) == 2 * _calls(circuit), number
    assert number > 1


@pytest.mark.parametrize("change", ["mpp", "wider", "data", "gate", "double"])
@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize("as_list", [True, False])
def test_the_mark_of_a_product_while_calls_come(mode, change, in_place, as_list):
    """A handler adds calls to a circuit with an ancilla while it is repeated: the mark fits the calls."""
    def make():
        circuit = from_stim("H 0 1\nMPP X0*X1\nM 0\n")
        if as_list:
            circuit.operations
        return circuit

    def act(circuit):
        if change == "mpp":
            circuit += from_stim("MPP Z0*Z1\nM 1\n")
        elif change == "wider":
            circuit += _late()
        elif change == "double":
            circuit *= 2
        else:
            circuit.add_gate("X", 2 if change == "data" else 0)

    def repeat(circuit):
        if in_place:
            circuit *= 3
            return circuit
        return circuit * 3
    good, wrong, number, line = set(), [], _before_first(change, in_place, as_list), ""
    for early in (True, False):
        circuit = make()
        if early:
            act(circuit)
        made = repeat(circuit)
        if not early:
            act(circuit)
        good.add((_state(circuit), _state(made)))
    while line is not None:
        number, circuit = number + STEP, make()
        line, made = _at_line(number, lambda: act(circuit), lambda: repeat(circuit), (module.__file__, _ancilla.__file__))
        if line is None:
            break
        if (_state(circuit), _state(made)) not in good:
            wrong.append((number, line, _state(circuit)[1:], _state(made)[1:]))
    assert number > 20 and not wrong


@pytest.mark.parametrize("work", ["product", "imul", "sum", "sum_behind", "iadd"])
@pytest.mark.parametrize("again", [True, False])
@pytest.mark.parametrize("as_list", [True, False])
def test_a_handler_takes_the_mark_away(mode, work, again, as_list):
    """It uses the ancilla as data, joins, and with `again` joins a circuit that brings the next ancilla."""
    def make():
        circuit = from_stim("H 0 1\nMPP X0*X1\nM 0\n")
        if as_list:
            circuit.operations
        return circuit

    def act(circuit):
        circuit.add_gate("X", 2)
        circuit += _late()
        if again:
            circuit += from_stim("MPP Z0*Z1\n")

    def result(circuit):
        if work == "imul":
            circuit *= 3
        elif work == "iadd":
            circuit += piece
        else:
            return {"product": lambda: circuit * 3, "sum": lambda: circuit + piece, "sum_behind": lambda: piece + circuit}[work]()
        return circuit
    for piece in (_late(), from_stim("MPP Z0*Z1\nMPP X0*X1\n"))[:1 if work in ("product", "imul") else 2]:
        good, number, line = set(), _before_first(work, again, as_list), ""
        for early in (True, False):
            circuit = make()
            if early:
                act(circuit)
            made = result(circuit)
            if not early:
                act(circuit)
            good.add((_state(circuit), _state(made)))
        while line is not None:
            number, circuit = number + STEP, make()
            line, made = _at_line(number, lambda: act(circuit), lambda: result(circuit), (module.__file__, _ancilla.__file__))
            assert line is None or (_state(circuit), _state(made)) in good, (number, line)
        assert number > 20


@pytest.mark.parametrize("handler", ["join", "gate", "list"])
@pytest.mark.parametrize("loops", [True, False])
def test_a_snapshot_has_the_calls_of_its_version(mode, loops, handler):
    for name in ("held", "joined", "stim_nested"):
        number, line = 0, ""
        while line is not None:
            number, circuit = number + 1, CIRCUITS[name]()
            circuit *= 3
            store = store_of(circuit)
            store.block_arrays()                # writes the loops out, and keeps them apart
            line, made = _at_line(number, lambda: _act(handler, circuit), store.folded_store if loops else store.written_store)
            assert made.folded <= loops and not made.pending, (number, line)
            if made.version == store.version:       # calls may have come behind the others since then
                calls = _written_out(made)
                assert calls == _written_out(store)[:len(calls)], (number, line)
        assert number > 5


def test_a_read_is_no_change(mode):
    circuit = _held()
    store = store_of(circuit)
    store._packed()
    seen = store.version, store.layout
    kept = store[1].params
    store.params_list(2)
    store._tuples()
    assert (store.version, store.layout) == seen and store[1].params is kept


def test_reads_do_not_hold_up_a_product(mode, monkeypatch):
    """Another call gets its dict each time that `*=` works out its result."""
    circuit = Circuit(2, 2)
    for k in range(20):
        circuit.add_gate("P", k % 2)
    store, rows_of, works = store_of(circuit), module._node_rows, []
    before = _calls(circuit)
    store._cover()

    def counted(nodes):
        if len(works) < 20:
            works.append(store._params(len(works)))
        return rows_of(nodes)
    monkeypatch.setattr(module, "_node_rows", counted)
    circuit *= 3
    monkeypatch.undo()
    assert len(works) == 1 and _calls(circuit) == 3 * before


@pytest.mark.parametrize("handler", HANDLERS)
@pytest.mark.parametrize("operation", OPERATIONS)
def test_a_circuit_is_used_at_every_line(mode, operation, handler):
    if not FULL:
        return _check_some(mode, operation, handler)
    names = list(CIRCUITS)
    # Every third line of each circuit, another third for the next one: all are run by the main program below.
    for k, name in enumerate(names):
        lines, wrong = _check(CIRCUITS[name], operation, handler, 3, 1 + (k + len(operation) + len(handler)) % 3)
        assert not wrong, name


@pytest.mark.parametrize("use", ["copy", "sum", "product"])
def test_the_error_model_of_a_copy(mode, use):
    from sdim.dem import DetectorErrorModel
    text = "REPEAT 3 {\nX_ERROR(0.125) 0 1\nREPEAT 2 {\nCX 0 1\nMR 1\nDETECTOR rec[-1]\n}\n}\nM 0\nDETECTOR rec[-1]\n"

    def made(circuit):
        return {"copy": circuit.copy, "sum": lambda: circuit + from_stim("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\n"),
                "product": lambda: circuit * 2}[use]()
    want, number = str(DetectorErrorModel.from_circuit(made(from_stim(text)))), 0
    while True:
        number += 1
        circuit = from_stim(text)
        line, new = _at_line(number, lambda: str(store_of(circuit)), lambda: made(circuit))
        if line is None:
            break
        assert str(DetectorErrorModel.from_circuit(new)) == want, line
    assert number > 50


@pytest.mark.parametrize("name", CIRCUITS)
def test_a_folded_store_stays_as_it_is(mode, name):
    for change in ("read", "gate", "piece", "again", "list", "keep"):
        circuit = CIRCUITS[name]()
        store = store_of(circuit)
        written = CIRCUITS[name]().__dict__["operations"].written_store()
        assert not written.folded and not written.pending and _written_out(written) == _calls(circuit)
        taken, calls = store.folded_store(), _calls(circuit)
        assert taken is not store and _written_out(taken) == calls
        assert taken.version == store.version and taken.folded == any(
            gate == -1 for gate, *_ in module._ROW.iter_unpack(bytes(taken.rows)))
        if change == "read":
            store.count()
        elif change == "gate":
            circuit.add_gate("X", 0)
        elif change == "list":
            circuit.operations
        elif change == "keep" and len(store):
            store._keep(0)
        else:
            for _ in range(1 if change == "piece" else 4):
                circuit += _piece()
        if _calls(circuit) != calls:
            assert (taken.version, len(taken.rows)) != (store.version, len(store.rows))
        assert _written_out(taken) == calls


def test_the_lock_of_a_held_store(mode):
    store = store_of(_looped())

    def work(value):
        assert store.lock._is_owned() and store.readers == 1
        if value:
            raise KeyboardInterrupt
        return 5
    assert store.held(work, 0) == 5
    with pytest.raises(KeyboardInterrupt):
        store.held(work, 1)
    assert not store.lock._is_owned() and store.readers == 0


@pytest.mark.parametrize("read", [False, True])
def test_the_count_of_a_product_is_read_once(mode, read):
    class Count:
        value = 1

        def __index__(self):
            self.value += 1
            return self.value
    for product in (lambda c: c * Count(), lambda c: c.__imul__(Count())):
        circuit = Circuit(2, 2)
        circuit.add_gate("H", 0)
        if read:
            circuit.operations
        assert len(product(circuit).operations) == 2


@pytest.mark.parametrize("read", [False, True])
def test_a_count_that_no_list_takes(mode, read):
    for product in (lambda c: c * (sys.maxsize + 1), lambda c: c.__imul__(sys.maxsize + 1)):
        circuit = Circuit(2, 2)
        if read:
            circuit.operations
        with pytest.raises(OverflowError):
            product(circuit)


@pytest.mark.parametrize("handler", HANDLERS)
@pytest.mark.parametrize("name", ["plain", "joined", "looped", "stim"])
def test_has_gate_while_a_handler_uses_the_circuit(mode, name, handler):
    """The handler can move the calls from where they wait to the arrays, between the reads of the two."""
    for gate, wanted in (("T", True), ("CCZ", False)):
        for number in itertools.count(1 if FULL else 1 + (len(name) + len(handler)) % 5, 1 if FULL else 5):
            circuit = CIRCUITS[name]()
            circuit.add_gate("T", 0)
            line, found = _at_line(number, lambda: _act(handler, circuit), lambda: module.has_gate(circuit, frozenset([gate])))
            assert found == wanted, line
            if line is None:
                break
        assert number > 5


if __name__ == "__main__":
    bad = total = 0
    native = module._NATIVE_STORE[0]
    module._SMALL_CALLS = -1
    part, parts = map(int, sys.argv[1:3]) if len(sys.argv) > 2 else (0, 1)
    for python in ([False, True] if native is not None else [True]):
        if python:
            module._NATIVE_STORE = [None]
            module._append_known = module._no_append_known
        for operation, handler, name in itertools.islice(itertools.product(OPERATIONS, HANDLERS + RAISING, CIRCUITS), part, None, parts):
            try:
                lines, wrong = _check(CIRCUITS[name], operation, handler)
            except Exception as error:
                import traceback
                lines, wrong = 0, [repr(error)[:150], traceback.format_exc().splitlines()[-3].strip()]
            total, bad = total + lines, bad + len(wrong)
            if wrong:
                print("python" if python else "native", operation, handler, name, lines, len(wrong), wrong[:2], flush=True)
    print(total, "lines,", bad, "wrong")
    sys.exit(bad > 0)
