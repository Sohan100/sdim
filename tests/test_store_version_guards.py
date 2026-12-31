"""Interrupt store updates at publication or rollback, then compare with serial edits."""
from functools import partial
import inspect
import sys
from types import SimpleNamespace

import pytest

import sdim.circuit as module
from sdim import Circuit
from sdim.circuit import _OperationStore


def _store(circuit):
    return circuit.__dict__["operations"]


def _append(circuit, gate="Z", qudit=0):
    circuit.add_gate(gate, qudit)
    # Even on the Python path the handler leaves no pending calls for the
    # caller to notice instead of checking the version.
    _store(circuit)._pack()


def _circuit(gate="H"):
    circuit = Circuit(2, 2)
    if gate:
        _append(circuit, gate)
    return circuit


def _calls(store):
    # Unfold a copy, so observing one result cannot change the other.
    assert not store.pending
    return tuple((op.gate_name, op.qudit_index) for op in store._clone().instructions())


def _race(store, method, statement, change, work, interrupt, *, rollback=False, previous=False, tail=False):
    """Run the change just before the write, or just after a failed operation. With `tail` the method runs on a tail of the store."""
    if not interrupt:
        if rollback:
            work()
            return change()
        change()
        return work()

    # Find the work the check protects, independently of the condition itself.
    lines, first = inspect.getsourcelines(method)
    line, = (first + i for i, text in enumerate(lines) if statement in text)
    if previous:
        line -= 1
    hit = False

    def trace(frame, event, arg):
        nonlocal hit
        if frame.f_code is not method.__code__:
            return None
        if not hit and event == "line" and frame.f_lineno == line and (
                frame.f_locals["self"].behind[0] if tail else frame.f_locals["self"]) is store:
            hit = True
            before = store.version
            change()
            assert store.version != before
        return trace

    saved = sys.gettrace()
    sys.settrace(trace)
    try:
        result = work()
    finally:
        sys.settrace(saved)
    assert hit, (method.__name__, statement)
    return result


@pytest.mark.parametrize("case", ["first", "append", "empty", "make loop", "extend loop"])
def test_join_keeps_the_intervening_call_and_width(case):
    def run(interrupt):
        circuit = _circuit(None if case == "first" else "H")
        store = _store(circuit)
        own = store.share()
        nodes = _store(_circuit("X")).share()
        change = partial(_append, circuit)
        method = _OperationStore._join_now
        if case == "first":
            method, statement = _OperationStore._start, "self.rows, self.odd, self.qudits"
        elif case == "append":
            method, statement = _OperationStore._take_behind, "self.rows += more"
        elif case == "empty":
            # Joining an empty wider circuit must not shrink a still wider join.
            change = partial(store.join, nodes, circuit.__dict__, 5)
            nodes, statement = (), ': fields["num_qudits"] = wide; return True'
        else:
            nodes = own
            if case == "extend loop":
                assert store.join(nodes)
                statement = "held[-1] = loop"
            else:
                statement = "= loops, odd, kept"
        join = partial(store.join, nodes, circuit.__dict__, 3)
        assert _race(store, method, statement, change, join, interrupt)
        assert store.covered * 32 == len(store.rows)
        return circuit.num_qudits, _calls(store)

    assert run(True) == run(False)


@pytest.mark.parametrize("case", ["close", "refold", "folded view", "repeat", "write out", "keep", "number"])
def test_edit_during_a_change_of_rows(case):
    def run(interrupt):
        circuit = _circuit(None if case == "close" else "H")
        store = _store(circuit)
        change = partial(_append, circuit)
        if case == "close":
            store._open_loop(2)
            _append(circuit, "H")
            method, statement, work = _OperationStore._close_loop_now, "rows[place] = body", store._close_loop
        elif case == "repeat":
            assert store.share()
            method, statement, work = _OperationStore._repeat_now, "fields |= marks", partial(store.repeat, 2)
        elif case == "number":
            # Zero is the number for a row without an observable.
            method = _OperationStore._number_now
            statement, work = "self.rows, self.version, self.short =", partial(store._number, {0: 0})
        elif case == "keep":
            other, = _store(_circuit("X"))._tuples()
            change = partial(store.repeat, 2)
            method, statement, work = _OperationStore._keep_now, "odd[row] = block", partial(store._keep, 0, other)
        else:
            assert store.repeat(2)
            if case == "write out":
                method, statement, work = _OperationStore._written_out, "= (kept, self.qudits", store._unfold
            else:
                store._unfold()
                if case == "refold":
                    method, statement, work = _OperationStore._refold_now, "= None, rows, qudits", store._refold
                else:
                    method, statement, work = _OperationStore._folded_now, "return store if", store._folded
        result = _race(store, method, statement, change, work, interrupt)
        return _calls(store), _calls(result) if case == "folded view" else None

    assert run(True) == run(False)


@pytest.mark.parametrize("case", ["publish", "already covered", "share"])
def test_the_shared_nodes_include_the_new_row(case):
    def run(interrupt):
        circuit = _circuit()
        store = _store(circuit)
        if case == "publish":
            method, statement, work = _OperationStore._cover_now, "self.nodes += nodes", store._cover
        elif case == "already covered":
            # Another call finished covering the rows between _cover and _change.
            assert store.share()
            method, statement = _OperationStore._cover_now, "return True if"
            work = partial(store._change, store._cover_now)
        else:
            assert store.share()
            method, statement, work = _OperationStore._share_now, "return (*self.nodes,)", store.share
        result = _race(store, method, statement, partial(_append, circuit), work, interrupt)
        assert result and store.covered * 32 == len(store.rows)
        copy = _OperationStore()
        assert copy.join(result if case == "share" else tuple(store.nodes))
        return _calls(store), _calls(copy)

    assert run(True) == run(False)


def test_viewed_rows_do_not_reset_a_newer_layout():
    def run(interrupt):
        circuit = _circuit()
        store = _store(circuit)
        assert store.share()
        nodes = _store(_circuit("X")).share()

        def replace_rows():
            assert store.repeat(2)
            store._unfold()

        # The old buffer cannot grow. The handler installs and expands a loop
        # while the join is deciding whether it still needs to copy the buffer.
        with memoryview(store.rows):
            assert _race(store, _OperationStore._take_behind, "self.rows = self.rows[:]", replace_rows,
                         partial(store.join, nodes), interrupt)
        return store.layout, _calls(store)

    assert run(True) == run(False)


@pytest.mark.parametrize("case", ["cut", "remove new", "restore old"])
def test_failed_append_does_not_undo_the_handler(case):
    def run(interrupt):
        store = _store(_circuit(None))
        first = _store(_circuit()).share()
        assert store.join(first)
        nodes = first if case == "restore old" else _store(_circuit("X")).share()
        node, = nodes
        tail = store._tail()
        assert tail._put(node, {id(node): node.store}, 0)
        # Make the first += fail before it changes any of the store's arrays.
        tail.rows = [None] * len(tail.rows)

        def fail():
            with pytest.raises(TypeError):
                store._take_behind(tail)

        if case == "restore old":
            change = partial(store._keep, 0)  # releases all shared nodes
            statement = "self.joined[key] = value"
        else:
            change = partial(store.join, nodes)
            statement = "cut(self, held, count)" if case == "cut" else "del table[key]"
        _race(store, _OperationStore._take_behind, statement, change, fail, interrupt,
              rollback=True, previous=case == "cut")
        assert set(store.joined) <= set(store.leaves)
        assert store.covered * 32 <= len(store.rows)
        return _calls(store), len(store.joined), len(store.nodes)

    assert run(True) == run(False)


@pytest.mark.parametrize("case", ["cut", "remove leaf"])
def test_failed_cover_preserves_the_nodes_of_a_later_join(case):
    def run(interrupt):
        store = _store(_circuit())
        captured = []

        class FailOnce(list):
            def __iadd__(self, nodes):
                captured.extend(nodes)
                store.nodes = []
                raise MemoryError

        store.nodes = FailOnce()

        def fail():
            with pytest.raises(MemoryError):
                store._cover()

        def join():
            # Reuse the very leaf whose entry the interrupted call would remove.
            assert store.join(tuple(captured))

        statement = "cut(self, held, covered)" if case == "cut" else "del self.leaves[key]"
        _race(store, _OperationStore._cover_now, statement, join, fail, interrupt,
              rollback=True, previous=case == "cut")
        assert module._node_leaves(store.nodes, {}) == store.leaves
        assert store.covered * 32 == len(store.rows)
        return _calls(store), len(store.nodes)

    assert run(True) == run(False)


def test_an_interrupted_unfold_does_not_send_changed_rows_to_native(monkeypatch):
    def run(interrupt):
        circuit = _circuit()
        store = _store(circuit)
        assert store.repeat(2)
        backend = module._NATIVE_STORE

        def unexpected(*args):
            pytest.fail("the handler already unfolded these rows")

        def finish():
            # Let the handler use the actual backend, including the Python fallback.
            monkeypatch.setattr(module, "_NATIVE_STORE", backend)
            store._unfold()
            _append(circuit)

        if interrupt:
            monkeypatch.setattr(module, "_NATIVE_STORE", [SimpleNamespace(store_unfold=unexpected)])
        _race(store, _OperationStore._unfold_now, "made = native.store_unfold", finish, store._unfold, interrupt)
        return _calls(store)

    assert run(True) == run(False)


def test_rows_for_a_join_do_not_go_over_the_operands_of_a_newer_call():
    def run(interrupt):
        circuit = _circuit()
        store = _store(circuit)
        nodes = _store(_circuit("X")).share()
        # The tail of the store shares its operands, so the qudit of the new call is where that of X would go.
        change = partial(_append, circuit, "Z", 1)
        assert _race(store, _OperationStore._put, "known = put(self, store, known)", change, partial(store.join, nodes), interrupt, tail=True)
        return _calls(store)

    assert run(True) == run(False) == (("H", 0), ("Z", 1), ("X", 0))


def test_a_search_for_a_gate_sees_calls_that_move_to_the_arrays(monkeypatch):
    circuit = _circuit()
    store = _store(circuit)
    with monkeypatch.context() as patch:        # a call waits when it comes before the extension is loaded
        patch.setattr(module, "_append_known", module._no_append_known)
        patch.setattr(module, "_NATIVE_STORE", [None])
        circuit.add_gate("X", 0)
    assert store.pending
    lines, first = inspect.getsourcelines(module.has_gate)
    line, = (first + i for i, text in enumerate(lines) if "for block in (" in text)
    packed = []

    def trace(frame, event, arg):
        if frame.f_code is not module.has_gate.__code__:
            return None
        if not packed and event == "line" and frame.f_lineno == line:
            packed.append(store.version)
            store._pack()       # the heads have been read, and X is not a waiting call any more
            assert not store.pending and store.version != packed[0]
        return trace

    saved = sys.gettrace()
    sys.settrace(trace)
    try:
        found = module.has_gate(circuit, {"X"})
    finally:
        sys.settrace(saved)
    assert packed and found
