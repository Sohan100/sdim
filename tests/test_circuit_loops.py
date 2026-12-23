"""
Circuits joined and repeated without their lists (`c * n`, `a + b`, `a += b`, `c *= n`, `c.copy()`): they
read as the joined lists of instructions do, with the same objects, whichever circuit is read first.
"""
import copy
import pickle
import random

import numpy as np
import pytest

import sdim.circuit as module
from sdim import Circuit, Program, _backend
from sdim.circuit import _OperationStore, operations_of
from sdim.stim_io import from_stim
from .test_circuit_store import appends, build, random_calls     # noqa: F401 (a fixture)

# The first add_gate of a process loads the C++ store into module._NATIVE_STORE, which some tests here replace.
# Loaded in one of those tests it would be lost for all later tests of the process.
Circuit(1, 2).add_gate("H", 0)

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)


@pytest.fixture(autouse=True, params=(-1, module._SMALL_CALLS), ids=("arrays", "small as lists"))
def small_calls(request, monkeypatch):
    """Every test with the arrays joined for small circuits too, and as they are by default."""
    monkeypatch.setattr(module, "_SMALL_CALLS", request.param)


def loop_text(rng):
    return (f"H 0\nM 0 1\nREPEAT {rng.randint(1, 4)} {{\nCX 0 1\nM 1\nDETECTOR rec[-1] rec[-2]\n"
            f"REPEAT {rng.randint(1, 3)} {{\nX_ERROR(0.125) 0\nM 0 0\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-3]\n}}\n}}\n"
            "DETECTOR rec[-1]\n")


def random_program(rng, q, steps):
    """
    Circuits and, for each, the list its instructions should be: tokens (a number of a call, and the round
    it was made in) that are the same exactly where the objects have to be.
    """
    circuits, tokens, fresh = [], [], iter(range(10 ** 9))

    def add(circuit, some):
        circuits.append(circuit)
        tokens.append(some)

    def start():
        if rng.random() < 0.35:
            text = loop_text(rng)
            add(from_stim(text, q), [next(fresh) for _ in from_stim(text, q).operations])
        else:
            circuit = build(q, random_calls(rng, q, rng.randint(0, 4)))
            count = len(operations_of(circuit))
            add(circuit, [next(fresh) for _ in range(count)])

    start()
    start()
    for _ in range(steps):
        pick = rng.randrange(12)
        i, j = rng.randrange(len(circuits)), rng.randrange(len(circuits))
        if len(tokens[i]) + len(tokens[j]) > 3000:
            continue
        times = rng.randint(1, 4)
        if pick < 1:
            start()
        elif pick < 3:
            add(circuits[i] * times, tokens[i] * times)
        elif pick < 5:
            add(circuits[i] + circuits[j], tokens[i] + tokens[j])
        elif pick < 7:
            for _ in range(rng.randint(1, 3)):
                more = list(tokens[j])
                circuits[i] += circuits[j]
                tokens[i] = tokens[i] + more
                if i == j:
                    break
        elif pick < 8:
            circuits[i] *= times
            tokens[i] = tokens[i] * times
        elif pick < 9:
            add(circuits[i].copy(), list(tokens[i]))
        elif pick < 10:
            circuits[i].add_gate("H", rng.randrange(3))
            tokens[i] = tokens[i] + [next(fresh)]
        elif pick < 11:
            store = operations_of(circuits[i])
            if type(store) is _OperationStore:
                assert store._packed() == store._written_rows() and not store.folded
                assert len(store) == len(tokens[i])
        elif rng.random() < 0.3:
            # Reading and changing a list: a deletion stays in this circuit.
            operations = circuits[i].operations
            if operations and rng.random() < 0.7:
                at = rng.randrange(len(operations))
                del operations[at]
                tokens[i] = tokens[i][:at] + tokens[i][at + 1:]
    return circuits, tokens


@pytest.mark.parametrize("seed", range(120))
def test_joined_circuits_read_as_joined_lists(appends, seed):   # noqa: F811
    rng = random.Random(seed)
    q = DIMENSIONS[seed % len(DIMENSIONS)]
    circuits, tokens = random_program(rng, q, 25)
    objects, seen = {}, {}
    order = list(range(len(circuits)))
    rng.shuffle(order)
    written = {}
    for i in order:
        store = operations_of(circuits[i])
        if type(store) is _OperationStore and rng.random() < 0.7:
            written[i] = str(circuits[i])
    for i in order:
        operations = circuits[i].operations
        assert len(operations) == len(tokens[i])
        for op, token in zip(operations, tokens[i]):
            assert objects.setdefault(token, op) is op and seen.setdefault(id(op), token) == token
        if i in written:
            assert written[i] == str(circuits[i]) == "\n".join(map(str, operations))


@pytest.mark.parametrize("seed", range(60))
def test_the_arrays_hold_what_the_list_holds(appends, seed):    # noqa: F811
    rng = random.Random(1000 + seed)
    q = DIMENSIONS[seed % len(DIMENSIONS)]
    circuits, _ = random_program(rng, q, 25)
    for circuit in circuits:
        store = operations_of(circuit)
        if type(store) is not _OperationStore:
            continue
        got = [(c, t, b[2], b[4], b[6], b[7]) for b in store._tuples()
               for c, t in zip(b[0], b[1] or [None] * len(b[0]))]
        again = store.folded_store()
        assert again._written_rows() == store.count()
        same = [(op.qudit_index, op.target_index, op.gate_id, op.params, op.gate_name, op.name)
                for op in circuit.operations]
        assert got == same
        if again is not store:
            assert [(c, t, b[2], b[4]) for b in again._tuples()
                    for c, t in zip(b[0], b[1] or [None] * len(b[0]))] == [x[:4] for x in same]


def test_a_product_keeps_one_body(appends, monkeypatch):     # noqa: F811
    monkeypatch.setattr(module, "_SMALL_CALLS", -1)
    circuit = Circuit(3, 3)
    circuit.add_gate("H", [0, 1])
    circuit.add_gate("M", 0)
    product = circuit * 1_000_000
    store = operations_of(product)
    assert len(store.rows) == 3 * 32 and store.folded
    total = Circuit(3, 3)
    for _ in range(1000):
        total += circuit
    assert len(operations_of(total).rows) == 3 * 32
    assert (total * 5000 + product).num_qudits == 3
    assert type(operations_of(circuit)) is _OperationStore


@pytest.mark.parametrize("first", ["c", "product"])
def test_a_changed_instruction_is_seen_by_every_circuit(first):
    circuit = Circuit(2, 3)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    product, other = circuit * 3, circuit + circuit
    Program(product).simulate()
    reader = circuit if first == "c" else product
    reader.operations[0].qudit_index = 1
    for each in (circuit, product, other):
        assert [op.qudit_index for op in each.operations[::2]] == [1] * (len(each.operations) // 2)
    result = Program(product)
    result.simulate()
    assert [m.measurement_value for row in result.measurement_results for r in row for m in r] == [0, 0, 0]


def test_a_deletion_stays_in_its_circuit():
    circuit = Circuit(2, 3)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    product = circuit * 3
    del circuit.operations[0]
    assert [op.name for op in product.operations] == ["X", "M"] * 3
    del product.operations[1]
    assert [op.name for op in circuit.operations] == ["M"]


def test_repetitions_are_taken_and_refused_as_by_a_list():
    for times in (0, -1, True, np.int64(2), 3):
        circuit = Circuit(1, 2)
        circuit.add_gate("H", 0)
        assert len((circuit * times).operations) == len([0] * times)
        assert len((times * circuit).operations if type(times) is int else [0] * times) == len([0] * times)
        circuit *= times
        assert len(circuit.operations) == len([0] * times)
    for times in (1.5, "2", None):
        circuit = Circuit(1, 2)
        circuit.add_gate("H", 0)
        with pytest.raises(TypeError, match="can't multiply sequence by non-int"):
            circuit * times
        with pytest.raises(TypeError, match="can't multiply sequence by non-int"):
            circuit *= times


def test_pickles_of_products_are_those_of_lists():
    for text in ("H 0\nM 0\n", "REPEAT 3 {\nM 0\nDETECTOR rec[-1]\n}\n"):
        made, plain = from_stim(text, 3), from_stim(text, 3)
        listed = Circuit(plain.num_qudits, 3, plain.operations * 3, plain.gate_data)
        assert pickle.dumps(made * 3) == pickle.dumps(listed)
        assert made * 3 == listed and copy.deepcopy(made * 3) == listed


def test_a_circuit_of_a_wider_register_keeps_its_indices():
    small, wide = Circuit(2, 3), Circuit(5, 3)
    small.add_gate("X", -1)
    wide.add_gate("H", 4)
    joined = small + wide
    assert joined.num_qudits == 5 and [op.qudit_index for op in joined.operations] == [-1, 4]


@pytest.mark.skipif(_backend._native() is None, reason="Python writes the loops of a text out as it reads it")
def test_a_text_with_a_loop_is_prepared_without_writing_it_out():
    circuit = from_stim("M 0\nREPEAT 1000000 {\nM 0\nDETECTOR rec[-1] rec[-2]\n}\n")
    Program(circuit)
    store = operations_of(circuit)
    assert store.folded and len(store.rows) == 4 * 32
    pairs = " ".join(map(str, range(400)))
    circuit = from_stim(f"REPEAT 1000000 {{\nCX {pairs}\nM 0\n}}\nOBSERVABLE_INCLUDE(0) rec[-1]\n")  # 200 million gates
    assert len(operations_of(circuit).rows) <= 4 * 32
    refused = from_stim("REPEAT 3 {\nT 0\n}\n")
    with pytest.raises(ValueError, match="T"):
        Program(refused)


def test_module_locks_are_free_afterwards():
    assert module._SHARED_LOCK.acquire(False)
    module._SHARED_LOCK.release()


@pytest.mark.skipif(module._NATIVE_STORE[0] is None and _backend._native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("seed", range(60))
def test_the_same_arrays_with_and_without_the_extension(monkeypatch, seed):
    def arrays():
        rng = random.Random(2000 + seed)
        circuits, _ = random_program(rng, DIMENSIONS[seed % 6], 25)
        out = []
        for circuit in circuits:
            store = operations_of(circuit)
            if type(store) is _OperationStore:
                for some in (store.folded_store(), store):
                    if some is store:
                        store._packed()
                    out.append([bytes(some.rows), bytes(some.qudits), bytes(some.targets), bytes(some.terms),
                                bytes(some.term_ends), some.params, len(some.heads), sorted(some.odd), some.covered])
        return out

    native = arrays()
    # Appends stay in C++, so that both runs start from the same arrays.
    put = _OperationStore._put_calls
    real = module._NATIVE_STORE[0]

    class Hidden:
        """sdim._native without the functions for loops."""
        store_put_calls = staticmethod(put)

        def __getattr__(self, name):
            return getattr(real, name)

    def in_python(method):
        def run(self, *args):
            with monkeypatch.context() as m:
                m.setattr(module, "_NATIVE_STORE", [None])
                return method(self, *args)
        return run

    monkeypatch.setattr(module, "_NATIVE_STORE", [Hidden()])
    for name in ("_unfold", "_slice"):
        monkeypatch.setattr(_OperationStore, name, in_python(getattr(_OperationStore, name)))
    assert arrays() == native


def _shots(program):
    random.seed(5)
    np.random.seed(5)
    return program.sample_measurements(3).tolist(), [some.tolist() for some in program.sample_detectors(2)]


@pytest.mark.parametrize("size", (3, 80))
@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_shared_instruction_changed_after_the_product_was_compiled(q, size):
    """The product runs what a circuit made from the joined list runs, before the change and after it."""
    def calls(made):
        for k in range(size):
            made.add_gate("H" if k % 5 == 0 else "X", k % 3)
            made.add_gate("M", k % 2)
        return made

    circuit, listed = calls(Circuit(3, q)), calls(Circuit(3, q))
    product, copied = circuit * 3, Circuit(3, q, list(listed.operations) * 3)
    early, early_copied = Program(product), Program(copied)
    assert _shots(early) == _shots(early_copied)
    for some in (circuit, listed):
        some.operations[1].qudit_index = 2
        some.operations[2 * size - 2].qudit_index = 2
    for one, two in ((early, early_copied), (Program(product), Program(copied)),
                     (Program(product * 2), Program(copied * 2)), (early, early_copied)):
        assert _shots(one) == _shots(two)
    assert product.operations[1] is product.operations[2 * size + 1] is circuit.operations[1]


def test_threads_that_read_the_loops_while_others_write_them_out():
    import threading
    text = "M 0\nREPEAT 40 {\nM 0 1\nDETECTOR rec[-1] rec[-3]\nREPEAT 3 {\nH 0\n}\n}\nDETECTOR rec[-1]\n"
    short = operations_of(from_stim(text)).folded_store()
    expected = bytes(short.rows), bytes(short.qudits)
    listed = [(op.name, op.qudit_index) for op in from_stim(text).operations]
    wrong = []

    def work(circuit, gate, k):
        try:
            gate.wait()
            for _ in range(5):
                store = circuit.__dict__["operations"]
                if type(store) is _OperationStore and k % 2:
                    with store:
                        some = store.folded_store()
                        if (bytes(some.rows), bytes(some.qudits)) != expected:
                            wrong.append("the loops changed")
                elif type(store) is _OperationStore and k % 4 == 0:
                    store.block_arrays()
                elif [(op.name, op.qudit_index) for op in circuit.operations] != listed:
                    wrong.append("the list differs")
        except Exception as error:
            wrong.append(repr(error))

    for _ in range(30):
        circuit, gate = from_stim(text), threading.Barrier(8)
        threads = [threading.Thread(target=work, args=(circuit, gate, k)) for k in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert wrong == []
