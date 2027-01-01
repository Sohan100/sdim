"""The loops of a circuit as objects (sdim._repeat): walking them, appending them and their equality."""
import copy
import importlib.util
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._backend import _native
from sdim import _repeat as repeat_module
from sdim._repeat import CircuitRepeatBlock, append, append_repeat, of_lists, walk
from sdim import circuit as sdim_circuit
from sdim.circuit import CircuitInstruction, operations_of
from sdim.stim_io import from_stim, to_stim

LARGE = 2 ** 31 - 1
DIMENSIONS = (2, 3, 4, LARGE)


def calls(operations):
    return [(op.name, op.qudit_index, op.target_index,
             {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in (op.params or {}).items()})
            for op in operations]


def expanded(circuit):
    """The instructions of walk, with every block written out."""
    out = []
    for item in walk(circuit):
        if type(item) is CircuitRepeatBlock:
            out += expanded(item.body_copy()) * item.repeat_count
        else:
            out.append(item)
    return out


class Case:
    """One random circuit, built with loops and written out."""

    def __init__(self, seed, q, noise=True):
        self.rng, self.q, self.noise = random.Random(seed), q, noise
        self.records = 0
        self.loops, self.flat = Circuit(3, q), Circuit(3, q)
        self.blocks = 0
        self.fill(self.loops, [self.flat], 0, 6)

    def gate(self, circuits, *args, **kwargs):
        for circuit in circuits:
            circuit.add_gate(*args, **kwargs)

    def step(self):
        """A call of add_gate, as (arguments, keywords)."""
        rng = self.rng
        kind = rng.choice(["H", "P", "CNOT", "M", "M", "M_X", "DETECTOR", "RESET", "N1"])
        if kind == "CNOT":
            return (kind, *rng.sample(range(3), 2)), {}
        if kind in ("M", "M_X"):
            self.records += 1
        if kind == "DETECTOR":
            if not self.records:
                return ("TICK",), {}
            return (kind,), {"expr": f"rec[-{rng.randint(1, min(self.records, 4))}]"}
        if kind == "N1":
            return ((kind, rng.randrange(3)), {"prob": 0.2}) if self.noise else (("TICK",), {})
        return (kind, rng.randrange(3)), {}

    def fill(self, loops, flats, depth, length):
        """Appends the same program to `loops`, with blocks, and to the written-out circuits `flats`."""
        for _ in range(length):
            if depth < 3 and self.rng.random() < 0.25:
                times = self.rng.choice([1, 2, 3, 5])
                body = Circuit(3, self.q)
                written = Circuit(3, self.q)
                before = self.records
                self.fill(body, [written], depth + 1, self.rng.randint(0, 4))
                self.records = before + times * (self.records - before)
                append_repeat(loops, CircuitRepeatBlock(times, body))
                self.blocks += 1
                for flat in flats:
                    for _ in range(times):
                        for op in written.operations:
                            flat.add_gate(op.gate_name, op.qudit_index, op.target_index, **op.params)
            else:
                args, kwargs = self.step()
                self.gate([loops, *flats], *args, **kwargs)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_nested_blocks_are_the_written_out_circuit(q):
    blocks = 0
    for seed in range(60):
        case = Case(seed, q)
        blocks += case.blocks
        want = calls(case.flat.operations)
        assert calls(expanded(case.loops)) == want, seed
        copied = Circuit(3, q)
        for item in walk(case.loops):
            if type(item) is CircuitRepeatBlock:
                append_repeat(copied, item)
            else:
                copied.add_gate(item.gate_name, item.qudit_index, item.target_index, **item.params)
        assert list(walk(copied)) == list(walk(case.loops)), seed
        assert calls(copied.operations) == want, seed
        assert calls(case.loops.operations) == want, seed
        assert calls(walk(case.loops)) == want, seed       # once the list is made, no loops are left
    assert blocks > 30


@pytest.mark.parametrize("q", (2, 3, LARGE))
def test_samples_of_appended_blocks(q):
    for seed in range(12):
        case = Case(seed, q)
        case.gate([case.loops, case.flat], "M", 0)
        rows = []
        for circuit in (case.loops, case.flat):
            random.seed(seed)
            np.random.seed(seed)
            rows.append(Program(circuit).sample_measurements(8))
        assert np.array_equal(*rows), seed


def test_samples_of_appended_blocks_composite():
    for seed in range(20):
        case = Case(seed, 4, noise=False)
        case.gate([case.loops, case.flat], "M", 0)
        random.seed(seed)
        got = Program(case.loops).simulate(show_measurement=False)
        random.seed(seed)
        assert str(got) == str(Program(case.flat).simulate(show_measurement=False)), seed


@pytest.mark.parametrize("q", DIMENSIONS)
def test_walk_of_joined_and_repeated_circuits(q):
    for seed in range(40):
        def made():
            a, b = Case(seed, q), Case(seed + 1000, q)
            a.gate([a.loops], "M", 0)
            x = a.loops * (2 + seed % 3 * 20)
            x += b.loops
            x += b.loops
            x = (b.loops + x) * 3
            return x
        assert calls(expanded(made())) == calls(made().operations), seed


@pytest.mark.parametrize("q", (2, 3, LARGE))
def test_lookbacks_that_reach_before_a_block(q):
    def built(loop):
        first, body = Circuit(2, q), Circuit(2, q)
        first.add_gate("M", [0, 1])
        body.add_gate("N1", 0, prob=0.3)
        body.add_gate("M", [0, 1])
        body.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
        if loop:
            append_repeat(first, CircuitRepeatBlock(5, body))
        else:
            for op in [*body.operations] * 5:
                first.add_gate(op.gate_name, op.qudit_index, op.target_index, **op.params)
        return first
    rows = []
    for loop in (True, False):
        random.seed(1)
        np.random.seed(1)
        rows.append(Program(built(loop)).sample_detectors(200)[0])
    assert rows[0].any() and np.array_equal(*rows)


MEMORY = """R 0 1 2
M 1
REPEAT 6 {
    X_ERROR(0.1) 0 2
    CX 0 1 2 1
    MR 1
    DETECTOR rec[-1] rec[-2]
}
M 0 2
DETECTOR rec[-1] rec[-2] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def test_rebuilt_from_the_walk_of_a_stim_circuit():
    read = from_stim(MEMORY)
    built = Circuit(read.num_qudits, 2)
    for item in walk(read):
        if type(item) is CircuitRepeatBlock:
            append_repeat(built, item)
        else:
            built.add_gate(item.gate_name, item.qudit_index, item.target_index, **item.params)
    rows = []
    for circuit in (built, from_stim(MEMORY)):
        random.seed(2)
        np.random.seed(2)
        rows.append(Program(circuit).sample_detectors(500))
    assert rows[0][0].any()
    assert all(np.array_equal(a, b) for a, b in zip(*rows))
    assert calls(built.operations) == calls(read.operations)


def changed(rng, circuit):
    """Changes some instructions of a circuit in place."""
    operations = circuit.operations
    for op in rng.sample(operations, min(len(operations), 3)):
        if op.qudit_index is not None and op.target_index is None:
            op.qudit_index = rng.randrange(3)
        elif "expr" in op.params:
            op.params["expr"] = "rec[-1]"


STIM_ROUNDS = "M 0 1 2\nREPEAT 3 {\n H 0\n REPEAT 2 {\n  M 1\n  DETECTOR rec[-1] rec[-2]\n }\n CX 0 2\n}\n"


@pytest.mark.parametrize("q", DIMENSIONS)
def test_walk_after_changes_in_place(q):
    """The walk written out is `operations`, also after instructions were changed through another circuit."""
    looped = 0
    for seed in range(120):
        rng = random.Random(seed)
        source = from_stim(STIM_ROUNDS) if q == 2 and seed % 4 == 0 else Case(seed, q).loops
        if seed % 2:
            source = source * rng.choice([1, 2, 50])
        if not list(walk(source)):
            continue
        make = rng.choice([lambda c: c.copy(), lambda c: c * 40, lambda c: c + c, lambda c: (c * 30 + c) * 2])
        others = [make(source), make(source)]
        changed(rng, source)
        others.append(source * 30)
        for other in others:
            looped += any(type(item) is CircuitRepeatBlock for item in walk(other))
            walked = calls(expanded(other))
            assert walked == calls(other.operations), seed
        others = [make(source), make(source)]
        changed(rng, others[0])
        assert calls(expanded(others[1])) == calls(others[1].operations), seed
    assert looped > 40 or _native() is None


def test_repr_eq_and_without_noise_keep_the_loops():
    def made():
        circuit = round_of()
        circuit.add_gate("N1", 0, prob=0.1)
        append_repeat(circuit, CircuitRepeatBlock(3, round_of()))
        return circuit
    looped, flat = made(), made()
    flat.operations
    assert repr(looped) == repr(flat)
    assert looped == made() and looped == looped and looped == flat and flat == looped
    assert looped != round_of()
    assert calls(looped.without_noise().operations) == calls(flat.without_noise().operations)
    looped.copy(), looped + looped, looped * 100, str(looped)
    assert [type(item) for item in walk(looped)][-1] is CircuitRepeatBlock
    assert [type(item) for item in walk(looped.without_noise())][-1] is CircuitRepeatBlock


def test_eq_of_circuits_with_loops():
    def of(*counts):
        circuit = Circuit(2, 3)
        for count in counts:
            append_repeat(circuit, CircuitRepeatBlock(count, round_of()))
        return circuit
    assert of(10 ** 9) == of(10 ** 9) == of(10 ** 9)
    assert of(2, 3) == of(5) == of(1, 4)            # the same instructions in other loops
    assert of(2, 3) != of(2, 2) and of(5) != of(4)
    other = Circuit(2, 3)
    body = round_of()
    body.add_gate("H", 1)
    append_repeat(other, CircuitRepeatBlock(10 ** 9, body))
    changed_first = of(10 ** 9)
    assert other != changed_first and operations_of(changed_first).folded


def test_without_noise_of_a_stim_circuit():
    for text in (MEMORY, "M 0 1\nREPEAT 3 {\n X_ERROR(0.1) 0\n MPP X0*X1\n}\n"):
        looped, flat = from_stim(text), from_stim(text)
        flat.operations
        assert calls(looped.without_noise().operations) == calls(flat.without_noise().operations)
        assert getattr(looped.without_noise(), "_ancilla", None) == getattr(flat.without_noise(), "_ancilla", None)
        assert calls(looped.operations) == calls(flat.operations)


def round_of(q=3):
    body = Circuit(2, q)
    body.add_gate("H", 0)
    body.add_gate("CNOT", 0, 1)
    body.add_gate("M", [0, 1])
    body.add_gate("DETECTOR", expr="rec[-1] + rec[-3]")
    return body


@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_billion_rounds(q):
    appended = Circuit(2, q)
    appended.add_gate("M", [0, 1])
    append_repeat(appended, CircuitRepeatBlock(10 ** 9, round_of(q)))
    circuits = [appended]
    if _native() is not None:       # without it sdim writes out c * n of a circuit this small
        circuits.append(round_of(q) * 10 ** 9)
    for circuit in circuits:
        list(walk(circuit))
        took = []
        for _ in range(5):
            start = time.perf_counter()
            items = list(walk(circuit))
            took.append(time.perf_counter() - start)
        assert min(took) < 1e-3, took
        block = items[-1]
        assert block.repeat_count == 10 ** 9 and block.num_measurements == 2 * 10 ** 9
        assert calls(walk(block.body_copy())) == calls(round_of(q).operations)
        assert operations_of(circuit).folded       # nothing was written out
    nested = CircuitRepeatBlock(10 ** 9, appended)
    assert nested.num_measurements == 10 ** 9 * (2 + 2 * 10 ** 9)
    assert nested == pickle.loads(pickle.dumps(nested)) == copy.deepcopy(nested)
    assert "repeat_count=1000000000" in repr(nested)


def test_a_block_is_a_value():
    body = round_of()
    block = CircuitRepeatBlock(4, body)
    assert (block.name, block.tag, block.repeat_count, block.num_measurements) == ("REPEAT", "", 4, 8)
    assert block == CircuitRepeatBlock(4, round_of())
    assert block != CircuitRepeatBlock(5, round_of()) and block != CircuitRepeatBlock(4, round_of(), "a")
    assert block != CircuitRepeatBlock(4, round_of(5))
    # A loop is not equal to its rounds written out.
    twice = Circuit(2, 3)
    append_repeat(twice, CircuitRepeatBlock(2, body))
    written = Circuit(body.num_qudits, body.dimension, [*body.operations, *body.operations])
    assert CircuitRepeatBlock(1, twice) != CircuitRepeatBlock(1, written)
    # Neither a change of what it was made of nor of what it gave out reaches it.
    body.add_gate("X", 0)
    body.operations[0].qudit_index = 1
    given = block.body_copy()
    given.add_gate("X", 0)
    given.operations[-2].params["expr"] = "rec[-2]"
    assert block == CircuitRepeatBlock(4, round_of())
    items = list(walk(twice))
    items[0].body_copy().operations[0].qudit_index = 1
    assert list(walk(twice)) == items


def test_what_walk_yields_are_copies():
    circuit = round_of()
    for item in walk(circuit):
        item.qudit_index, item.params["new"] = 7, 1
    assert circuit == round_of()
    for item in walk(circuit):          # from the list
        item.qudit_index, item.params["new"] = 7, 1
    assert circuit == round_of()


def with_arrays():
    table = np.zeros(16)
    table[0], table[3] = 0.9, 0.1
    circuit = Circuit(2, 2)
    circuit.add_gate("N2", 0, 1, prob_dist=table)
    circuit.add_gate("N1", 0, pauli_probs={"Z": 0.1})
    append_repeat(circuit, CircuitRepeatBlock(2, round_of(2)))
    return circuit, table


@pytest.mark.parametrize("made", (False, True))
def test_arrays_in_params_are_copied(made):
    circuit, table = with_arrays()
    block = CircuitRepeatBlock(2, circuit)
    assert block == block and block == CircuitRepeatBlock(2, with_arrays()[0])
    if made:
        circuit.operations
    for item in walk(circuit):
        if type(item) is not CircuitRepeatBlock and "prob_dist" in item.params:
            item.params["prob_dist"][3] = 0.7
    assert table[3] == 0.1
    circuit.operations[0].params["prob_dist"][3] = 0.5
    assert next(walk(block.body_copy())).params["prob_dist"][3] == 0.1
    assert block != CircuitRepeatBlock(2, circuit)


@pytest.mark.parametrize("shared", (False, True))
def test_walk_shows_the_circuit_of_the_call(shared):
    circuit, _ = with_arrays()
    other = circuit.copy() if shared else None
    if shared:
        other.operations
    before = list(walk(circuit))
    items = walk(circuit)
    operations = circuit.operations if not shared else other.operations
    operations[1].params["new"] = 1
    operations[1].params["pauli_probs"].clear()
    operations[0].params["prob_dist"][3] = 0.7
    circuit.add_gate("H", 0)
    got = list(items)
    assert len(got) == len(before)
    for a, b in zip(got, before):
        if type(a) is CircuitRepeatBlock:
            assert a == b
        else:
            assert str(a.params) == str(b.params)


def test_walk_leaves_the_circuit_as_it_was():
    def made():
        circuit = round_of()
        append_repeat(circuit, CircuitRepeatBlock(3, round_of()))
        return circuit
    walked, fresh = made(), made()
    list(walk(walked))
    assert str(walked) == str(fresh)
    assert pickle.dumps(walked) == pickle.dumps(fresh)
    assert calls(walked.operations) == calls(fresh.operations)


@pytest.mark.skipif(_native() is None, reason="without the extension sdim writes out c * n of a small circuit")
def test_changed_instructions_of_shared_rounds():
    body = round_of()
    repeated = body * 10 ** 9
    body.operations[0].qudit_index = 1          # repeated shares this instruction
    start = time.perf_counter()
    (block,) = walk(repeated)
    assert time.perf_counter() - start < 1
    assert block.repeat_count == 10 ** 9
    assert next(walk(block.body_copy())).qudit_index == 1
    assert CircuitRepeatBlock(1, repeated) != CircuitRepeatBlock(1, round_of() * 10 ** 9)


def test_append_to_a_made_list():
    circuit = round_of()
    operations = circuit.operations
    append_repeat(circuit, CircuitRepeatBlock(3, round_of()))
    assert circuit.operations is operations and calls(operations) == calls(round_of().operations) * 4
    assert len({id(op) for op in operations}) == len(operations)
    rounds = [{id(op.params) for op in operations[at:at + 5]} for at in range(0, 20, 5)]
    assert not any(a & b for i, a in enumerate(rounds) for b in rounds[:i])
    with pytest.raises(OverflowError):
        append_repeat(circuit, CircuitRepeatBlock(10 ** 12, round_of()))
    assert len(circuit.operations) == 20


def test_widths_empty_bodies_and_hand_built_lists():
    narrow = Circuit(1, 3)
    append_repeat(narrow, CircuitRepeatBlock(2, round_of()))
    assert narrow.num_qudits == 2
    append_repeat(narrow, CircuitRepeatBlock(10 ** 9, Circuit(1, 3)))
    assert len(narrow.operations) == 10
    made = Circuit(1, 3, [CircuitInstruction(narrow.gate_data, "H", 0)])
    assert calls(walk(CircuitRepeatBlock(2, made).body_copy())) == [("H", 0, None, {})]


def test_refusals():
    body = round_of()
    for count in (0, -1, 2 ** 63):
        with pytest.raises(ValueError):
            CircuitRepeatBlock(count, body)
    for count, what, tag in ((1.5, body, ""), (True, body, ""), (1, [], ""), (1, body, None)):
        with pytest.raises(TypeError):
            CircuitRepeatBlock(count, what, tag)
    with pytest.raises(TypeError):
        walk(CircuitRepeatBlock(1, body))
    with pytest.raises(TypeError):
        append_repeat(body, body)
    with pytest.raises(ValueError, match="dimension"):
        append_repeat(Circuit(2, 5), CircuitRepeatBlock(1, body))
    with pytest.raises(ValueError, match="tag"):
        append_repeat(body, CircuitRepeatBlock(1, round_of(), "a"))
    assert body == round_of()


def rebuilt(circuit, inside=False):
    """The circuit made again from its walk, with `append`."""
    made = Circuit(circuit.num_qudits, circuit.dimension)
    for item in walk(circuit):
        if inside and type(item) is CircuitRepeatBlock:
            item = CircuitRepeatBlock(item.repeat_count, rebuilt(item.body_copy(), True))
        append(made, item)
    return made


def same_circuit(a, b):
    assert calls(a.operations) == calls(b.operations)
    assert a.num_qudits == b.num_qudits
    assert to_stim(a) == to_stim(b)


def stim_lines(rng, width, records, depth):
    """Stim lines that use the ancilla in several ways, and the records before and after them."""
    out = []
    for _ in range(rng.randrange(1, 5)):
        if depth and rng.random() < 0.4:
            before, count = records, rng.choice([1, 2, 3, 7])
            inner, records = stim_lines(rng, width, records, depth - 1)
            records = before + (records - before) * count
            out += ["REPEAT %d {" % count, *inner, "}"]
            continue
        one, two = rng.randrange(width), rng.sample(range(width), 2)
        with_record = ["HERALDED_ERASE(0.1) %d" % one, "M(0.1) %d" % one, "MXX(0.1) %d %d" % tuple(two),
                       "MPP X%d*Z%d" % tuple(two), "MPAD 0", "MR %d" % one, "M %d" % one]
        without = ["R %d" % one, "R %d" % width, "H %d" % one, "CX %d %d" % tuple(two),
                   "CORRELATED_ERROR(0.1) X%d Y%d" % tuple(two)]
        line = rng.choice(with_record if rng.random() < 0.3 else without)
        records += line in with_record
        out.append(line)
    return out, records


@pytest.mark.parametrize("text", ["M 0 1 2\nHERALDED_ERASE(0.1) 1", "M 0 1 2 3\nMXX(0.1) 3 0\nREPEAT 5 {\n MPAD 0\n}"])
def test_walk_and_append_keep_the_ancilla(text):
    circuit = from_stim(text)
    same_circuit(rebuilt(circuit), circuit)


def test_walk_and_append_of_random_stim_circuits():
    for seed in range(300):
        rng = random.Random(seed)
        width, count = rng.choice([3, 4]), rng.choice([1, 2, 5, 30])
        first = "\n".join(["M " + " ".join(map(str, range(width))), *stim_lines(rng, width, width, 1)[0]])
        body = "\n".join(stim_lines(rng, width, 0, 1)[0])
        circuit = from_stim(f"{first}\nREPEAT {count} {{\n{body}\n}}")
        same_circuit(rebuilt(circuit), circuit)
        same_circuit(rebuilt(circuit, inside=True), circuit)
        # A body read on its own behind another circuit, with the ancilla where `+=` puts it.
        appended, joined = from_stim(first), from_stim(first)
        append(appended, CircuitRepeatBlock(count, from_stim(body)))
        joined += from_stim(body) * count
        same_circuit(appended, joined)


def test_an_ancilla_that_is_used_moves():
    read = from_stim("MPP X0*X1\n")
    mark = read._ancilla
    wide = Circuit(mark + 1, 2)
    wide.add_gate("H", mark)
    append(wide, CircuitRepeatBlock(3, read))
    assert wide._ancilla == mark + 1 and wide.num_qudits == mark + 2
    assert wide.operations[0].qudit_index == mark
    assert all(mark not in (op.qudit_index, op.target_index) for op in wide.operations[1:])


def test_the_attribute_of_the_ancilla_stays_out_of_circuits():
    read = from_stim("MPP X0*X1\n")
    for made in (rebuilt(read), Circuit(1, 2, [CircuitInstruction(read.gate_data, "H", 0)])):
        append(made, CircuitRepeatBlock(2, read))
        assert not any("_ancilla" in vars(op) for op in made.operations)
    with pytest.raises(TypeError):
        append(Circuit(1, 2), "H 0")


class Box:
    def __init__(self):
        self.held = [1]


def test_other_values_in_params_are_copied():
    circuit = Circuit(1, 3)
    circuit.add_gate("H", 0)
    circuit.operations[0].params.update(box=Box(), seen={1})
    next(walk(circuit)).params["box"].held.append(2)
    next(walk(circuit)).params["seen"].add(2)
    assert circuit.operations[0].params["box"].held == [1] and circuit.operations[0].params["seen"] == {1}


@pytest.mark.parametrize("made", (False, True))
@pytest.mark.parametrize("qudits", ((0, 1), ([0, 2], [1, 3])))
@pytest.mark.parametrize("kind", (list, np.array))
def test_the_rounds_of_an_appended_loop_have_their_own_lists(qudits, made, kind):
    body = Circuit(4, 2)
    body.add_gate("N2", *qudits, prob_dist=kind([1 / 16] * 16))
    circuit = Circuit(4, 2)
    circuit.add_gate("H", 0)
    if made:
        circuit.operations
    append_repeat(circuit, CircuitRepeatBlock(3, body))
    first, *others = circuit.operations[1:]
    first.params["prob_dist"][3] = 9
    assert [op.params["prob_dist"][3] for op in others if op.qudit_index == first.qudit_index] == [1 / 16] * 2
    assert body.operations[0].params["prob_dist"][3] == 1 / 16


def test_a_kept_program_sees_what_is_appended():
    body = Circuit(1, 3)
    body.add_gate("X", 0)
    body.add_gate("M", 0)
    block = CircuitRepeatBlock(2, body)
    circuit = Circuit(1, 3)
    append(circuit, block)
    program = Program(circuit)

    def records():
        return [int(record.measurement_value) for record in program.simulate(shots=1)]

    assert records() == [1, 2]
    for more, expected in ((block, [1, 2, 0, 1]), (CircuitRepeatBlock(1, body), [1, 2, 0, 1, 2]),
                           (next(walk(body)), [1, 2, 0, 1, 2])):
        append(circuit, more)
        assert records() == expected


def test_every_append_raises_the_version_of_the_store():
    body = Circuit(1, 3)
    body.add_gate("X", 0)
    body.add_gate("M", 0)
    circuit = Circuit(1, 3)
    store = circuit.__dict__["operations"]
    block = CircuitRepeatBlock(2, body)
    for item in (block, block, CircuitRepeatBlock(1, body), next(walk(body))):
        seen = store.version
        append(circuit, item)
        assert store.version > seen
    assert circuit.__dict__["operations"] is store and store.made is None


@pytest.mark.parametrize("made", (False, True))
@pytest.mark.parametrize("block", (False, True))
@pytest.mark.parametrize("touched", (False, True))
def test_a_gate_of_the_caller_on_the_ancilla_moves_it_as_with_iadd(made, block, touched):
    def start():
        circuit = from_stim("M 0\nM(0.1) 0", 2)
        if touched:
            circuit.add_gate("X", 1)        # the ancilla's qudit is data from here on
        if made:
            circuit.operations
        return circuit

    appended, added = start(), start()
    other = from_stim("M(0.1) 0", 2)
    # A first append that leaves the mark holding, so that the gate below is noticed after it too.
    for circuit in (appended, added):
        circuit += Circuit(1, 2)
    if block:
        append(appended, CircuitRepeatBlock(1, other))
    else:
        for item in walk(other):
            append(appended, item)
    added += other
    assert [str(op) for op in appended.operations] == [str(op) for op in added.operations]


def test_a_gate_between_two_appends_is_noticed():
    other = from_stim("M(0.1) 0", 2)
    appended, added = from_stim("M(0.1) 0", 2), from_stim("M(0.1) 0", 2)
    for gate in ("X", None):
        for item in walk(other):
            append(appended, item)
        added += other
        if gate:
            appended.add_gate(gate, 1)
            added.add_gate(gate, 1)
    assert [str(op) for op in appended.operations] == [str(op) for op in added.operations]


def test_append_of_a_block_against_iadd_with_gates_on_the_ancilla():
    rng = random.Random(5)
    texts = ("M(0.1) 0", "M 0\nM(0.1) 1", "REPEAT 2 {\n M(0.1) 0\n}\nH 0", "MPP(0.1) X0*X1", "H 0\nCX 0 1", "M 1")
    for _ in range(150):
        first = rng.choice(texts)
        appended, added = from_stim(first, 2), from_stim(first, 2)
        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.6:
                qudit = rng.randrange(added.num_qudits)
                appended.add_gate("X", qudit)
                added.add_gate("X", qudit)
            other, count = from_stim(rng.choice(texts), 2), rng.randint(1, 3)
            append(appended, CircuitRepeatBlock(count, other))
            added += other * count
            if rng.random() < 0.6:
                qudit = rng.randrange(added.num_qudits)
                appended.add_gate("X", qudit)
                added.add_gate("X", qudit)
        assert appended.num_qudits == added.num_qudits
        assert [str(op) for op in appended.operations] == [str(op) for op in added.operations]


def test_append_of_a_block_against_iadd_with_negative_indices():
    rng = random.Random(11)
    texts = ("M(0.1) 0", "M 0\nM(0.1) 1", "REPEAT 2 {\n M(0.1) 0\n}\nH 0", "MPP(0.1) X0*X1", "H 0\nCX 0 1", "M 1")
    for _ in range(300):
        first = rng.choice(texts)
        appended, added = from_stim(first, 2), from_stim(first, 2)

        def gate(*circuits):
            qudit = -rng.randint(1, circuits[0].num_qudits)
            for circuit in circuits:
                circuit.add_gate("X", qudit)

        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.6:
                gate(appended, added)
            other, count = from_stim(rng.choice(texts), 2), rng.randint(1, 3)
            if rng.random() < 0.6:
                gate(other)
            if rng.random() < 0.3:
                appended.operations
            append_repeat(appended, CircuitRepeatBlock(count, other))
            added += other * count
            if rng.random() < 0.6:
                gate(appended, added)
        assert appended.num_qudits == added.num_qudits
        assert [str(op) for op in appended.operations] == [str(op) for op in added.operations]


def test_the_remembered_mark_with_joins_between_appends():
    """`append` against itself with nothing remembered, with `+=` of each kind and gates of the caller in between."""
    rng = random.Random(3)

    def plain(length, qudit):
        circuit = Circuit(2, 2)
        for _ in range(length):
            circuit.add_gate("H", qudit)
        return circuit

    for _ in range(150):
        seed = rng.random()
        made = []
        for forget in (False, True):
            steps = random.Random(seed)
            circuit = Circuit(1, 2) if steps.random() < 0.3 else from_stim("M(0.1) 0", 2)
            for _ in range(steps.randint(2, 7)):
                kind = steps.choice(("item", "block", "gate", "small", "long", "same", "marked"))
                if forget:
                    repeat_module._HELD = (None, None, None)
                if kind == "item":
                    for item in walk(from_stim("M(0.1) 0", 2)):
                        if forget:
                            repeat_module._HELD = (None, None, None)
                        append(circuit, item)
                elif kind == "block":
                    append(circuit, CircuitRepeatBlock(2, from_stim("M(0.1) 0", 2)))
                elif kind == "gate":
                    circuit.add_gate("X", steps.randrange(circuit.num_qudits))
                elif kind == "small":
                    circuit += plain(1, steps.randrange(2))
                elif kind == "long":
                    circuit += plain(20, steps.randrange(2))
                elif kind == "same" and len(operations_of(circuit)) < 200:
                    circuit += circuit
                elif kind == "marked":
                    circuit += from_stim("M(0.1) 0", 2)
            made.append((circuit.num_qudits, [str(op) for op in circuit.operations]))
        assert made[0] == made[1]


def _exchanges():
    spec = importlib.util.spec_from_file_location("ancilla_mark_tests", Path(__file__).with_name("test_ancilla_mark.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EXCHANGES


@pytest.mark.parametrize("made", (False, True))
@pytest.mark.parametrize("exchange", _exchanges())
def test_append_repeat_after_an_exchange_on_the_ancilla(exchange, made):
    """An operation off the ancilla and one of the caller's on that qudit: it is data, as if it had been from the start."""
    circuit = from_stim("H 0\nM 0\nM(0.1) 0", 2)
    exchange(circuit)
    plain = Circuit(2, 2, [*circuit.operations])
    block = CircuitRepeatBlock(2, from_stim("M(0.1) 0", 2))
    if made:
        append_repeat(circuit, CircuitRepeatBlock(1, Circuit(1, 2)))
        append_repeat(plain, CircuitRepeatBlock(1, Circuit(1, 2)))
    append_repeat(circuit, block)
    append_repeat(plain, block)
    assert circuit.num_qudits == 3
    assert [str(op) for op in circuit.operations] == [str(op) for op in plain.operations]


@pytest.mark.parametrize("exchange", _exchanges())
def test_an_exchange_after_append_repeat_is_seen(exchange):
    circuit = from_stim("H 0\nM 0\nM(0.1) 0", 2)
    circuit.operations
    append_repeat(circuit, CircuitRepeatBlock(1, from_stim("M(0.1) 0", 2)))
    exchange(circuit)
    plain = Circuit(2, 2, [*circuit.operations])
    circuit += from_stim("M(0.1) 0", 2)
    plain += from_stim("M(0.1) 0", 2)
    assert [str(op) for op in circuit.operations] == [str(op) for op in plain.operations]


@pytest.mark.parametrize("exchange", _exchanges())
def test_walk_after_an_exchange_marks_nothing(exchange):
    circuit = from_stim("H 0\nM 0\nM(0.1) 0", 2)
    exchange(circuit)
    assert not any("_ancilla" in item.__dict__ for item in walk(circuit))


def test_a_block_of_a_circuit_that_was_read_keeps_the_ancilla():
    body = from_stim("M(0.1) 0", 2)
    body.operations
    appended, added = from_stim("H 1", 2), from_stim("H 1", 2)
    append_repeat(appended, CircuitRepeatBlock(2, body))
    added += body * 2
    assert [str(op) for op in appended.operations] == [str(op) for op in added.operations]


# Stim agreement.

GATES = {"H": "H", "S": "P", "CX": "CNOT", "CZ": "CZ", "M": "M", "TICK": "TICK", "DETECTOR": "DETECTOR"}


def stim_text(rng, depth, records):
    lines = []
    for _ in range(rng.randint(1, 5)):
        kind = rng.choice([*GATES, "REPEAT"])
        if kind == "REPEAT":
            if depth == 3:
                continue
            count = rng.choice([1, 2, 7])
            body, after = stim_text(rng, depth + 1, records)
            records += count * (after - records)
            lines.append(f"REPEAT {count} {{\n{body}\n}}")
        elif kind in ("CX", "CZ"):
            lines.append(f"{kind} " + " ".join(map(str, rng.sample(range(4), 4))))
        elif kind == "DETECTOR":
            if records:
                lines.append(f"DETECTOR rec[-{rng.randint(1, min(records, 3))}]")
        elif kind == "TICK":
            lines.append(kind)
        else:
            qubits = rng.sample(range(4), rng.randint(1, 3))
            records += len(qubits) * (kind == "M")
            lines.append(f"{kind} " + " ".join(map(str, qubits)))
    return "\n".join(lines) or "TICK", records


def stim_tree(circuit, stim):
    out = []
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            out.append((op.repeat_count, op.num_measurements, stim_tree(op.body_copy(), stim)))
        elif op.name in ("TICK", "DETECTOR"):
            out.append((GATES[op.name],))
        else:
            pair = op.name in ("CX", "CZ")
            qubits = [t.value for t in op.targets_copy()]
            for at in range(0, len(qubits), 1 + pair):
                out.append((GATES[op.name], *qubits[at:at + 1 + pair]))
    return out


def sdim_tree(circuit):
    out = []
    for item in walk(circuit):
        if type(item) is CircuitRepeatBlock:
            out.append((item.repeat_count, item.num_measurements, sdim_tree(item.body_copy())))
        else:
            out.append((item.name, *(q for q in (item.qudit_index, item.target_index) if q is not None)))
    return out


@pytest.mark.skipif(_native() is None, reason="the Python reader unrolls REPEAT blocks")
def test_walk_agrees_with_stim():
    stim = pytest.importorskip("stim")
    blocks = 0
    for seed in range(300):
        text, _ = stim_text(random.Random(seed), 0, 0)
        theirs = stim.Circuit(text)
        blocks += str(theirs).count("REPEAT")
        assert sdim_tree(from_stim(text)) == stim_tree(theirs, stim), text
    assert blocks > 100


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("how", ("store", "list", "shared", "pickle"))
def test_the_items_of_a_walk_keep_the_index_of_their_observable(q, how):
    """Lines of one index are one observable, however the circuit was put together (see sdim._observable_sums)."""
    body = from_stim("X_ERROR(0.2) 0\nMR 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]", q)
    end = from_stim("M 1 0\nOBSERVABLE_INCLUDE(1) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(2) rec[-1]", q)
    circuit = body * 40 + end
    # Without the extension reading Stim text gives lists, and so does joining them.
    loops = how != "list" and type(operations_of(circuit)) is not list
    assert loops or how == "list" or _native() is None
    if how == "list":
        assert len(circuit.operations) > 10
    if how == "shared":
        other = circuit.copy()
        assert len(other.operations) > 10
    items = list(walk(circuit))
    if how == "pickle":
        items = pickle.loads(pickle.dumps(items))

    def indices(made):
        return [op.__dict__.get("_stim_index") for op in made.operations if op.name == "LOGICAL_OBSERVABLE"]

    in_store, in_list = Circuit(2, q), Circuit(2, q)
    assert in_list.operations == []
    for made in (in_store, in_list):
        for item in items:
            append(made, item)
    blocks = [item for item in items if type(item) is CircuitRepeatBlock]
    assert [indices(block.body_copy()) for block in blocks] == ([[0, 1]] if loops else [])
    for made in (in_store, in_list):
        seen = []
        for source in (made, body * 40 + end):
            random.seed(3)
            np.random.seed(3)
            seen.append(Program(source).sample_detectors(20)[1])
        assert seen[0].shape == (20, 3) and (seen[0] == seen[1]).all()
    assert indices(in_store) == indices(in_list) == [0, 1] * 40 + [0, 1, 2]


def _shared(ops):
    seen = {}
    return [seen.setdefault(id(op.params), len(seen)) for op in ops]


@pytest.mark.parametrize("q", (2, 3, 4))
def test_a_circuit_made_of_lists(q):
    """What shares its params inside a round does so in every round, also with other instructions in between."""
    def body(p):
        c = Circuit(3, q)
        c.add_gates("H", [0, 1, 2])
        c.add_gates("N1", [0, 1, 2], prob=p)
        c.add_gate("N1", 1, prob=p, noise_channel="f")
        c.add_gates("N1", [0, 2], pauli_probs={(1, 0): p})
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
        c.add_gate("TICK")
        ops = c.operations
        return [ops[k] for k in (0, 3, 1, 4, 2, 5, 6, 8, 7, *range(9, len(ops)))]

    made = of_lists(3, q, [(1, body(0.1)), (3, [(1, body(0.2)), (4, body(0.3)), (0, body(0.4))]), (2, []), (1, body(0.5))])
    want = [body(0.1)] + [part for _ in range(3) for part in (body(0.2), *(body(0.3) for _ in range(4)))] + [body(0.5)]
    want = [op for part in want for op in part]
    assert sdim_circuit._has_loops(made)
    copies = [pickle.loads(pickle.dumps(made)), copy.deepcopy(made), made]
    for c in copies:
        ops = c.operations
        assert [(o.name, o.qudit_index, o.target_index, o.params) for o in ops] == [
            (o.name, o.qudit_index, o.target_index, o.params) for o in want]
        assert _shared(ops) == _shared(want)
    ops[-20].params["seen"] = 1
    assert sum("seen" in op.params for op in ops) == sum(op.params is ops[-20].params for op in ops) < 8


def test_a_circuit_made_of_lists_has_an_error_model():
    from sdim.dem import DetectorErrorModel
    c = Circuit(2, 3)
    c.add_gates("I", [0, 1])
    c.add_gates("N1", [0, 1], prob=0.1)
    c.add_gates("CNOT", [0], [1])
    c.add_gate("M", 1)
    c.add_gate("RESET", 1)
    c.add_gate("DETECTOR", expr="rec[-1]")
    made = of_lists(2, 3, [(500, c.operations)])
    if _native() is not None:
        from sdim._circuit_object import held_core
        assert held_core(made)[0].totals()[3] == 500
    assert sdim_circuit._has_loops(made)
    flat = Circuit(2, 3)
    for _ in range(500):
        flat = flat + c
    assert str(DetectorErrorModel.from_circuit(made)) == str(DetectorErrorModel.from_circuit(flat))


def test_lists_in_the_params_are_not_repeated():
    c = Circuit(1, 2)
    c.add_gate("H", 0)
    c.operations[0].params["prob_dist"] = [0.9, 0.1]
    assert of_lists(1, 2, [(3, c.operations)]) is None and of_lists(1, 2, [(1, c.operations)]) is not None
