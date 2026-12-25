"""After any change of a circuit, what sdim keeps for it is what an equal circuit made anew gives."""
import copy
import os
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _core_reference, _streams
from sdim.circuit import operations_of

NOISE = "N1"


class Pair:
    """
    A circuit and the list of its calls as [gate, qudit, target, params]. A join or a product has the same instructions again, as a list
    has, so the lists in `calls` are the same ones there.
    """

    def __init__(self, circuit, calls):
        self.circuit, self.calls = circuit, calls
        self.program = None

    def add(self, call):
        gate, qudit, target, params = call
        self.circuit.add_gate(gate, qudit, target, **params)
        self.calls.append([gate, qudit, target, dict(params)])


def a_call(rng, q):
    gate = rng.choice(["H", "P", "X", "CNOT", "M", "M_X", "RESET", NOISE, NOISE, "MUL"])
    if gate == "CNOT":
        return gate, 0, 1, {}
    params = {}
    if gate == NOISE:
        params = {"prob": rng.choice([0.1, 0.3]), "noise_channel": rng.choice("dfp")}
    elif gate == "MUL":
        params = {"a": rng.randrange(1, q)}
    return gate, rng.randrange(2), None, params


def a_part(rng, q):
    pair = Pair(Circuit(2, q), [])
    for _ in range(rng.randint(1, 4)):
        pair.add(a_call(rng, q))
    if rng.random() < 0.5:
        pair.add(("M", 0, None, {}))
        pair.add(("DETECTOR", None, None, {"expr": "rec[-1]"}))
    return pair


def instruction(call, q):
    gate, qudit, target, params = call
    one = Circuit(2, q)
    one.add_gate(gate, qudit, target, **params)
    return one.operations[0]


def change(rng, q, pair, parts):
    """One change of the circuit and of the calls. The name of what it did."""
    circuit, calls = pair.circuit, pair.calls
    free = [i for i, call in enumerate(calls) if call[0] in ("H", "P", "X", NOISE)]       # which no detector looks at
    what = rng.choice(["add"] * 4 + ["join"] * 8 + ["other", "times", "plus", "itself", "item", "qudit", "prob", "insert",
                                                   "delete", "copy", "deepcopy", "shared"])
    if len(calls) > 60 and what in ("times", "itself", "plus"):
        what = "new"
    if what == "add":
        pair.add(a_call(rng, q))
    elif what in ("join", "other", "plus"):
        if what != "join" or pair.part is None:
            pair.part = rng.choice(parts)
        if what == "plus":
            pair.circuit = circuit + pair.part.circuit
        else:
            circuit += pair.part.circuit
        pair.calls = calls + pair.part.calls
    elif what == "times":
        k = rng.choice([1, 2, 3])
        circuit *= k
        pair.circuit, pair.calls = circuit, calls * k
    elif what == "itself":
        circuit += circuit
        pair.calls = calls * 2
    elif what in ("item", "qudit", "prob", "insert", "delete"):
        noisy = [i for i in free if calls[i][0] == NOISE]
        if not free or what == "prob" and not noisy:
            return "none"
        i = rng.choice(noisy if what == "prob" else free)
        calls = pair.calls = list(calls)
        gate, qudit, target, params = calls[i]
        if what == "item":
            calls[i] = ["H", 1 - qudit, None, {}]
            circuit.operations[i] = instruction(calls[i], q)
        elif what == "insert":
            calls.insert(i, ["X", 1, None, {}])
            circuit.operations.insert(i, instruction(calls[i], q))
        elif what == "delete":
            del calls[i], circuit.operations[i]
        elif what == "qudit":
            calls[i][1] = 1 - qudit
            circuit.operations[i].qudit_index = 1 - qudit
        else:
            params["prob"] = 0.7
            circuit.operations[i].params["prob"] = 0.7
    elif what in ("copy", "deepcopy"):
        pair.circuit = getattr(copy, what)(circuit)
        pair.calls = list(calls) if what == "copy" else copy.deepcopy(calls)
        if what == "copy":              # which shares the instructions with the old one
            pair.program = None
    elif what == "shared":              # a circuit that shares its rows, and is then changed itself
        other = circuit * 1
        other.add_gate("M", 0)
        parts[rng.randrange(len(parts))] = a_part(rng, q)
    else:
        pair.circuit, pair.calls, pair.part = Circuit(2, q), [], None
    if pair.circuit is not circuit:
        pair.program = None
    return what


def told(program, seed):
    out = []
    for call in program.sample_measurements, program.sample_detectors:
        random.seed(seed)
        np.random.seed(seed)
        rows = call(1)
        out.append([x.tolist() for x in (rows if type(rows) is tuple else [rows])])
        out.append(random.random())
    return out


def run(seed, edits, events, monkeypatch):
    rng = random.Random(seed)
    monkeypatch.setattr(_streams, "EVENTS", events == "1")
    monkeypatch.setattr("sdim._frame_forward.takes_few", lambda store: True)
    done, objects = 0, 0
    while done < edits:
        q = rng.choice([2, 3, 5])
        parts = [a_part(rng, q) for _ in range(3)]
        pair = Pair(Circuit(2, q), [])
        pair.part, trail = None, []
        look, see = rng.random() < 0.8, rng.random() < 0.5      # what is asked for after each change
        for _ in range(rng.randint(3, 25)):
            trail.append(change(rng, q, pair, parts))
            done += 1
            if not any(call[0] in ("M", "M_X", "RESET") for call in pair.calls):
                continue
            new = Pair(Circuit(2, q), [])
            for call in pair.calls:
                new.add(call)
            if look and _backend.native_available():
                held, want = _circuit_core.held_core(pair.circuit), _circuit_core.held_core(new.circuit)
                if held is not None:
                    objects += 1
                    assert held[0].totals() == want[0].totals(), (seed, trail)
                    a, b = (_core_reference.PendingShot(x[0], 0).circuit().operations for x in (held, want))
                    assert a == b, (seed, trail)
            if see:
                pair.program = pair.program or Program(pair.circuit)
                assert told(pair.program, done) == told(Program(new.circuit), done), (seed, trail)
    return objects


@pytest.mark.parametrize("events", ["0", "1"])
def test_random_changes(events, monkeypatch):
    """SDIM_STORE_EDITS sets another number of changes."""
    objects = run(int(os.environ.get("SDIM_STORE_SEED", 7)), int(os.environ.get("SDIM_STORE_EDITS", 1500)), events, monkeypatch)
    assert objects > 100 or not _backend.native_available()


def _counting():
    """Adds one to qudit 0 and measures it, so record k of the rounds in a row is k + 1 modulo 3."""
    circuit = Circuit(2, 3)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    return circuit


# The circuit, the records it has, and the circuit of join k with its records.
JOINS = {
    "small += long": lambda: (_counting(), 1, lambda k: (_counting() * (20 + k), 20 + k)),
    "small += the same": lambda: (_counting(), 1, lambda k, one=_counting(): (one, 1)),
    "long += small": lambda: (_counting() * 40, 40, lambda k: (_counting(), 1)),
    "long += the same": lambda: (_counting() * 40, 40, lambda k, one=_counting(): (one, 1)),
    "empty += small": lambda: (Circuit(2, 3), 0, lambda k: (_counting(), 1)),
}


@pytest.mark.parametrize("name", JOINS)
def test_a_kept_program_sees_every_new_round(name):
    circuit, records, more = JOINS[name]()
    program = Program(circuit)
    for k in range(5):
        if records:
            assert program.sample_measurements(2).tolist() == [[(i + 1) % 3 for i in range(records)]] * 2
        added, new = more(k)
        circuit += added
        records += new
    assert program.sample_measurements(2).tolist() == [[(i + 1) % 3 for i in range(records)]] * 2


@pytest.mark.skipif(not _backend.native_available(), reason="small circuits are lists without the extension")
@pytest.mark.parametrize("name", JOINS)
def test_every_join_raises_the_version(name):
    """Readers keep what they have made of a store by its version."""
    circuit, _, more = JOINS[name]()
    store = operations_of(circuit)
    for k in range(5):
        seen = store.version
        circuit += more(k)[0]
        assert operations_of(circuit) is store and store.version > seen
