"""`LogicalErrorRate.build` and `NoiseModel.apply` with loops: the circuit is the one that they made round by round."""

from __future__ import annotations

import copy
import pickle
import random

import pytest

from sdim import Circuit
from shepherd import _loops
from shepherd.codes.css import surface_code
from shepherd.experiment import Experiment
from shepherd.noise_model import NoiseModel
from shepherd.task import Task, circuit_model

if not _loops.keeps_loops(1000):
    pytest.skip("needs an sdim that keeps loops", allow_module_level=True)

from sdim._backend import _native  # noqa: E402
from sdim._repeat import CircuitRepeatBlock, append_repeat, of_lists, walk  # noqa: E402
from sdim.circuit import _has_loops  # noqa: E402

# Without the extension `+` writes some loops out, and then the noise is put on that circuit.
NATIVE = _native() is not None


@pytest.fixture
def written(monkeypatch):
    """Runs a call with every loop written out, as before."""
    def run(call, *args):
        with monkeypatch.context() as patch:
            patch.setattr(_loops, "_FEWEST", 1 << 60)
            return call(*args)
    return run


def shape(circuit: Circuit) -> list:
    """The instructions with the types of their params, and which of them share a dict."""
    seen: dict[int, int] = {}
    own = lambda op: [op.params, *(v for v in op.params.values() if isinstance(v, (dict, list)))]  # noqa: E731
    assert all(op.gate_data is circuit.gate_data for op in circuit.operations)
    return [(op.name, op.qudit_index, op.target_index, [(k, type(v), v) for k, v in op.params.items()],
             [seen.setdefault(id(x), len(seen)) for x in own(op)]) for op in circuit.operations]


def models(q: int) -> list:
    return [NoiseModel.code_capacity(q, 0.01), NoiseModel.phenomenological(q, 0.01, 0.02), NoiseModel.circuit_level(q, 0.01),
            NoiseModel.circuit_level(q, 0.01, two_qudit="N2"), NoiseModel.biased_circuit_level(q, 0.01, 10.0),
            NoiseModel.standard(q, p_1q=0.01, p_2q=0.02, p_meas=0.03, p_reset=0.0, p_idle=0.004)]


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("basis", ("Z", "X"))
def test_the_ler_circuit_with_its_noise(q, basis, written):
    code = surface_code(3 if q == 2 else 2, q)
    for layout in ("repeat", "multiply"):
        for rounds in (8, 9, 12):
            made = Experiment.create("ler", q, rounds=rounds, basis=basis, coefficient_layout=layout)
            circuit, before = made.build(code), written(made.build, code)
            assert _has_loops(circuit) == (rounds > 8) and not _has_loops(before)
            for model in models(q):
                if basis == "X" and model.gate("I") is not None and model.gate("I").channel.kind == "flip":
                    continue
                model = made.noise_model(model)
                noisy, want = model.apply(circuit), written(model.apply, before)
                assert _has_loops(noisy) == _has_loops(circuit) == (rounds > 8)
                assert (repr(noisy), str(noisy), noisy == want) == (repr(want), str(want), True)
                assert Task(noisy, "union_find").strong_id() == Task(want, "union_find").strong_id()
                assert shape(copy.deepcopy(noisy)) == shape(pickle.loads(pickle.dumps(noisy))) == shape(noisy) == shape(want)
            assert shape(circuit) == shape(before)


def loop(body: Circuit, passes: int = 20, head: Circuit | None = None, tail: Circuit | None = None) -> Circuit:
    out = Circuit(3, 2) if head is None else head.copy()
    append_repeat(out, CircuitRepeatBlock(passes, body))
    return out if tail is None else out + tail


def gates(*names) -> Circuit:
    """A circuit of gates and TICKs, such as "H0", "CNOT01" and "TICK"."""
    out = Circuit(3, 2)
    for name in names:
        if name == "TICK":
            out.add_gate("TICK")
        else:
            out.add_gate(name.rstrip("012"), *map(int, name[len(name.rstrip("012")):]))
    return out


STANDARD = NoiseModel.standard(2, p_1q=0.01, p_2q=0.02, p_meas=0.03, p_reset=0.04, p_idle=0.05)
CLOSED, OPEN = gates("H0", "TICK", "M1", "TICK"), gates("H0", "TICK", "M1")


@pytest.mark.parametrize("circuit, kept", [
    (loop(CLOSED), True),
    (loop(CLOSED, head=gates("H2", "TICK"), tail=gates("H1")), True),
    (loop(CLOSED, head=gates("H2")), False),            # the first pass goes on with a layer
    (loop(OPEN), False),                                # each pass goes on with the layer of the one before
    (loop(OPEN, tail=gates("TICK")), False),
    (loop(gates("H0")), False),                         # one layer of all passes
    (loop(gates("TICK")), True),
    (loop(gates("TICK", "H0")), False),
    (loop(loop(CLOSED, 3)), True),
    (loop(loop(CLOSED, 3, tail=gates("H1"))), False),
    (loop(loop(CLOSED, 3, head=gates("H1")), tail=CLOSED), False),
    (loop(loop(CLOSED, 3, head=gates("H1", "TICK")), 9, tail=gates("CNOT01")), True),
    (loop(CLOSED, 3), False),                           # too few passes
])
def test_which_loops_get_their_noise_once(circuit, kept, written):
    fresh = lambda: CircuitRepeatBlock(1, circuit).body_copy()  # noqa: E731
    for model in (STANDARD, NoiseModel.circuit_level(2, 0.01)):
        noisy, want = model.apply(fresh()), written(model.apply, fresh())
        assert (_has_loops(noisy) == kept or not NATIVE) and not _has_loops(want)
        assert repr(noisy) == repr(want) and shape(noisy) == shape(want)


def test_random_loops(written):
    kept = 0
    for seed in range(150):
        r = random.Random(seed)

        def part(depth: int) -> Circuit:
            out = gates(*(r.choice(["H0", "H1", "I2", "CNOT01", "CNOT12", "M0", "RESET2", "TICK", "TICK"]) for _ in range(r.randint(0, 24))))
            if depth and r.random() < 0.6:
                out = loop(part(depth - 1), r.choice([1, 2, 9]), head=out, tail=part(0))
            return out + gates("TICK") if r.random() < 0.85 else out

        circuit = loop(part(1), r.choice([2, 8, 25]), head=part(0), tail=part(1))
        block = CircuitRepeatBlock(1, circuit)
        noisy, want = STANDARD.apply(block.body_copy()), written(STANDARD.apply, block.body_copy())
        kept += _has_loops(noisy)
        assert shape(noisy) == shape(want), seed
    assert 15 < kept < 140 or not NATIVE


def test_a_circuit_edited_after_the_call(written):
    made = Experiment.create("ler", 2, rounds=30)
    circuit = made.build(surface_code(3, 2))
    noisy, want = (run(NoiseModel.circuit_level(2, 0.01).apply, circuit) for run in ((lambda f, *a: f(*a)), written))
    task = Task(noisy, "union_find")
    name = task.strong_id()
    for c in (noisy, want):
        at = [k for k, op in enumerate(c.operations) if op.name == "N1"][100]
        c.operations[at].params["prob"] = 0.3
        del c.operations[at + 40]
        c.add_gate("H", 0)
    assert shape(noisy) == shape(want) and str(circuit_model(noisy)) == str(circuit_model(want))
    assert task.strong_id() == name != Task(noisy, "union_find").strong_id() == Task(want, "union_find").strong_id()


def test_tables_of_rates_stay_shared():
    """The noisy circuit has the tables of Pauli rates of the circuit it was made from, so an edit of one shows in both."""
    body = Circuit(2, 2)
    body.add_gate("N1", 0, pauli_probs={(1, 0): 0.01})
    body.add_gate("H", 0)
    body.add_gate("TICK")
    circuit = Circuit(2, 2) + body * 20
    noisy = NoiseModel.circuit_level(2, 0.01).apply(circuit)

    def tables(c: Circuit) -> list:
        return [op.params["pauli_probs"] for op in c.operations if "pauli_probs" in op.params]

    given = {id(table) for table in tables(circuit)}
    assert given and given <= {id(table) for table in tables(noisy)}


def test_a_model_of_its_own_and_errors(written, monkeypatch):
    class Counting(NoiseModel):
        calls = 0

        def gate(self, name):
            Counting.calls += 1
            return super().gate(name)

    circuit = loop(CLOSED)
    count = []
    for run in ((lambda f, *a: f(*a)), written):
        Counting.calls = 0
        out = run(Counting(2, STANDARD.gates, STANDARD.idle, "x", "").apply, CircuitRepeatBlock(1, circuit).body_copy())
        count.append(Counting.calls)
        assert not _has_loops(out)
    assert count[0] == count[1]
    messages = []
    for run in ((lambda f, *a: f(*a)), written):
        bad = CLOSED.copy()
        ops = [(1, [op for op in walk(CLOSED)]), (20, [op for op in walk(bad)])]
        ops[1][1][0].target_index = 1           # an H with a target
        with pytest.raises(ValueError) as found:
            run(STANDARD.apply, of_lists(3, 2, ops))
        messages.append(str(found.value))
    assert messages[0] == messages[1]
    monkeypatch.delattr("sdim._repeat.of_lists")       # an older sdim
    made = Experiment.create("ler", 2, rounds=30)
    assert not _has_loops(STANDARD.apply(made.build(surface_code(3, 2))))
