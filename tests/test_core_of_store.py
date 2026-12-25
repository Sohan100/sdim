"""The circuit object made from the arrays of a store runs like the one made from the calls."""
import pathlib
import random
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _streams
from sdim._circuit_core import core_of_store, counted_shot, frame_shots, held_of, noiseless_shot, noisy_shot
from sdim._frame_forward import ForwardShots, plan_of
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_noisy_core_shot import PRIMES, compare, random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


def store_of(circuit):
    return circuit.__dict__["operations"]


def core_of(circuit):
    return core_of_store(store_of(circuit), circuit.num_qudits, circuit.dimension)


def add_sums(c, rng, q, seen, loop):
    for _ in range(rng.randrange(4)):
        records = rng.sample(range(seen), min(seen, rng.randrange(1, 6)))
        terms = [(r, rng.randrange(1, min(q, 1000))) for r in records]
        back = loop or rng.random() < 0.7        # a record counted from the start has no form in a loop
        text = " + ".join(("" if f == 1 else f"{f}*") + (f"rec[-{seen - r}]" if back else f"rec[{r}]") for r, f in terms)
        if rng.random() < 0.3:
            text = "-" + text
        if rng.random() < 0.6:
            c.add_gate("DETECTOR", expr=text)
        else:
            c.add_gate("LOGICAL_OBSERVABLE", expr=text)


def named(circuit):
    """The circuit with the factors of its MUL as `a`, the only name that the frame sampler knows here."""
    out = Circuit(circuit.num_qudits, circuit.dimension)
    for op in circuit.copy().operations:
        params = dict(op.params or {})
        if op.gate_id == 22:
            params = {"a": params.get("a", params.get("scalar"))}
        out.add_gate(op.gate_name, *(x for x in (op.qudit_index, op.target_index) if x is not None), **params)
    return out


def frames_of(circuit, shots, seed, dtype):
    """The rows of the frame sampler of today, or None if it gives up."""
    plan = plan_of([named(circuit)], circuit.num_qudits, circuit.dimension)
    if plan is None:
        return None
    rows = [np.empty((shots, width), dtype=dtype) for width in plan.widths]
    source = ForwardShots(plan, seed, shots)
    source.fill(source.next(shots), rows, False)
    return rows


def equal(circuit):
    """The runs of both objects. The totals too."""
    core, objects = found = core_of(circuit)
    held = held_of(circuit)
    assert core.totals() == held.core.totals()
    for seed in 1, 2 ** 64 - 1:
        got, want = noiseless_shot(core, seed), noiseless_shot(held.core, seed)
        assert (got is None) == (want is None)
        np.testing.assert_array_equal(got, want)
        got, want = counted_shot(core, seed, objects), counted_shot(held.core, seed, held.objects)
        assert want is not None
        np.testing.assert_array_equal(got, want)
        for shots in 1, 5, 300:
            got = frame_shots(core, shots, seed, "auto", objects)
            want = frame_shots(held.core, shots, seed, "auto", held.objects)
            if want is None and got is not None:
                # The calls keep a sum with a record counted from the start as text, which the frames don't take.
                want = frames_of(circuit, shots, seed, got[0].dtype)
            assert (got is None) == (want is None)
            if want is not None:
                for x, y in zip(got, want):
                    assert x.dtype == y.dtype and x.shape == y.shape
                    np.testing.assert_array_equal(x, y)
    return found


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", PRIMES)
def test_random_circuits(q, tables):
    rng = random.Random(q)
    for k in range(25):
        n = rng.choice([2, 3, 6])
        circuit = random_circuit(rng, q, n, rng.choice([10, 60, 200]), tables)
        add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], k % 3 == 0)
        if k % 3 == 0:
            circuit = circuit * rng.randrange(2, 9)
        elif k % 3 == 1:
            circuit = circuit + random_circuit(rng, q, n, 20, tables)
        core, objects = equal(circuit)
        compare(circuit, core, [k], objects)


@pytest.mark.parametrize("q", [2, 3])
def test_loops_of_a_text(q):
    text = ("R 0 1 2\nH 0\nREPEAT 9 {\nREPEAT 3 {\nCX 0 1\nDEPOLARIZE2(0.05) 0 1\nMR 1\n}\nDETECTOR(1) rec[-1] rec[-3]\n"
            "X_ERROR(0.1) 2\nM 2\nDETECTOR rec[-1]\nTICK\n}\nM 0 1 2\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-3]\n")
    circuit = from_stim(text, q)
    equal(circuit)
    core, _ = core_of(circuit)
    assert core.rows() < 25


def test_neighbouring_calls_are_one_row():
    c = Circuit(50, 3)
    for a in range(50):
        c.add_gate("H", a)
    for a in range(49):
        c.add_gate("CNOT", a, a + 1)
    for a in range(50):
        c.add_gate("N1", a, prob=0.25, noise_channel="d")
    for a in range(50):
        c.add_gate("N1", a, prob=0.001 * a, noise_channel="f")
    assert core_of(c)[0].rows() == 53
    equal(c)


def test_a_table_that_changes_counts():
    table = {(1, 0): 1.0}
    c = Circuit(1, 3)
    c.add_gate("N1", 0, pauli_probs=table)
    c.add_gate("M", 0)
    core, objects = core_of(c)
    assert counted_shot(core, 1, objects).tolist() == [[1]]
    kept = objects[0]["pauli_probs"]
    del kept[1, 0]
    kept[2, 0] = 1.0
    assert counted_shot(core, 1, objects).tolist() == [[2]]


def test_what_the_other_ways_take():
    def made(gate, *args, n=3, **params):
        c = Circuit(n, 3)
        c.add_gate("M", 0)
        c.add_gate(gate, *args, **params)
        return core_of(c)
    assert made("H", 0) is not None
    core, objects = made("T", 0)
    assert core.rows() == 2 and noiseless_shot(core, 1) is None
    assert made("H", -1) is None
    # Another sum still runs without the frames.
    core, _ = made("DETECTOR", expr="rec[-1] * rec[-1]")
    assert noiseless_shot(core, 1).shape == (1, 1) and frame_shots(core, 1, 1) is None
    # A record counted from the start is another one in each round of a loop.
    c = Circuit(1, 3)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    assert core_of(c) is not None
    d = Circuit(1, 3) + c * 3
    if type(store_of(d)) is not list and store_of(d).folded:
        assert core_of(d) is None


@pytest.mark.parametrize("q", [2, 3, 5])
def test_sums_that_name_a_record_twice(q):
    c = Circuit(3, q)
    for a in range(3):
        c.add_gate("N1", a, prob=0.5, noise_channel="d")
    c.add_gate("M", [0, 1, 2])
    for text in "rec[-1] + rec[-1]", "rec[-3] + rec[-2] - rec[-3]", f"{q}*rec[-1]", "rec[0] + rec[-1]", "2*rec[2] - rec[1]":
        c.add_gate("DETECTOR", expr=text)
    core, _ = core_of(c)
    det, _ = frame_shots(core, 50, 3, np.int64)
    values = counted_shot(core, 3)[0]
    x, y, z = values
    assert det[0].tolist() == [2 * z % q, y, 0, (x + z) % q, (2 * z - y) % q]
    assert len(np.unique(det, axis=0)) >= q


def test_the_object_of_a_circuit_from_cpp(tmp_path):
    from sdim import read_circuit, write_circuit

    of_circuit = _backend._native()._CircuitCore.of_circuit
    made = Circuit(2, 3)
    made.add_gate("H", 0)
    made.add_gate("N1", 0, pauli_probs={(1, 0): 0.5})
    made.add_gate("M", [0, 1])
    write_circuit(made, str(tmp_path / "c.chp"))
    for c in (made, from_stim("H 0\nX_ERROR(0.1) 0\nREPEAT 5 {\n    M 0 1\n}\n", 3), read_circuit(str(tmp_path / "c.chp"))):
        core, objects = of_circuit(c)
        kept, slots, _ = _circuit_core.held_core(c)
        assert objects is slots and [core.row(i) for i in range(core.rows())] == [kept.row(i) for i in range(kept.rows())]
        rows = core.rows()
        c.add_gate("M", 0)
        assert core.rows() == rows and of_circuit(c)[0].totals()[1] == core.totals()[1] + 1
    kept = _circuit_core.held_core(made)[0]
    core = of_circuit(made)[0]
    core.append_row(5, 1, [0], "", 0.0, 0, 0, -1, -1, False, "")        # a copy, as the circuit still has the other one
    assert kept.rows() == core.rows() - 1
    broken = Circuit(1, 2)
    broken.add_gate("M", 0)
    broken.operations[0].params = {"tag": 5}
    assert of_circuit(broken) is None


EVERY = ["H", "P_INV", "X", "T", "T_INV", "M", "M_X", "RESET", "CNOT", "CZ_INV", "SWAP", "CS", "CS_INV", "CH", "CCZ", "TPP", "TPP_INV", "SPP",
         "SPP_INV", "TICK", "I", "N1", "N2", "MUL", "FEEDBACK", "OUTPUT_QUBITS", "DECISION", "DETECTOR", "LOGICAL_OBSERVABLE"]


def any_gate(c, rng, q):
    """Appends a call of any gate that has rows, as far as the dimension allows it."""
    name, (a, b, d) = rng.choice(EVERY), rng.sample(range(c.num_qudits), 3)
    weight = {"weight": rng.randrange(1, q)} if q > 2 and rng.random() < 0.3 else {}
    try:
        if name in ("CNOT", "CZ_INV", "SWAP"):
            c.add_gate(name, a, b)
        elif name in ("CS", "CS_INV", "CH"):
            c.add_gate(name, a, b, **weight)
        elif name in ("T", "T_INV"):
            c.add_gate(name, [a, b], **weight)
        elif name == "CCZ":
            c.add_gate(name, [a, b, d], **weight)
        elif name[1:3] == "PP":
            c.add_gate(name, pauli=rng.choice([f"X{a}*Z{b}", f"!Z{a}*Z{b}*X{d}", f"Z{d}"]), **weight)
        elif name == "FEEDBACK":
            c.add_gate(rng.choice(["CNOT", "CZ"]), f"rec[{rng.choice([-1, -2])}]", a)
        elif name == "OUTPUT_QUBITS":
            c.add_gate(name, name=rng.choice("ab"), qudits=(a, d))
        elif name == "DECISION":
            c.add_gate(name, index=rng.randrange(3), rec=-1)
        elif name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            c.add_gate(name, expr=rng.choice(["rec[-1]", "rec[-1] + rec[-2]", "rec[-1]*rec[-2]"]))
        elif name == "N1":
            c.add_gate(name, a, **rng.choice([dict(prob=0.1, noise_channel="f"), dict(pauli_probs={(1, 0): 0.5})]))
        elif name == "N2":
            c.add_gate(name, a, b, prob=0.1)
        elif name == "MUL":
            c.add_gate(name, a, scalar=rng.randrange(1, q))
        elif name == "TICK":
            c.add_gate(name)
        else:
            c.add_gate(name, a)
    except (ValueError, TypeError):
        return None         # not at this dimension
    return name


def calls_of(core, objects):
    """The calls that the rows of an object stand for, with the loops written out: (gate, qudits, params)."""
    out = []

    def run(first, end):
        while first < end:
            gate, *rest = core.row(first)
            first += 1
            if gate == -1:
                for _ in range(rest[0]):
                    run(first, first + rest[1])
                first += rest[1]
                continue
            shape, words, channel, p, factor, slot, _, _, tag = rest
            width = {1: 1, 2: 2, 6: 3, 8: 2}.get(shape)
            for part in [words[i:i + width] for i in range(0, len(words), width)] if width else [words]:
                params = objects[slot] if slot >= 0 else _circuit_core._params_of(gate, shape, part, channel, p, factor, tag, core.dimension)
                out.append((gate, part if shape in (1, 2) else part[1:] if shape == 8 else [], params))

    run(0, core.rows())
    return out


@pytest.mark.parametrize("q", [2, 3, 5, 7, 2147483629])
def test_every_gate_that_an_object_holds(q):
    rng, seen = random.Random(q), set()
    for k in range(40):
        c = Circuit(4, q)
        for a in range(4):
            c.add_gate("M", a)
        seen |= {any_gate(c, rng, q) for _ in range(60)}
        if k % 3 == 0:
            c = c * 3
        found = core_of(c)
        assert found is not None
        got, want = calls_of(*found), c.operations
        assert len(got) == len(want)
        for (gate, qudits, params), op in zip(got, want):
            assert (gate, qudits) == (op.gate_id, [x for x in (op.qudit_index, op.target_index) if x is not None])
            given = dict(op.params or {})
            if gate == 22:
                assert params["a"] == given.get("a", given.get("scalar"))
            elif gate in (19, 20) and params != given:
                assert _circuit_core._sum_words(params["expr"], q) == _circuit_core._sum_words(given["expr"], q)
            elif gate != 21:
                assert params == given
    missing = set(EVERY) - seen
    assert not missing & {"FEEDBACK", "TICK", "MUL", "DETECTOR", "OUTPUT_QUBITS", "DECISION"} and (q != 2 or not missing)


@pytest.mark.parametrize("q", [2, 3])
def test_feedback_and_magic_of_a_text(q):
    text = "H 0\nT 0\nM 0 1\nCX rec[-1] 1 rec[-2] 0\nCZ rec[-1] 0\nTICK\nREPEAT 5 {\n    T 1\n    M 1\n    CX rec[-1] 0\n}\nM 0\nDETECTOR rec[-1]\n"
    c = from_stim(text, q)
    core, objects = core_of(c)
    assert not objects and core.rows() < 16
    assert [(g, w) for g, w, _ in calls_of(core, objects)] == [
        (x.gate_id, [y for y in (x.qudit_index, x.target_index) if y is not None]) for x in c.operations]


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("gate", ["T", "CCZ", "CNOT", "SPP"])
def test_the_engines_refuse_what_they_do_not_know(q, gate):
    c = Circuit(3, q)
    c.add_gate("M", 0)
    options = {"T": ((0,), {}), "CCZ": (([0, 1, 2],), {}), "CNOT": (("rec[-1]", 0), {}),
               "SPP": ((), dict(pauli="X0*Z1"))}[gate]
    try:
        c.add_gate(gate, *options[0], **options[1])
    except ValueError:
        pytest.skip("not at this dimension")
    c.add_gate("M", 1)
    core, objects = core_of(c)
    state = random.getstate()
    assert noiseless_shot(core, 1) is None and counted_shot(core, 1, objects) is None and frame_shots(core, 3, 1, "auto", objects) is None
    assert noisy_shot(core, objects) is None and random.getstate() == state


def test_the_kept_object_follows_every_change():
    """After each change the object that a circuit keeps is that of a circuit with the same calls one by one."""
    def add(circuit, calls):
        for gate, qudit in calls:
            if gate == "N1":
                circuit.add_gate(gate, qudit, prob=0.1, noise_channel="d")
            else:
                circuit.add_gate(gate, qudit)

    rng = random.Random(4)
    for k in range(300):
        q, parts = rng.choice([2, 3]), []
        for _ in range(2):
            calls = [(rng.choice(["H", "M", "RESET", "N1"]), rng.randrange(2)) for _ in range(rng.randint(1, 3))]
            parts.append((calls, Circuit(2, q)))
            add(parts[-1][1], calls)
        whole, all_calls, part = Circuit(2, q), [], parts[0]
        for _ in range(12):
            what = rng.randrange(10)
            if what < 8:
                part = rng.choice(parts) if what > 5 else part
                whole += part[1]
                all_calls += part[0]
            elif what == 8:
                add(whole, [("M", 1)])
                all_calls.append(("M", 1))
            else:
                whole *= 2
                all_calls *= 2
            kept, new = _circuit_core.held_core(whole), Circuit(2, q)
            add(new, all_calls)
            new = held_of(new).core
            assert kept[0].totals() == new.totals(), k
            assert np.array_equal(noiseless_shot(kept[0], 1), noiseless_shot(new, 1)), k


@pytest.mark.parametrize("q", [2, 3])
def test_one_more_round_is_another_object(q, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr("sdim._frame_forward.takes_few", lambda store: True)
    one = Circuit(1, q)
    one.add_gate("M", 0)
    one.add_gate("DETECTOR", expr="rec[-1]")
    calls = [(lambda c: _circuit_core.held_core(c)[0].totals()[1]), (lambda c: Program(c).sample_detectors(1)[0].shape[1]),
             (lambda c: Program(c).sample_measurements(1, method="tableau").shape[1]),
             (lambda c: Program(c).sample_measurements(3).shape[1])]
    for call in calls:
        whole = Circuit(1, q)
        whole += one
        for rounds in range(2, 7):
            whole += one
            assert call(whole) == rounds


@pytest.mark.parametrize("rounds", [2 ** 30 - 2, 2 ** 30 - 1, 2 ** 30, 2 ** 30 + 1, 2 ** 31 - 3])
def test_a_detector_after_a_very_long_loop(rounds):
    # A list of all records before it would take gigabytes, and its reserve raised MemoryError from 2^30 - 1 on.
    resource = pytest.importorskip("resource")
    circuit = Circuit(1, 3)
    circuit.add_gate("M", 0)
    circuit *= rounds
    circuit.add_gate("DETECTOR", expr="rec[-1] - 2*rec[-2] + rec[0]")
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    core = core_of(circuit)[0]
    assert core.totals()[1] == rounds and core.totals()[3] == 1
    if sys.platform == "linux":        # in KiB there
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 100_000
