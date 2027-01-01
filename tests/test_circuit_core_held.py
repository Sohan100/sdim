"""Circuits in the circuit object: every call reads back as the instructions of the store, with what those share."""
import glob
import os
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim._circuit_core import HeldCircuit, circuit_of, core_of_text, frame_shots, held_of, new_core, noiseless_shot
from sdim._flows import flow_generators
from sdim._frame_forward import plan_of
from sdim._regions import detecting_regions
from sdim._symbol_run import one_shot
from sdim.circuit_io import write_circuit
from sdim.dem import DetectorErrorModel
from sdim.gatedata import GateData
from sdim.stim_io import from_stim, to_stim
from tests.test_circuit_core import same_frames
from tests.test_circuit_store import random_calls
from tests.test_joined_circuits import random_piece

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")

PRIMES = 2, 3, 5, 65537, 2147483629
FILES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "testdata", "**", "*.stim"), recursive=True))


def add_special(c, rng):
    """One call of a kind that the engines of the object may not know."""
    q, n = c.dimension, c.num_qudits
    a, b, d = rng.sample(range(n), 3)
    pick = rng.randrange(17)
    if pick == 0:
        c.add_gates(rng.choice(["T", "T_INV", "t_dag"]), [a, b] if q > 3 or q == 2 or q == 3 else a)
    elif pick == 1:
        c.add_gate(rng.choice(["CS", "CS_DAG", "CH"] if q == 2 else ["CS", "CS_DAG"]), [a, d], b)
    elif pick == 2:
        c.add_gate("CCZ", [a, b, d])
    elif pick == 3:
        c.add_gate("CCZ", qudits=(-1, a, b) if n - 1 not in (a, b) else (a, b, d))
    elif pick == 4:
        c.add_gate(rng.choice(["TPP", "TPP_DAG", "SPP", "SPP_INV"]), f"X{a} * z{b}*Y{d}" if q == 2 or rng.random() < 0.5
                   else f"X{a}^2*Z{a}^-1*Y{b}^{q - 1}")
    elif pick == 5 and q == 2:
        c.add_gate("SPP", f"!X{a}*Y{b}")
    elif pick == 6:
        c.add_gate(rng.choice(["CNOT", "CX_INV", "CZ", "CZ_INV"]), rng.choice(["rec[-1]", "rec[0]", "rec[-2]"]), rng.choice([a, [a, b]]))
    elif pick == 7:
        c.add_gate("DECISION", index=rng.randrange(4), rec=rng.choice(["rec[-1]", 0]))
    elif pick == 8:
        c.add_gate("OUTPUT_QUBITS", name="".join(["o", rng.choice(["ut", "\u00e4"])]), qudits=rng.choice([a, [b, -1] if b != n - 1 else [], []]))
    elif pick == 9:
        c.add_gates("N1", [a, b], pauli_probs=rng.choice([{"X": 0.1, "Z": 0.2}, {(1, 1): 0.05}, {"X": 0.1}]))
    elif pick == 10:
        c.add_gate("N2", a, b, pauli_probs={"X,Z": 0.1, "I,X": 0.05})
    elif pick == 11 and q <= 5:
        dist = np.zeros(q ** 4)
        dist[[0, 1, q]] = 0.9, 0.05, 0.05
        c.add_gate("N2", a, b, prob_dist=rng.choice([dist, dist.tolist(), dist.reshape(q, q, q, q)]))
    elif pick == 12:
        c.add_gate("N1", a, prob=np.float64(0.25), noise_channel="p")
    elif pick == 13:
        c.add_gate("MUL", a, a=rng.choice([1, "1", q + 1, 1 - q]))
    elif pick == 14:
        c.add_gate("MUL", a, scalar=1)
    else:
        # A text of its own for each call: a pickle writes one that calls share once, and the object doesn't keep that.
        c.add_gate(rng.choice(["DETECTOR", "LOGICAL_OBSERVABLE"]), expr="".join([*rng.choice([
            "0", "rec[-1]", "rec[-2]+rec[-1]", "rec[-1] + rec[-2]", "2*rec[-1] - rec[-2]", "rec[0]", "rec[0] + rec[-1]",
            "rec[-1] - rec[-1]", "rec[-900]", "(rec[-1] + 1) % 2", "rec[-2] + rec[-1]", "1 if rec[-1] else 0"])]))


def random_circuit(q, seed, special=0.5, count=60):
    rng = random.Random(seed)
    c = Circuit(10, q)
    c.add_gates("M", [0, 1, 2])
    for call in random_calls(rng, q, count):
        method, name, control, target, params = call
        if name == "DETECTOR":
            params = {"expr": f"rec[{-1 - rng.randrange(2)}]"}
        getattr(c, method)(name, control, target, **params)
        if rng.random() < special:
            add_special(c, rng)
    return c


def fields(circuit):
    return [(op.gate_name, op.qudit_index, op.target_index, op.gate_id, op.name, repr(op.params)) for op in circuit.operations]


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("seed", range(8))
def test_the_instructions_are_those_of_the_store(q, seed):
    held = held_of(random_circuit(q, seed))
    assert held is not None
    want = pickle.dumps(random_circuit(q, seed))
    made = circuit_of(held)
    assert fields(made) == fields(random_circuit(q, seed))
    assert pickle.dumps(made) == want
    # A pickle is a list of instructions, which the object reads too.
    loaded = pickle.loads(want)
    assert fields(circuit_of(held_of(loaded))) == fields(loaded)
    assert held.core.totals()[0] == len(loaded.operations)


def answer(function, *args):
    try:
        return repr(function(*args))
    except Exception as error:
        return type(error), str(error)


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("seed", range(6))
def test_public_readers_give_the_same(q, seed, tmp_path):
    def shots(c):
        np.random.seed(5)
        random.seed(5)
        return Program(c).simulate(shots=3)

    def written(c):
        write_circuit(c, tmp_path / "c.chp")
        return (tmp_path / "c.chp").read_bytes()

    def model(c):
        return str(DetectorErrorModel(c))

    def text(c):
        return to_stim(c)

    def twice(c):
        return fields(c * 2 + c)

    def copied(c):
        return fields(c.copy())

    # Without the special calls most readers take the circuit, with them they often raise the same error.
    for special in 0.0, 0.4:
        for read in str, text, written, shots, model, twice, copied:
            got = answer(read, circuit_of(held_of(random_circuit(q, seed, special, 25))))
            assert got == answer(read, random_circuit(q, seed, special, 25))


MAGIC = """
H 0 1 2
T 0 1
T_DAG 2
CS 0 1 2 3
CS_DAG 0 1
CCZ 0 1 2 1 2 3
CH 0 1
M 0 1
REPEAT 3 {
    CX rec[-1] 1 rec[-2] 2
    CZ rec[-1] 1
    MR 0 3
    T[a] 0
    MX 0
    RX 1 2
    REPEAT 2 {
        X_ERROR(0.1) 0 1
        DEPOLARIZE2(0.01) 0 1 2 3
    }
    DETECTOR rec[-1] rec[-2]
}
MZ 1
OBSERVABLE_INCLUDE(1) rec[-1] rec[-1]
"""
QUBIT = """
CY rec[-1] 1
TPP X0*Z1 !Y2*!X3
TPP_DAG !X0
SPP X0*!Y1  # a comment
SPP_DAG Z03
DECISION(3) rec[-1]
OUTPUT_QUBITS out 0 5
OUTPUT_QUBITS none
"""


def same_text(text, q):
    core = core_of_text(text, q)
    if core is None:
        return False
    read = from_stim(text, q)
    assert core.num_qudits == read.num_qudits
    made = circuit_of(HeldCircuit(core))
    if core.ancilla_uses:       # from_stim marks it
        made._ancilla, made._ancilla_uses = core.num_qudits - 1, (core.ancilla_uses, None)
    assert fields(made) == fields(read)
    assert pickle.dumps(made) == pickle.dumps(read)
    return True


@pytest.mark.parametrize("q", PRIMES)
def test_text_gives_the_instructions_of_the_reader(q):
    assert same_text(MAGIC, q)
    assert same_text("", q) and same_text("TICK", q)
    assert same_text("X_ERROR(0) 0 5\nDEPOLARIZE2(0) 1 2\nDEPOLARIZE1(0.0) 3\nM 0", q)
    assert not same_text(MAGIC + "CY rec[-1] 1", q) if q > 2 else same_text(MAGIC + QUBIT, q)
    read = 0
    for seed in range(80):
        read += same_text(random_piece(random.Random(seed), q, 5, True), q)
    assert read > 5


def test_other_spellings_of_records_and_products():
    for q in PRIMES:
        assert same_text("M 0 1\nCZ 1 rec[-1]\nCZ[a] 1 rec[-2]\t3 rec[-1] rec[-1] 2  # rec[-1]\nCZ 0 1 # a [b]\n", q)
    assert same_text("TPP X0 * !Z1 *Y2 X3* Z4 Z5 \nSPP_DAG X0\t*\tY1# * X2\nTPP X7 * Z8", 2)


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_files_give_the_instructions_of_the_reader(path):
    with open(path, encoding="utf-8") as file:
        text = file.read()
    if len(text) < 200000:
        same_text(text, 2)


@pytest.mark.parametrize("text", [
    "S[T] 0", "S_DAG[T] 0", "SPP[T] X0", "I[R_Z(theta=0.25*pi)] 0", "M 0\nCX rec[-2] 1", "M 0\nCX 1 rec[-1]",
    "M 0\nCZ 1 rec[-1] 2 3", "M 0\nCZ 1 rec[-1] 2", "M 0\nCZ 1rec[-1]", "M 0\nCZ rec[-1] rec[-1]", "M 0\nCY 1 rec[-1]",
    "M 0\nCX rec[-1] 1 2 3", "M 0\nCX rec[-1]", "M 0\nCX rec[-1] rec[-1]", "TPP X0*X0", "TPP X0*", "TPP X0 * * X1", "TPP * X0", "TPP ! X0", "TPP", "TPP X0Z1",
    "CCZ 0 1", "CCZ 0 1 1", "CCZ 0 0 1", "CY 0 0", "CY 0 1 1", "DECISION rec[-1]", "M 0\nDECISION(0.5) rec[-1]", "M 0\nDECISION(0) rec[-1] rec[-1]",
    "OUTPUT_QUBITS", "OUTPUT_QUBITS a 0 0", "T(0.1) 0", "OUTPUT_QUBITS a !0", "M 0\nCYrec[-1] 1",
    "M 0\nDETECTORrec[-1]", "M 0\nCX[a]rec[-1] 1", "I[x] 0", "I(0.1) 0", "M 0 1\nDETECTOR rec[-1]rec[-2]", "DEPOLARIZE2(0) 0 1 2",
    "DEPOLARIZE2(0) 1 1",
])
def test_magic_text_that_is_left_or_empty(text):
    core = core_of_text(text)
    assert core is None or (text == "TPP" and core.rows() == 0)


def test_the_engines_leave_what_they_do_not_know():
    base = "R 0 1 2\nX_ERROR(0.1) 0\nM 0\n"
    for line in "T 0", "CS 0 1", "CCZ 0 1 2", "CH 0 1", "TPP X0", "SPP X0", "CX rec[-1] 0":
        core = core_of_text(base + line + "\nDETECTOR rec[-1]\n")
        assert noiseless_shot(core, 1) is None and frame_shots(core, 5, 1) is None
    for line in "OUTPUT_QUBITS a 0", "DECISION(0) rec[-1]":     # annotations
        text = base + line + "\nDETECTOR rec[-1]\n"
        assert np.array_equal(noiseless_shot(core_of_text(text), 1), one_shot(from_stim(base.replace("X_ERROR(0.1) 0\n", "")), 1))
        same_frames(core_of_text(text), from_stim(base + "DETECTOR rec[-1]\n"), 100, 3)
    noisy, odd = Circuit(2), Circuit(2)
    for c in noisy, odd:
        c.add_gate("M", 0)
    noisy.add_gate("N1", 0, pauli_probs={"X": 0.1, "Z": 0.3})
    noisy.add_gate("N2", 0, 1, pauli_probs={"X,X": 0.1})
    noisy.add_gate("DETECTOR", expr="rec[-1]")
    odd.add_gate("DETECTOR", expr="rec[0]")
    for c in noisy, odd:
        core = held_of(c).core
        assert frame_shots(core, 5, 1) is None
        assert noiseless_shot(core, 1).tolist() == [[0]]


@pytest.mark.parametrize("q", (2, 3, 2147483629))
@pytest.mark.parametrize("seed", range(5))
def test_the_engines_run_a_circuit_that_was_read(q, seed):
    rng, c = random.Random(seed), Circuit(6, q)
    for _ in range(60):
        a, b = rng.sample(range(6), 2)
        name = rng.choice(["H", "P", "CNOT", "M", "RESET", "MUL", "N1", "N2", "DETECTOR", "CZ_INV", "M_X"])
        if name == "MUL":
            c.add_gate(name, a, a=rng.randrange(1, q))
        elif name in ("N1", "N2"):
            c.add_gate(name, a, *([b] if name == "N2" else []), prob=0.05)
        elif name == "DETECTOR":
            c.add_gate("M", [a, b])
            c.add_gate(name, expr="rec[-1]- rec[-2]")
        else:
            c.add_gate(name, a, *([b] if name.startswith("C") else []))
    core = held_of(c).core
    assert (plan_of([c], 6, q) is None) == (frame_shots(core, 5, seed) is None)
    if frame_shots(core, 5, seed) is not None:
        same_frames(core, c, 300, seed)
    quiet = Circuit(6, q)
    quiet.operations = [op for op in c.operations if op.name not in ("N1", "N2", "DETECTOR")]
    assert np.array_equal(noiseless_shot(core, seed), one_shot(quiet, seed))


def pair(q=3):
    """The same two circuits as HeldCircuits and as Circuits."""
    text = "R 0 1\nREPEAT 3 {\n H 0\n M 0 1\n DETECTOR rec[-1]\n}\n"
    a = from_stim(text, q)
    a.add_gate("N1", [0, 1], pauli_probs={"X": 0.1})
    b = Circuit(4, q)
    b.add_gates("h", [0, 1, 2])
    b.add_gate("N1", 3, pauli_probs={"Z": 0.1})
    return a, b


def test_joined_circuits_share_their_instructions():
    (a, b), (x, y) = pair(), map(held_of, pair())
    for c, z in (a, x), (b, y):
        assert not z.exposed()
    c, z = a.copy(), x.copy()
    c += b * 3
    z.join(y, 3)
    c = c + c
    z.join(z)
    c.add_gate("X", 0)
    assert z.append(([0], None, 1, 1, {}, z.gate_data, "X", "X"))
    assert z.core.num_qudits == c.num_qudits == 4
    assert not any(h.exposed() for h in (x, y, z))
    # The same places of the lists hold the same objects.
    for one, two in ((c, z), (a, x), (b, y)):
        assert fields(one) == fields(circuit_of(two))
    lists = [[*c.operations, *a.operations, *b.operations], [*z.instructions(), *x.instructions(), *y.instructions()]]
    shared = [[[id(op) for op in made].index(id(op)) for op in made] for made in lists]
    assert shared[0] == shared[1]
    assert [[id(op.params) for op in made].index(id(op.params)) for made in lists[:1] for op in made] == \
           [[id(op.params) for op in made].index(id(op.params)) for made in lists[1:] for op in made]


def test_a_circuit_is_exposed_when_code_has_instructions_that_it_shares():
    x, y = map(held_of, pair())
    z = x.copy()
    z.join(y, 2)
    alone = held_of(pair()[0])
    y.instructions()[0].qudit_index = 3
    assert y.exposed() and z.exposed() and not x.exposed() and not alone.exposed()
    assert [op.qudit_index for op in z.instructions()[-4:]].count(3) == 2
    assert z.instructions()[-4].qudit_index == 3
    # Reading z has made the instructions of x too.
    assert x.exposed() and x.instructions()[0] is z.instructions()[0]
    before = len(x.instructions())
    assert z.append(([0], None, 1, 1, {}, z.gate_data, "X", "X"))
    assert len(x.instructions()) == before and len(z.instructions()) == before + 9


def test_joins_keep_the_params_of_both():
    x, y = held_of(random_circuit(3, 1)), held_of(random_circuit(3, 2))
    want = fields(random_circuit(3, 1)) + 2 * fields(random_circuit(3, 2)) + fields(random_circuit(3, 1))
    first = x.copy()
    x.join(y, 2)
    objects = len(x.objects)
    x.join(first)
    x.join(y)
    assert len(x.objects) == objects + len(first.objects)
    assert fields(circuit_of(x)) == want + fields(random_circuit(3, 2))
    # The engines read the tables of a joined circuit at the slots of its rows.
    tables = [(row[6], row[3]) for row in map(x.core.row, range(x.core.rows())) if row[0] in (17, 18)]
    assert tables and all("pauli_probs" in x.objects[slot] or "prob_dist" in x.objects[slot] for slot, kind in tables if kind == "t")


def test_what_the_object_leaves():
    c = Circuit(3, 3)
    c.add_gate("H", -1)
    assert held_of(c) is None
    c = Circuit(3, 3)
    c.add_gate("H", 0)
    c.operations.append("something else")
    assert held_of(c) is None
    c = Circuit(3, 3)
    c.add_gate("DECISION", index=2 ** 40, rec=0)
    assert held_of(c) is None
    table = GateData(3)
    c = Circuit(3, 3, None, table)
    c.add_gate("H", 0, note="kept")
    other = Circuit(3, 3)
    other.add_gate("M", 0)
    made = circuit_of(held_of(c + other))
    assert made.operations[0].params == {"note": "kept"} and made.operations[0].gate_data is table
    assert made.operations[1].gate_data is other.gate_data


def test_a_long_loop_around_nothing_takes_no_time():
    core = new_core(2, 2)
    core.open_loop(10 ** 15)
    core.open_loop(10 ** 15)
    core.close_loop()
    core.open_loop(3)
    core.open_loop(7)
    core.close_loop()
    core.close_loop()
    core.close_loop()
    core.append(5, [0])
    assert core.operations() == [(5, 0, None, "", 0.0, [], [])]
    assert HeldCircuit(core).core.totals()[0] == 1


def test_a_held_circuit_has_its_own_params():
    table, array = {"X": 0.1, "Z": 0.2}, np.full(81, 1 / 81)
    c = Circuit(2, 3)
    c.add_gate("N1", 0, prob=np.float64(0.1), noise_channel="d")
    c.add_gate("N1", 0, pauli_probs=table)
    c.add_gate("N2", 0, 1, prob_dist=array)
    c.add_gate("M", [0, 1])
    held = held_of(c)
    want = pickle.dumps(circuit_of(held))
    held = held_of(c)
    for op in c.operations[:3]:
        for name, value in op.params.items():
            if isinstance(value, dict):
                value["X"] = 0.7
            elif isinstance(value, np.ndarray):
                value[:] = 0
                value[0] = 1
            elif name == "prob":
                op.params[name] = np.float64(0.3)
    assert pickle.dumps(circuit_of(held)) == want


def test_params_that_change_between_two_calls():
    held = held_of(Circuit(2, 3))
    params = {"prob": np.float64(0.1), "noise_channel": "d"}
    names = held.gate_data, "N1", held.gate_data.get_gate_name(17)
    assert held.append(([0], None, 17, 1, params, *names)) and held.append(([1], None, 17, 1, params, *names))
    assert len(held.objects) == 1
    params["prob"] = np.float64(0.3)
    assert held.append(([0], None, 17, 1, params, *names))
    assert [op.params["prob"] for op in circuit_of(held).operations] == [0.1, 0.1, 0.3]


def test_a_register_name_ends_at_a_brace():
    for text in "OUTPUT_QUBITS out{ ", "OUTPUT_QUBITS out{ 0", "OUTPUT_QUBITS a} 0", "OUTPUT_QUBITS out {":
        assert core_of_text("M 0\n" + text) is None


JOINED = "R 0 1\nX_ERROR(0.3) 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2] rec[-1]\n"


def indices(circuit):
    return [getattr(op, "_stim_index", None) for op in circuit.operations if op.name == "LOGICAL_OBSERVABLE"]


@pytest.mark.parametrize("q", PRIMES)
def test_observables_keep_their_index(q):
    c = from_stim(JOINED, q) + from_stim(JOINED, q)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    c = c + from_stim("M 0\nOBSERVABLE_INCLUDE(3) rec[-1]\n", q) * 3
    want = indices(from_stim(JOINED, q)) * 2 + [None] + [0, 1, 2, 3] * 3
    held = held_of(c)
    assert indices(circuit_of(held)) == want
    assert fields(circuit_of(held)) == fields(c)
    assert indices(circuit_of(held.copy())) == want
    loaded = pickle.loads(pickle.dumps(c))          # a list of instructions
    assert indices(circuit_of(held_of(loaded))) == indices(c) == want
    loaded.operations[0]._stim_index = 0            # an index on another gate
    assert held_of(loaded) is None


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_frames_refuse_an_observable_of_several_lines(q):
    one = from_stim(JOINED, q)
    apart = from_stim("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n", q)
    plain = Circuit(2, q)
    plain.add_gate("M", 0)
    plain.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    for circuit in one, plain * 4, one + plain * 3:
        held = held_of(circuit)
        assert frame_shots(held.core, 3, 1, "auto", held.objects) is not None
    for circuit in one + one, one * 5, apart + one, one + plain + apart:
        held = held_of(circuit)
        assert frame_shots(held.core, 3, 1, "auto", held.objects) is None
        assert noiseless_shot(held.core, 5).shape == (1, held.core.totals()[2])     # which reads no observable
        # The lines add up before the frames of the library run.
        assert Program(circuit).sample_detectors(4)[1].shape == (4, len(set(indices(circuit)) - {None}) + indices(circuit).count(None))


class Letter(str):
    pass


@pytest.mark.parametrize("letter", [np.str_, Letter])
@pytest.mark.parametrize("q", [2, 3])
def test_a_noise_channel_of_another_class_of_strings(q, letter):
    def circuit(kind):
        c = Circuit(2, q)
        for name in "dfp":
            c.add_gate("N1", 0, noise_channel=kind(name), prob=0.1)
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
        return c
    assert repr(detecting_regions(circuit(letter))) == repr(detecting_regions(circuit(str)))
    assert repr(flow_generators(circuit(letter))) == repr(flow_generators(circuit(str)))
    want, made = circuit(letter), circuit_of(held_of(circuit(letter)))
    assert fields(made) == fields(want)
    assert [type(op.params["noise_channel"]) for op in made.operations if op.gate_id == 17] == [letter] * 3
