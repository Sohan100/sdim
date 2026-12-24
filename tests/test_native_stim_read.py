"""
The native Stim reader gives the circuit and the StimInfo of the Python reader, and leaves to it every
text that it refuses, so the errors and their line numbers are that reader's.
"""
import copy
import pickle
import random

import pytest

from sdim import Circuit, Program, _backend, stim_io
from sdim import circuit as circuit_module
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim, to_stim

from .test_native_text import QS

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")


def _describe(circuit, info):
    ops = [(op.gate_name, op.name, op.gate_id, op.qudit_index, op.target_index,
            None if op.params is None else [(k, type(v).__name__, repr(v)) for k, v in op.params.items()])
           for op in circuit.operations]
    return circuit.num_qudits, circuit.dimension, ops, repr(info), type(info.num_qubits), str(circuit), \
        circuit.__dict__.get("_ancilla"), circuit.__dict__.get("_ancilla_uses")


def _read(text, d):
    try:
        return "ok", _describe(*from_stim(text, d, return_info=True))
    except Exception as error:
        return "raised", type(error), str(error)


def _same(text, d=2):
    native = _read(text, d)
    with _backend._without_native():
        python = _read(text, d)
    assert native == python, repr(text)
    if native[0] == "ok":
        # Without return_info the native reader makes no coordinates, and the circuit is the same.
        assert [str(op) for op in from_stim(text, d).operations] == [str(op) for op in from_stim(text, d, return_info=True)[0].operations]
    return native


def _taken(text, d=2):
    return stim_io._from_stim_native(text, d) is not None


EVERYTHING = """\
QUBIT_COORDS(0,0) 0
QUBIT_COORDS(1,1) 1
H 0 1 2
S_DAG 3
CX 0 1 2 3
XCZ 0 1
TICK
M(0.1) 0 !1
MR 2
MX 3
MY !1
MR(0.6) 0
REPEAT 3 {
  X_ERROR(0.1) 0 1
  Z_ERROR(0.9) 2
  DEPOLARIZE1(0.01) 3
  DEPOLARIZE2(0.02) 0 1
  M 0 1
  DETECTOR(1,2,0) rec[-1] rec[-2]
  DETECTOR(3) rec[-1] rec[-1]
  DETECTOR rec[-3] rec[-1] rec[-2]
  DETECTOR
  SHIFT_COORDS(0,0,1)
  OBSERVABLE_INCLUDE(1) rec[-1]
  REPEAT 2 {
    MPP X0*Z1 !Y2
    CX rec[-1] 3
    CZ 0 rec[-2]
    DECISION(2) rec[-1]
  }
}
MXX 0 1 !2 3
MPAD 0 1
T 0
T_DAG 1
CS 0 1
CS_DAG 2 3
CCZ 0 1 2
CH 0 1
TPP X0*!Y1 Z2
SPP_DAG Z00*X1
OUTPUT_QUBITS out 0 1
HERALDED_ERASE(0.1) 0 2
HERALDED_PAULI_CHANNEL_1(0.01,0,0.02,0.03) 1
HERALDED_ERASE(0) 1
E(0.1) X0 Y1 Z2
E(0.2) Y3
CORRELATED_ERROR(0.3) Z3
Y_ERROR(0.2) 0
PAULI_CHANNEL_1(0.1,0.0,0.05) 0 1
PAULI_CHANNEL_2(0.01,0,0,0,0,0,0,0,0,0,0,0,0,0,0.02) 0 1 2 3
I 0
I_ERROR(0.1) 5
ISWAP 0 1
R 0
RX 1
RY 2
OBSERVABLE_INCLUDE(3) rec[-1] rec[-2]
"""


def test_every_instruction():
    assert _same(EVERYTHING)[0] == "ok"
    assert _taken(EVERYTHING)


@pytest.mark.parametrize("q", QS[1:])
def test_qudit_instructions(q):
    text = ("H 0\nS 1\nS_DAG 1\nCX 0 1\nCZ 1 2\nSWAP 0 2\nX 0\nZ 1\nM 0 1\nMX 2\nR 0\nRX 1\nMR 2\nMRX 0\n"
            "X_ERROR(0.3) 0\nZ_ERROR(0.2) 1\nDEPOLARIZE1(0.1) 2\nDEPOLARIZE2(0.1) 0 1\nT 0\nCCZ 0 1 2\n"
            "M(0.1) 0\nDETECTOR rec[-1] rec[-1]\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
            "REPEAT 4 {\nM 0\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n}\n")
    assert _same(text, q)[0] == "ok"
    assert _taken(text, q)


@pytest.mark.parametrize("text", [
    "M(0.1) 0", "REPEAT 3 {\nM(0.1) 0 !1\nREPEAT 2 {\nMR(0.2) 0\nMX(0.1) 1\n}\n}\nMPP(0.1) X0*Z1 !Y2", "MXX 0 1\nMZZ(0.1) 1 2",
    "MPAD 0 1", "MPAD(0.1) 0", "M !0\nREPEAT 5 {\nMY(0.1) 0\n}\nCX rec[-1] 1",
])
def test_the_ancilla_is_marked_as_by_python(text):
    native = _same(text)
    assert native[0] == "ok" and _taken(text)
    ancilla, (uses, _) = native[1][-2:]
    circuit = from_stim(text)
    assert uses == sum(ancilla in (op.qudit_index, op.target_index) for op in circuit.operations) > 0


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("text", [
    "I_ERROR(0.1) 7", "H 0\nI_ERROR 3 3", "II_ERROR(0.1, 0.2) 0 6", "REPEAT 2 {\nI_ERROR(0.5, 0.5) 4\n}",
    "I_ERROR(1.5) 0", "I_ERROR(-0.1) 0", "I_ERROR(0.6, 0.6) 0", "II_ERROR(0.1) 0", "II_ERROR(0.1) 1 1", "I_ERROR(0.1) X0",
    "I_ERROR(nan) 0", "I_ERROR(0.1)", "I_ERROR(0.1) rec[-1]",
])
def test_error_instructions_without_effect(q, text):
    _same(text, q)


@pytest.mark.parametrize("text", [
    "H[a # b] 0\nM 0", "S[T] 0\nM[x](0.1) 0", "DETECTOR[a]", "REPEAT[r] 3 {\nM[y] 0\nDETECTOR[z](1) rec[-1]\n}",
    "H[a 0", "H[a]0", "TICK[a\\Bb]", "TICK[a\\x]", "H [a] 0", "I[R_X(0.5)] 0",
])
def test_tags_are_left_to_python(text):
    assert not _taken(text)
    _same(text)


def test_repeat_is_kept_as_a_loop():
    circuit = from_stim("M 0\nREPEAT 1000000 {\nM 0\nDETECTOR rec[-1] rec[-2]\n}\n")
    store = circuit.__dict__["operations"]
    assert store.folded
    assert len(store.rows) == 4 * 32


@pytest.mark.parametrize("text", [
    "H 0", "REPEAT 3 {\nH 0\n}", "M 0\r\nDETECTOR rec[-1]\r\n", "# é\nH 0 # ü\n", "h 0",
    "OBSERVABLE_INCLUDE(2)\n", "M 0\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-1]\n", "TICK", "", "\n\n",
])
def test_taken(text):
    _same(text)
    assert _taken(text)


@pytest.mark.parametrize("text", [
    "H a", "H 16777216", "M 0\nDETECTOR rec[-2]", "REPEAT 0 {\nH 0\n}", "REPEAT 2 {\nH 0", "}",
    "REPEAT 1000000000 {\nH 0\n}", "REPEAT 2 {\nM 0\n}\nDETECTOR rec[-3]", "FOO 0", "H(1) 0",
    "X_ERROR(2) 0", "M 0\nELSE_CORRELATED_ERROR(0.1) X0", "CX 0 0", "H sweep[0]", "HERALDED_ERASE(1.1) 0",
    "DECISION(0) rec[-1]", "OUTPUT_QUBITS", "MPP X0*X0", "PAULI_CHANNEL_1(0.5,0.5,0.5) 0", "H\x0c0",
    "H 0\u2028H 1", "DEPOLARIZE1(0.8) 0", "IF c {\n}", "OBSERVABLE_INCLUDE(1000000000) ",
])
def test_left_to_python(text):
    assert not _taken(text)
    _same(text)


def test_limits_of_the_module_are_read(monkeypatch):
    monkeypatch.setattr(stim_io, "MAX_INSTRUCTIONS", 5)
    assert _same("REPEAT 6 {\nH 0\n}")[0] == "raised"
    assert _same("REPEAT 5 {\nH 0\n}")[0] == "ok"
    monkeypatch.setattr(stim_io, "MAX_OBSERVABLES", 3)
    assert _same("OBSERVABLE_INCLUDE(3)")[0] == "raised"
    assert _same("OBSERVABLE_INCLUDE(2)")[0] == "ok"


def test_a_replaced_add_gate_is_called(monkeypatch):
    calls = []
    original = Circuit.add_gate
    monkeypatch.setattr(Circuit, "add_gate", lambda self, *a, **k: (calls.append(a), original(self, *a, **k))[1])
    from_stim("H 0\nCX 0 1")
    assert calls


def test_the_circuit_compiles_and_pickles_as_pythons():
    stim = pytest.importorskip("stim")
    text = str(stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=7,
                                      after_clifford_depolarization=0.001, before_measure_flip_probability=0.002,
                                      after_reset_flip_probability=0.003))
    native = from_stim(text)
    with _backend._without_native():
        python = from_stim(text)
    assert str(DetectorErrorModel.from_circuit(native)) == str(DetectorErrorModel.from_circuit(python))
    assert to_stim(native) == to_stim(python)
    assert pickle.loads(pickle.dumps(native)) == pickle.loads(pickle.dumps(python))
    Program(from_stim(text)).simulate(shots=3)
    # A circuit that goes on being built after a read keeps the order of its gates.
    native = from_stim("REPEAT 2 {\nH 0\n}")
    native.add_gate("X", 0)
    assert [op.name for op in native.operations] == ["H", "H", "X"]


def _random_text(rng, d):
    """A Stim text that Python reads at d, with REPEAT blocks."""
    def qubit():
        return rng.randrange(5)

    def record():
        return f"rec[-{rng.randrange(1, 4)}]"

    def line():
        gates = ["H", "S", "S_DAG", "X", "Z", "M", "MX", "R", "RX", "MR", "MRX"]
        if d == 2:
            gates += ["Y", "SQRT_X", "C_XYZ", "MY", "RY", "MRY"]
        pairs = ["CX", "CZ", "SWAP"] + (["CY", "ISWAP", "XCY", "YCZ", "SQRT_ZZ", "MXX", "MZZ"] if d == 2 else [])
        kind = rng.randrange(8)
        if kind == 0:
            return rng.choice(gates) + "".join(f" {qubit()}" for _ in range(rng.randrange(4)))
        if kind == 1:
            return rng.choice(pairs) + "".join(f" {a} {b}" for a, b in [rng.sample(range(5), 2)] * rng.randrange(3))
        if kind == 2:
            return "DETECTOR" + rng.choice(["", "(1)", "(1,2,3)"]) + "".join(f" {record()}" for _ in range(rng.randrange(4)))
        if kind == 3:
            return f"OBSERVABLE_INCLUDE({rng.randrange(3)}) {record()}"
        if kind == 4:
            name = rng.choice(["X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "M", "MX"])
            p = rng.choice(["0", "0.01", "0.25", "0.4"] + (["0.75", "1"] if d == 2 and name[1:] == "_ERROR" else []))
            return f"{name}({p}) " + " ".join(map(str, rng.sample(range(5), 2)))
        if kind == 5 and d == 2:
            return "MPP" + rng.choice(["", "(0.1)"]) + " " + "*".join(
                rng.choice("XYZ") + str(q) for q in rng.sample(range(5), rng.randrange(1, 4)))
        if kind == 6:
            return rng.choice(["TICK", f"I_ERROR(0.1) {qubit()}", "II_ERROR(0.1, 0.3) 5 6", "SHIFT_COORDS(1,0,1)", f"QUBIT_COORDS(1,2) {qubit()}"])
        return f"CX {record()} {qubit()}" if d == 2 else "CX 0 1"

    def block(depth):
        out = []
        for _ in range(rng.randrange(1, 7)):
            if depth < 3 and rng.random() < 0.15:
                out += [f"REPEAT {rng.randrange(1, 4)} {{", *block(depth + 1), "}"]
            else:
                out.append(line())
        return out

    return "\n".join(["M 0 1 2 3", *block(0)]) + "\n"


@pytest.mark.parametrize("q", QS)
def test_random_texts(q):
    taken = 0
    for seed in range(300):
        text = _random_text(random.Random(seed * 7919 + q), q)
        _same(text, q)
        taken += _taken(text, q)
    assert taken > 200


def test_damaged_texts():
    rng = random.Random(5)
    pieces = ["REPEAT 3 {", "}", "{", "(", ")", "!", "*", "rec[-1]", "rec[", "-1", "0.5", " ", "\n", "#", "X0",
              ",", "E", "CX", "\t", "1e9", "99999999999", "é", "\r"]
    for _ in range(3000):
        text = list(rng.choice([EVERYTHING, _random_text(rng, 2)]))
        for _ in range(rng.randrange(1, 5)):
            at = rng.randrange(len(text) + 1)
            text[at:at + rng.randrange(3)] = rng.choice(pieces)
        text = "".join(text)
        if "99999999999" in text:
            continue    # a count of rounds that the Python reader would run
        _same(text)


def _probs(c):
    return [dict(o.params.get("pauli_probs", {})) for o in c.operations]


@pytest.mark.parametrize("native", [True, False])
def test_each_instruction_has_a_noise_table_of_its_own(native):
    text = "PAULI_CHANNEL_1(0.1, 0, 0.2) 0 1 2\nPAULI_CHANNEL_1(0.1, 0, 0.2) 3\nDEPOLARIZE1(0.1) 0 1\nM 0 1 2 3\n"

    def read():
        if native:
            return from_stim(text)
        with _backend._without_native():
            return from_stim(text)

    for make in (lambda c: c, copy.copy, copy.deepcopy, lambda c: pickle.loads(pickle.dumps(c)), lambda c: c * 2,
                 lambda c: c + from_stim(text)):
        c = make(read())
        tables = [o.params["pauli_probs"] for o in c.operations if "pauli_probs" in o.params]
        assert len(tables) >= 4
        dicts = [o.params for o in c.operations]
        # Copies of a circuit share their instructions, and * and + repeat them, as before.
        distinct = {id(o) for o in c.operations}
        assert len({id(d) for d in dicts}) == len(distinct)
        assert len({id(t) for t in tables}) == len({id(o) for o in c.operations if "pauli_probs" in o.params})
        before = _probs(c)
        first = c.operations[0]
        first.params["pauli_probs"]["X"] = 0.5
        changed = [i for i, (a, b) in enumerate(zip(before, _probs(c))) if a != b]
        assert changed == [i for i, o in enumerate(c.operations) if o is first]


def test_a_line_is_one_row_and_still_reads_as_one_call_per_operation():
    text = "H 0 1 2\nPAULI_CHANNEL_1(0.1, 0, 0.2) 0 1\nX_ERROR(0.1) 0 1\nCX 0 1 2 3\nM 0 1 2\n"
    with _backend._without_native():
        wanted = pickle.dumps(list(from_stim(text).operations))
    circuit = from_stim(text)
    store = circuit_module.operations_of(circuit)
    assert len(store.rows) // 32 == 5
    assert pickle.dumps(list(circuit.operations)) == wanted
    # The same when another row is held as a tuple, which sends the read through the tuples.
    for row in range(5):
        circuit = from_stim(text)
        circuit_module.operations_of(circuit)._keep(row)
        assert pickle.dumps(list(circuit.operations)) == wanted
