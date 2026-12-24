"""
The native writers of DEM text and Stim circuit text give the bytes of the Python loops, and the
same errors for what the loops refuse.
"""
import random
import subprocess
import sys

import numpy as np
import pytest

from sdim import Circuit
from sdim import _backend
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.stim_io import from_stim, to_stim

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")

QS = [2, 3, 5, 7, 65537, 2147483629]


def _both(function):
    """function() natively and with the extension switched off for this thread."""
    def run():
        try:
            return "ok", function()
        except Exception as error:
            return "raised", (type(error), str(error))

    native = run()
    with _backend._without_native():
        python = run()
    return native, python


def _same(function):
    native, python = _both(function)
    assert native == python
    return native


def _random_circuit(q, seed):
    rng = random.Random(seed)
    c = Circuit(6, q)
    records = 0
    for _ in range(120):
        a, b = rng.sample(range(6), 2)
        kind = rng.randrange(8)
        if kind == 0:
            c.add_gate("CZ", a, b)     # no H, so that every Z measurement is deterministic
        elif kind == 1:
            c.add_gate("CNOT", a, b)
        elif kind == 2:
            c.add_gate("N1", a, noise_channel=rng.choice("dfp"), prob=rng.random() / 4)
        elif kind == 3:
            c.add_gate("N2", a, b, prob=rng.random() / 4)
        elif kind == 4:
            c.add_gate("M", a)
            records += 1
        elif kind == 5 and records:
            c.add_gate("DETECTOR", expr=f"rec[-{rng.randrange(records) + 1}]",
                       label=rng.choice(["", "a b", "\u2028 # é"]))
        elif kind == 6 and records:
            c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-{rng.randrange(records) + 1}]")
        else:
            c.add_gate("RESET", a)
    for i in range(6):
        c.add_gate("M", i)
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    return c


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("seed", range(4))
def test_dem_text_of_random_circuits(q, seed):
    model = DetectorErrorModel.from_circuit(_random_circuit(q, seed))
    assert _same(lambda: str(model))[0] == "ok"


def test_dem_text_uses_the_native_writer():
    model = DetectorErrorModel.from_circuit(_random_circuit(3, 1))
    assert model._native_mechanism_lines() is not None


def test_dem_text_with_tables_and_sources():
    c = Circuit(2, 3)
    c.add_gate("N1", 0, pauli_probs={"X": 0.01, "Z": 0.02})
    c.add_gate("N2", 0, 1, pauli_probs={"X,Z": 0.01, "XZ,I": 0.003})
    c.add_gate("N1", 1, noise_channel="f", prob=0.25)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    model = DetectorErrorModel.from_circuit(c)
    assert any(m.table is not None for m in model.mechanisms)
    assert _same(lambda: str(model))[0] == "ok"


@pytest.mark.parametrize("probability", [0.0, 1.0, 0.1, 1e-300, 5e-324, float("nan"), float("inf"),
                                         -0.0, 1e16, 1e-5, np.float64(0.5), 1, True])
def test_dem_text_probabilities(probability):
    model = DetectorErrorModel(5, 2, 1, [ErrorMechanism(probability, [{0: 1, 2: 4}], "s")])
    _same(lambda: str(model))


@pytest.mark.parametrize("source", ["", "a", "é ü", "a\nb", "a\r\nb\u2028c\x85d\x1ce", "x\n", "\ud800", 5, None, 0])
def test_dem_text_sources(source):
    model = DetectorErrorModel(5, 2, 1, [ErrorMechanism(0.5, [{1: 2, 0: 3}, {}], source)])
    _same(lambda: str(model))


@pytest.mark.parametrize("generators", [
    [{np.int64(1): np.uint64(2)}], [{1: 2 ** 70}], [{2 ** 70: 1}], [{-5: 1}], [{}], [], [{0: 1.5}], [{"a": 1}],
])
def test_dem_text_unusual_entries(generators):
    model = DetectorErrorModel(5, 2, 1, [])
    model.mechanisms.append(ErrorMechanism(0.5, generators, ""))
    _same(lambda: str(model))


STIM_TEXT = """
QUBIT_COORDS(0, 1.5) 0
QUBIT_COORDS(-0.0, 1e300) 1
R 0 1 2
RX 3
H 0 1
S 0
S_DAG 1
SQRT_X 2
C_XYZ 3
CX 0 1
CZ 1 2
SWAP 2 3
T 0
T_DAG 1
CS 0 1
CS_DAG 1 2
CCZ 0 1 2
CH 0 1
TPP X0*!Z1
SPP_DAG Y2
TICK
SHIFT_COORDS(0, 0, 1)
M 0 1
MX 2
MY 3
M(0.01) 0
MPP X0*Z1
X_ERROR(0.001) 0
Y_ERROR(0.002) 1
Z_ERROR(0.6) 2
DEPOLARIZE1(0.01) 0 1
DEPOLARIZE2(0.02) 0 1
PAULI_CHANNEL_1(0.01, 0.02, 0.03) 2
PAULI_CHANNEL_2(0.01,0,0,0,0,0.002,0,0,0,0,0,0,0,0,0.003) 0 1
E(0.1) X0 Z1
ELSE_CORRELATED_ERROR(0.1) Y1
DETECTOR(1, 2.25, -3) rec[-1] rec[-2]
DETECTOR rec[-1] rec[-1]
DETECTOR
OBSERVABLE_INCLUDE(1) rec[-3]
OUTPUT_QUBITS reg 0 1
DECISION(0) rec[-1]
CX rec[-1] 0
CZ rec[-2] 1
CY rec[-3] 2
"""


def test_stim_text_of_every_instruction():
    circuit, info = from_stim(STIM_TEXT, return_info=True)
    for with_info in (None, info):
        assert _same(lambda: to_stim(circuit, with_info))[0] == "ok"


def test_stim_text_uses_the_native_writer():
    circuit, info = from_stim(STIM_TEXT, return_info=True)
    from sdim.stim_io import _to_stim_native

    assert _to_stim_native(circuit, info) is not None
    # Most calls have no info, and to_stim hides a refused call behind the slower Python route.
    assert _to_stim_native(circuit, None) is not None


@pytest.mark.parametrize("seed", range(20))
def test_stim_text_of_random_circuits(seed):
    circuit = _random_circuit(2, seed)
    assert _same(lambda: to_stim(circuit))[0] == "ok"


def test_stim_text_of_an_empty_circuit():
    _same(lambda: to_stim(Circuit(3, 2)))


@pytest.mark.parametrize("expression", [
    "rec[0]", "rec[-1]+rec[0]", "rec[ - 1 ] + 2 * rec[+0]", "3*rec[0]", "0*rec[0]", "0", "rec[5]", "rec[-9]",
    "rec[0] + 1", "rec[0]*rec[0]", "rec[0] - rec[1]", "-rec[0]", "-rec[0]+rec[1]-rec[0]", "- 3*rec[0]", "--rec[0]", "rec[0] - - rec[1]", "rec[0]--rec[1]", "rec[0]-", "-", "rec[00]", "01*rec[0]", "rec[i]", " rec[0]", "rec[0] ",
    "rec[0] + rec[0]", "2rec[0]", "", "rec[-0]", "rec[0] +", " + ".join(["rec[0]"] * 600),
])
def test_stim_text_detector_expressions(expression):
    c = Circuit(2, 2)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr=expression)
    c.add_gate("LOGICAL_OBSERVABLE", expr=expression)
    _same(lambda: to_stim(c))


@pytest.mark.parametrize("params", [
    {"noise_channel": "q", "prob": 0.1}, {"noise_channel": "f", "prob": "0.1"}, {"noise_channel": "f", "prob": 1},
    {"noise_channel": "f", "prob": float("nan")}, {"noise_channel": "f"},
])
def test_stim_text_noise_parameters(params):
    c = Circuit(2, 2)
    c.add_gate("N1", 0, noise_channel="f", prob=0.1)
    c.operations[-1].params.clear()
    c.operations[-1].params.update(params)
    _same(lambda: to_stim(c))


def test_stim_text_bad_pauli_table():
    c = Circuit(2, 2)
    c.add_gate("N1", 0, pauli_probs={"X": 0.5})
    c.operations[-1].params["pauli_probs"][(1, 0)] = 2.0
    assert _same(lambda: to_stim(c))[0] == "raised"


def test_stim_text_refuses_other_dimensions_and_gates():
    assert _same(lambda: to_stim(Circuit(2, 3)))[0] == "raised"
    c = Circuit(2, 2)
    c.add_gate("H", 0)
    c.operations[-1].name = "H_NOT_A_GATE"
    assert _same(lambda: to_stim(c))[0] == "raised"


def test_no_text_of_columns_with_fewer_than_no_detectors():
    # Python refuses such a model first. The number of an observable would not fit in 64 bits.
    dem = DetectorErrorModel.from_circuit(_random_circuit(3, 1))
    store = dem.__dict__["mechanisms"]
    assert type(store).__name__ == "ModelStore"
    assert store.text(dem.num_detectors) is not None
    for number in (-1, -(1 << 63)):
        assert store.text(number) is None


_FAILED_ALLOCATIONS = """
import _testcapi
import sys
from sdim import Circuit, _backend
from sdim.dem import ErrorMechanism
from sdim.stim_io import _native_gates

native = _backend._native()
c = Circuit(2, 2)
c.add_gate("H", 0)
c.add_gate("CNOT", 0, 1)
mechanisms, gates = [ErrorMechanism(0.25, [{0: 1, 3: 1}], "a@1")], _native_gates()
operations = list(c.operations)
for write in (lambda: native.dem_text(mechanisms, 2, {}, ErrorMechanism),
              lambda: native.stim_text(operations, 2, gates, [], [])):
    want = write()
    assert want
    refused = 0
    for number in range(60):
        got = None
        _testcapi.set_nomemory(number, number + 1)
        try:
            got = write()
        except MemoryError:
            refused += 1
        finally:
            _testcapi.remove_mem_hooks()
        assert got is None or got == want
        assert write() == want
    assert refused
print("done")
"""


def test_a_failed_allocation_does_not_end_the_process():
    # Every allocation of the two writers fails once. In a new process, which a null name would end.
    pytest.importorskip("_testcapi")
    done = subprocess.run([sys.executable, "-P", "-c", _FAILED_ALLOCATIONS], capture_output=True, text=True)
    assert (done.returncode, done.stdout.strip()) == (0, "done"), done.stderr
