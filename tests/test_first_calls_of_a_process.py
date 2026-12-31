"""
The first calls of a process take shorter ways than the later ones: from_stim makes the circuit in one native step, and
add_gate records plain calls without the checks in Python. Both must give what the Python code gives.
"""
import itertools
import os
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest

from sdim import Circuit, _backend, circuit as circuit_module, gatedata, stim_io

native = _backend._native()
needs_native = pytest.mark.skipif(native is None, reason="needs the extension")

TEXTS = {
    "loop": "R 0 1\nDEPOLARIZE1(0.01) 0\nREPEAT 5 {\n H 0\n CX 0 1\n X_ERROR(0.25) 1\n M 1\n DETECTOR rec[-1]\n}\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "short": "H 0\nM 0\n",
    "empty": "",
    "ancilla": "R 0 1\nMPP X0*X1\nM 0\n",
    "tag": "H[a] 0\nM 0\n",
    "feedback": "M 0\nCX rec[-1] 1\nM 1\n",
    "refused": "FROB 0\n",
}

SCRIPT = r"""
import copy, os, pickle, sys, traceback
import sdim, sdim.circuit, sdim.stim_io
from sdim.stim_io import from_stim, to_stim
sys.path.insert(0, os.path.dirname(sys.argv[1]))
from test_first_calls_of_a_process import TEXTS

def add(c):
    c.add_gate("H", 0); c.add_gate("N1", [0, 1], prob=0.5); return c.operations
def iadd(c):
    c += c; return c.operations
USES = dict(
    operations=lambda c: c.operations, vars=lambda c: [k for k in vars(c)], add=add, twice=lambda c: (c * 2).operations,
    plus=lambda c: (c + c).operations, iadd=iadd, pickle=lambda c: pickle.dumps(c), copy=lambda c: copy.copy(c).operations,
    deepcopy=lambda c: pickle.dumps(copy.deepcopy(c)), repr=repr, eq=lambda c: c == copy.deepcopy(c), text=to_stim,
    table=lambda c: (c.gate_data, pickle.dumps(c.gate_data), c.gate_data.num_gates),
    edited=lambda c: (c.gate_data.add_gate("MINE", 1), c.add_gate("MINE", 0), c.operations),
    second=lambda c: (from_stim(TEXTS["loop"], c.dimension).operations, c.operations),
    rows=lambda c: [[m.measurement_value for m in r] for q in sdim.Program(c).simulate(shots=1) for r in q] if c.operations else None,
)
for name, text in TEXTS.items():
    for d in (2, 3, 6):
        for use, do in USES.items():
            sys.stdout.flush()
            child = os.fork()
            if not child:
                try:
                    c = from_stim(text, d)
                    got = repr((c.num_qudits, c.dimension, do(c)))
                except Exception as e:
                    got = f"{type(e).__name__}: {e}"
                if use != "rows" or "rror" in got:
                    print(name, d, use, got)
                sys.stdout.flush()
                os._exit(0)
            if os.waitpid(child, 0)[1]:
                print(name, d, use, "died")
print("done", sdim._extension._used)
"""


@needs_native
@pytest.mark.skipif(not hasattr(os, "fork"), reason="starts from one import with os.fork")
def test_everything_as_the_first_use_of_a_read_circuit():
    out = []
    root = os.path.dirname(os.path.dirname(os.path.abspath(circuit_module.__file__)))
    runs = [subprocess.Popen([sys.executable, "-W", "ignore", "-c", SCRIPT, os.path.abspath(__file__)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             env={**os.environ, "PYTHONPATH": root, "PYTHONHASHSEED": "0", "SDIM_NO_NATIVE": off}, text=True)
            for off in ("", "1")]
    for run in runs:
        text, err = run.communicate(timeout=300)
        assert not run.returncode, err
        out.append(text.splitlines())
    assert len(out[0]) == len(out[1]) > 250
    for one, two in zip(*out):
        assert one == two


def replacements():
    for name in ("MAX_INSTRUCTIONS", "MAX_OBSERVABLES"):
        yield stim_io, name, 1
    yield gatedata, "_TAGS", True
    yield Circuit, "add_gate", lambda self, *a, **k: calls.append("add_gate")
    yield Circuit, "__post_init__", lambda self, old=Circuit.__post_init__: (calls.append("post"), old(self))[1]
    yield gatedata.GateData, "get_gate_name", lambda self, i, old=gatedata.GateData.get_gate_name: (calls.append("name"), old(self, i))[1]
    yield stim_io._Reader, "reset", lambda self, *a, **k: calls.append("reader")
    yield circuit_module, "GateData", type("GateData", (gatedata.GateData,), {})
    yield gatedata, "_DEFAULT_GATES", []
    yield native, "_CircuitCore", SimpleNamespace(from_text=lambda *args: None)


calls = []


@needs_native
@pytest.mark.parametrize("index", range(10))
def test_a_replaced_part_is_used_and_forgotten_again(monkeypatch, index):
    """The native step sees a change of anything that it does the work of, and the change back."""
    where, name, value = [*replacements()][index]
    text = TEXTS["loop"]

    def outcome(python):
        with monkeypatch.context() as m:
            m.setattr(where, name, value)
            if python:
                m.setattr(stim_io, "_from_stim_native", lambda *a, **k: None)
            calls.clear()
            try:
                c = stim_io.from_stim(text, 3)
                return repr(c.operations), type(c.gate_data).__name__, sorted({*calls})
            except Exception as e:
                return type(e), str(e)

    before = stim_io.from_stim(text, 3)
    assert type(native.circuit_of_text(native, text, 3, stim_io._TEXT_PARTS)) is Circuit
    assert outcome(False) == outcome(True)
    after = stim_io.from_stim(text, 3)
    assert type(native.circuit_of_text(native, text, 3, stim_io._TEXT_PARTS)) is Circuit
    assert repr(after.operations) == repr(before.operations)


@needs_native
def test_the_parts_have_to_be_whole():
    for parts in (None, (), stim_io._TEXT_PARTS[:-1], (*stim_io._TEXT_PARTS[:-1], ("version",))):
        with pytest.raises(TypeError):
            native.circuit_of_text(native, "H 0", 2, parts)
    for d in (True, 2.0, "2"):
        assert native.circuit_of_text(native, "H 0", d, stim_io._TEXT_PARTS) is False


NAMES = sorted({*gatedata.GateData(2).gateMap, *gatedata.GateData(2).aliasMap, "h", "Cnot", "nope"})
QUDITS = ((None, None), (0, None), ([0, 1], None), (0, 1), ([0, 1], [2, 3]), (None, 1), (1, 1), ([], None), (True, None), (-1, None))
PARAMS = ({}, {"prob": 0.25}, {"prob": 1}, {"prob": 1.5}, {"prob": float("nan")}, {"prob": -0.0}, {"prob": None}, {"noise_channel": "f"},
          {"noise_channel": "x"}, {"noise_channel": "p", "prob": 0.5}, {"prob": 0.5, "noise_channel": "d"}, {"channel": "f"}, {"expr": "rec[0]"},
          {"expr": 3}, {"tag": "a"}, {"pauli_probs": {"X": 0.1}}, {"prob_dist": [1.0]}, {"index": 0}, {"basis": 1})


def first_call(name, qudits, params, d, bulk, edit=None):
    circuit_module._KNOWN_CALLS.clear()
    c = Circuit(4, d)
    if edit is not None:
        edit(c.gate_data)
    out = []
    for _ in range(2):          # a second call uses what the first one recorded
        try:
            (c.add_gates if bulk else c.add_gate)(name, *qudits, **dict(params))
        except Exception as e:
            out.append((type(e), str(e)))
    known = {k: (*v[:5], v[5] if type(v[5]) is not set else {*map(repr, v[5])}) for k, v in circuit_module._KNOWN_CALLS.items()}
    ops = pickle.dumps(c.operations) if d != 3 else [(o, o.params, o.gate_id, o.name) for o in c.operations]
    return out, repr(ops), known


@needs_native
@pytest.mark.parametrize("d", [2, 3, 6])
def test_the_first_call_of_a_shape_is_the_checked_one(monkeypatch, d):
    circuit_module._load_store()
    fast, old = circuit_module._append_known, dict(circuit_module._KNOWN_CALLS)
    try:
        for name, (i, qudits), params in itertools.product(NAMES, enumerate(QUDITS), PARAMS):
            if params and i not in (1, 3, 0):
                continue
            got = []
            for how in (fast, circuit_module._no_append_known):
                monkeypatch.setattr(circuit_module, "_append_known", how)
                got.append(first_call(name, qudits, params, d, bulk=i == 2))
            assert got[0][:2] == got[1][:2], (name, qudits, params)
            if got[1][2] and not got[1][0]:
                assert got[0][2] == got[1][2], (name, qudits, params)
    finally:
        circuit_module._KNOWN_CALLS.clear()
        circuit_module._KNOWN_CALLS.update(old)


EDITS = {
    "alias": lambda t: t.aliasMap.update(H="X"),
    "arity": lambda t: setattr(t.gateMap["H"], "arg_count", 2),
    "one id": lambda t: setattr(t.gateMap["H"], "gate_id", 1),
    "defaults": lambda t: setattr(t.gateMap["H"], "defaults", {"a": 1}),
    "N1 defaults": lambda t: t.gateMap["N1"].defaults.update(prob=2.0),
    "N1 more": lambda t: t.gateMap["N1"].defaults.update(more=2.0),
    "gone": lambda t: t.gateMap.pop("H"),
    "no aliases": lambda t: setattr(t, "aliasMap", {}),
}


@needs_native
@pytest.mark.parametrize("edit", EDITS)
def test_the_first_call_on_an_edited_table(monkeypatch, edit):
    circuit_module._load_store()
    fast, old = circuit_module._append_known, dict(circuit_module._KNOWN_CALLS)
    try:
        for name, qudits, params in (("H", (0,), {}), ("H", (0, 1), {}), ("h", (0,), {}), ("X", (0,), {}), ("N1", (0,), {}),
                                     ("N1", (0,), {"prob": 0.5}), ("R", (0,), {}), ("RESET", (0,), {})):
            got = []
            for how in (fast, circuit_module._no_append_known):
                monkeypatch.setattr(circuit_module, "_append_known", how)
                got.append(first_call(name, qudits, params, 3, False, EDITS[edit]))
            assert got[0][:2] == got[1][:2], (name, qudits, params)
    finally:
        circuit_module._KNOWN_CALLS.clear()
        circuit_module._KNOWN_CALLS.update(old)
