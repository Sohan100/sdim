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
    yield stim_io, "_Reader", type("_Reader", (stim_io._Reader,), {"__init__": lambda self, *a: (calls.append("reader"), READER_INIT(self, *a))[1]})
    yield circuit_module, "_lookups_replaced", lambda table: (calls.append("lookups"), False)[1]
    yield gatedata, "_copy_default_table", lambda table, old=gatedata._copy_default_table: (calls.append("table"), old(table))[1]
    yield gatedata, "_DEFAULT_ALIASES", {**gatedata._DEFAULT_ALIASES, "MINE": "H"}
    yield _backend, "_native", lambda: None
    yield _backend, "_native_module", False
    yield _backend, "_native", lambda: SimpleNamespace(_CircuitCore=SimpleNamespace(from_text=lambda *args: None), read_stim=lambda *args: None)


calls = []
READER_INIT = stim_io._Reader.__init__


@needs_native
@pytest.mark.parametrize("index", range(17))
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
                return repr(c.operations), type(c.gate_data).__name__, "MINE" in c.gate_data.aliasMap, sorted({*calls} - {"lookups", "table"})
            except Exception as e:
                return type(e), str(e)

    _backend._native()
    before = stim_io.from_stim(text, 3)
    gatedata.GateData(3)            # the first table puts another function into gatedata._copy_table
    assert type(native.circuit_of_text(text, 3, stim_io._TEXT_PARTS)) is Circuit
    assert outcome(False) == outcome(True)
    after = stim_io.from_stim(text, 3)
    assert type(native.circuit_of_text(text, 3, stim_io._TEXT_PARTS)) is Circuit
    assert repr(after.operations) == repr(before.operations)


@needs_native
def test_the_parts_have_to_be_whole():
    for parts in (None, (), stim_io._TEXT_PARTS[:-1]):
        with pytest.raises(TypeError):
            native.circuit_of_text("H 0", 2, parts)
    with pytest.raises(ValueError):
        native.circuit_of_text("H 0", 2, (*stim_io._TEXT_PARTS[:-1], None))        # not the state
    for d in (True, 2.0, "2", 2 ** 63, -2 ** 63 - 1):
        assert native.circuit_of_text("H 0", d, stim_io._TEXT_PARTS) is False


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


def in_new_process(script, *args, **env):
    root = os.path.dirname(os.path.dirname(os.path.abspath(circuit_module.__file__)))
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", script, *args], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "PYTHONPATH": root, **env})
    assert not run.returncode, run.stderr
    return run.stdout, run.stderr


REPLACED_FIRST = """
import sys
import sdim.circuit as circuit
from sdim import gatedata
seen = []
def calling(where, name):
    old = getattr(where, name)
    def new(*args, **kwargs):
        seen.append(name)
        return old(*args, **kwargs)
    setattr(where, name, new)
case = sys.argv[1]
if case == "GateData":
    circuit.GateData = type("Mine", (gatedata.GateData,), {})
elif case == "setattr":
    circuit.Circuit.__setattr__ = lambda self, name, value: (seen.append(name), object.__setattr__(self, name, value))[1]
elif case == "table":
    calling(gatedata.GateData, "__init__")
else:
    calling(gatedata.GateData if hasattr(gatedata.GateData, case) and case[:2] != "__" else circuit.Circuit, case)
from sdim.stim_io import from_stim
for i in range(2):
    c = from_stim("H 0\\nM 0\\n")
    c.operations
    print(type(c.gate_data).__name__, sorted({*seen}))
    seen.clear()
"""


@pytest.mark.parametrize("case, table, called", [
    ("__init__", "GateData", ["__init__"]), ("__post_init__", "GateData", ["__post_init__"]), ("table", "GateData", ["__init__"]),
    ("get_gate_id", "GateData", None), ("GateData", "Mine", []), ("setattr", "GateData", None)])
def test_a_part_replaced_before_the_reader_is_imported(case, table, called):
    out, _ = in_new_process(REPLACED_FIRST, case)
    first, second = out.splitlines()
    assert first.startswith(table)
    if called is None:
        assert "[]" not in first and "[]" not in second
    else:
        assert first == second == f"{table} {called}"


@pytest.mark.parametrize("make", ["Circuit(1, 3)", "from_stim('H 0', 3)"])
@pytest.mark.parametrize("off", ["", "1"])
def test_the_first_gate_table_has_the_edits_of_the_default_one(make, off):
    out, _ = in_new_process(f"""
from sdim import Circuit, gatedata
from sdim.stim_io import from_stim
names = [t[0] for t in gatedata._DEFAULT_TEMPLATES]
gatedata._DEFAULT_TEMPLATES[names.index("N1")][3]["prob"] = 0.25
gatedata._DEFAULT_ALIASES["MINE"] = "H"
for i in range(3):
    c = {make}
    c.add_gate("N1", 0)
    c.add_gate("MINE", 0)
    print(c.operations[-2].params["prob"], c.operations[-1].name, [*vars(c.gate_data)], len(c.gate_data.gateMap) == c.gate_data.num_gates)
""", SDIM_NO_NATIVE=off)
    assert out.splitlines() == ["0.25 H ['gateMap', 'aliasMap', 'dimension', 'num_gates'] True"] * 3


@needs_native
@pytest.mark.parametrize("where", ["stim_io", "stim_io._Reader", "stim_io.from_stim"])
def test_nothing_of_the_reader_is_kept_at_exit(where):
    out, err = in_new_process(f"""
from sdim import stim_io
{where}.kept = stim_io.from_stim("H 0\\nM 0\\n"), stim_io.from_stim("M 0")
print("done")
""")
    assert out == "done\n" and "leaked" not in err


@needs_native
def test_an_extension_without_the_native_step():
    out, _ = in_new_process("""
from sdim import _extension
native = _extension.load()
for name in ("circuit_of_text", "keep_text_parts", "text_state", "in_environment"):
    delattr(native, name)
from sdim.stim_io import from_stim
print([op.name for op in from_stim("H 0\\nM 0").operations], from_stim("H 0").num_qudits)
""")
    assert out == "['H', 'M'] 1\n"


@needs_native
def test_an_empty_store_is_not_shared():
    """A Circuit made with the store of an empty text has one of its own, and shares the store of a text with gates."""
    for text, shared in (("", 0), ("H 0", 2)):
        read = stim_io.from_stim(text)
        other = Circuit(read.num_qudits, 2, vars(read)["operations"])
        other.add_gate("X", 0)
        assert len(read.operations) == shared and len(other.operations) == max(shared, 1)


@needs_native
def test_reading_with_every_dict_watcher_taken():
    out, _ = in_new_process("""
import ctypes
callback = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.py_object, ctypes.c_void_p, ctypes.c_void_p)
taken = callback(lambda *event: 0)
add = getattr(ctypes.pythonapi, "PyDict_AddWatcher", None)
try:
    while add is not None:
        add.argtypes = [callback]
        add(taken)
except RuntimeError:
    pass
from sdim import stim_io
for i in range(3):
    print([op.name for op in stim_io.from_stim("H 0\\nM 0").operations])
stim_io.MAX_OBSERVABLES = 1
try:
    stim_io.from_stim("M 0\\nOBSERVABLE_INCLUDE(5) rec[-1]")
except ValueError:
    print("refused")
""")
    assert out.splitlines() == ["['H', 'M']"] * 3 + ["refused"]


@needs_native
@pytest.mark.parametrize("where, name", [("Circuit", "__post_init__"), ("gatedata.GateData", "__init__")])
def test_a_method_replaced_after_many_changes_of_its_class(where, name):
    """CPython 3.13 gives a class about 1,000 versions, and none after that."""
    out, _ = in_new_process(f"""
from sdim import Circuit, gatedata
from sdim.stim_io import from_stim
original = {where}.{name}
from_stim("H 0")
for i in range(1100):
    {where}.{name} = original
    from_stim("H 0")
calls = []
def replaced(self, *args, **kwargs):
    calls.append(1)
    return original(self, *args, **kwargs)
{where}.{name} = replaced
for i in range(3):
    calls.clear()
    from_stim("H 0")
    print(len(calls))
""")
    assert out.splitlines() == ["1"] * 3
