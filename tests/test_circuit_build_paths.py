"""
Circuit building: the circuits of the benchmark comparison, and the cache of checked calls.

Every memory circuit of benchmarks/compare/circuits.py is built twice: by the comparison's sdim
adapter, whose add_gates and add_gate calls make each call's instructions in one loop, and one
instruction at a time by CircuitInstruction's constructor, the way add_gate made them before.  The two must agree operation by operation, in
their pickles and in their text.
"""

import os
import pickle
import shutil
import subprocess
import sys

import pytest

from sdim import Circuit, _backend
from sdim.circuit import CircuitInstruction
from sdim.pauli_channel import _reuse_or_canonical

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(os.path.dirname(HERE), "benchmarks", "compare")
if not os.path.isdir(COMPARE):
    pytest.skip("benchmarks/compare is not in this checkout", allow_module_level=True)
sys.path.insert(0, os.path.join(COMPARE, "adapters"))
sys.path.insert(0, COMPARE)
try:
    from circuits import FAMILIES, NOISE_MODELS, Spec, build, record_expression
    from sdim_adapter import to_sdim
finally:
    del sys.path[:2]

LARGE = (65537, 1000003, 2147483629)


def _reference(ir):
    """
    The circuit of the IR made one instruction at a time with CircuitInstruction's constructor.

    One gate name and one params dict per IR operation, shared by that operation's instructions,
    as one add_gate call shares them.  The params are written out here as add_gate stores them.
    """
    d = ir.d
    circuit = Circuit(ir.num_qudits, d)
    gate_data = circuit.gate_data
    names = {"R": "RESET", "M": "M", "H": "H", "H_INV": "H_INV", "CX": "CNOT", "CX_INV": "CNOT_INV",
             "DEP1": "N1", "XERR": "N1", "PAULI1": "N1", "DEP2": "N2", "TICK": "TICK",
             "DETECTOR": "DETECTOR", "OBSERVABLE": "LOGICAL_OBSERVABLE"}
    ops, records = [], 0
    for op in ir.ops:
        name = names[op.name].upper()
        t = list(op.targets)
        pairs = [(q, None) for q in t]
        if op.name in ("CX", "CX_INV", "DEP2"):
            pairs = list(zip(t[0::2], t[1::2]))
        if op.name == "DEP1":
            params = {"noise_channel": "d", "prob": op.args[0]}
        elif op.name == "XERR":
            params = {"noise_channel": "f", "prob": op.args[0]}
        elif op.name == "PAULI1":
            probs = {k: v for k, v in zip(("X*", "X*Z*", "Z*"), op.args) if v}
            params = {"pauli_probs": _reuse_or_canonical(probs, d, 1, "N1 pauli_probs")}
        elif op.name == "DEP2":
            params = {"prob": op.args[0]}
        elif op.name in ("DETECTOR", "OBSERVABLE"):
            params = {"expr": record_expression(op.terms, records, d)}
            pairs = [(None, None)]
        elif op.name == "TICK":
            params = {}
            pairs = [(None, None)]
        else:
            params = {}
        if op.name == "M":
            records += len(t)
        ops += [CircuitInstruction(gate_data, name, c, q, params=params) for c, q in pairs]
    circuit.operations = ops
    return circuit


SPECS = [(family, rotated, noise, fresh)
         for family in FAMILIES for rotated in ((True,) if family == "repetition" else (True, False))
         for noise in NOISE_MODELS for fresh in (False, True)]


@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
@pytest.mark.parametrize("family, rotated, noise, fresh", SPECS)
def test_comparison_circuits_equal_the_constructor_s(q, family, rotated, noise, fresh):
    for distance in (2, 3):
        ir = build(Spec(family, distance, d=q, rotated=rotated, noise=noise, p=0.001,
                        fresh_ancillas=fresh))
        got = to_sdim(ir)
        want = _reference(ir)
        # The pickle is taken first, before anything else reads the operations.
        assert pickle.dumps(got) == pickle.dumps(want)
        assert len(got.operations) == len(want.operations) > 0
        for a, b in zip(got.operations, want.operations):
            assert list(vars(a).items()) == list(vars(b).items())
            assert type(a.qudit_index) is type(b.qudit_index)
            assert type(a.target_index) is type(b.target_index)
        assert str(got) == str(want)
        assert got == want


@pytest.mark.parametrize("q", (3,) + LARGE)
def test_a_larger_comparison_circuit_equals_the_constructor_s(q):
    ir = build(Spec("surface", 7, d=q, noise="biased", p=0.001))
    got, want = to_sdim(ir), _reference(ir)
    assert pickle.dumps(got) == pickle.dumps(want)
    assert str(got) == str(want)


def _params(circuit):
    return [list(op.params.items()) for op in circuit.operations]


def _types(circuit):
    return [[type(v) for v in op.params.values()] for op in circuit.operations]


def test_equal_parameters_keep_their_own_values():
    c = Circuit(4, 3)
    c.add_gates("N1", [0, 1], prob=1)
    c.add_gates("N1", [2], prob=True)
    c.add_gates("N1", [3], prob=1.0)
    assert _params(c) == [[("prob", 1), ("noise_channel", "d")]] * 4
    assert _types(c) == [[int, str]] * 2 + [[bool, str], [float, str]]


def test_the_older_channel_name_is_renamed_on_every_call():
    c = Circuit(2, 3)
    for _ in range(3):
        c.add_gate("N1", 0, channel="f", prob=0.25)
    fresh = Circuit(2, 3)
    fresh.add_gate("N1", 0, channel="f", prob=0.25)
    assert _params(c) == _params(fresh) * 3 == [[("prob", 0.25), ("noise_channel", "f")]] * 3


@pytest.mark.parametrize("q", (3,) + LARGE)
def test_refused_parameters_are_refused_every_time(q):
    c = Circuit(4, q)
    c.add_gate("N1", 0, prob=0.5)
    for _ in range(2):
        with pytest.raises(ValueError, match="between 0 and 1"):
            c.add_gate("N1", 0, prob=1.5)
        with pytest.raises(ValueError, match="noise_channel"):
            c.add_gate("N1", 0, prob=0.5, noise_channel="x")
        with pytest.raises(ValueError, match="does not take"):
            c.add_gate("N1", 0, prob=0.5, probability=0.1)
    assert len(c.operations) == 1


def test_mul_is_checked_again_at_a_new_dimension():
    c = Circuit(2, 5)
    c.add_gate("MUL", 0, a=3)
    c.add_gate("MUL", 0, a=3)
    c.dimension = 3
    with pytest.raises(ValueError, match="coprime"):
        c.add_gate("MUL", 0, a=3)


def test_unhashable_parameters_are_checked_every_time():
    c = Circuit(4, 2)
    dist = [0.0] * 16
    dist[0], dist[5] = 0.75, 0.25
    c.add_gate("N2", 0, 1, prob_dist=dist)
    with pytest.raises(ValueError):
        c.add_gate("N2", 0, 1, prob_dist=dist[:8])
    c.add_gate("N1", 0, pauli_probs={"X": 0.25})
    with pytest.raises(ValueError):
        c.add_gate("N1", 0, pauli_probs={"X": 1.25})
    c.add_gate("N1", 0, pauli_probs=None, prob=0.5)
    c.add_gate("N1", 0, pauli_probs=None, prob=0.5)
    assert [list(op.params) for op in c.operations[-2:]] == [["prob", "noise_channel"]] * 2


def test_the_cache_is_not_pickled():
    c = Circuit(2, 3)
    c.add_gate("N1", 0, prob=0.5)
    c.add_gate("H", 1)
    assert "_checked" not in vars(c)
    copied = pickle.loads(pickle.dumps(c))
    assert "_checked" not in vars(copied) and copied == c
    fresh = Circuit(2, 3, list(c.operations), c.gate_data)
    assert pickle.dumps(c) == pickle.dumps(fresh)


def test_add_gate_reads_a_numpy_array_as_add_gates_does():
    np = pytest.importorskip("numpy")
    for qudits in (np.arange(4), np.array([3, 1], dtype=np.uint8), np.array([2**40], dtype=np.uint64)):
        one, bulk = Circuit(8, 3), Circuit(8, 3)
        one.add_gate("M", qudits)
        bulk.add_gates("M", qudits)
        assert [op.qudit_index for op in one.operations] == [int(q) for q in qudits]
        assert all(type(op.qudit_index) is int for op in one.operations)
        assert pickle.dumps(one) == pickle.dumps(bulk)




@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
@pytest.mark.parametrize("python_copy", (False, True))
def test_the_default_gate_table_equals_the_one_built_gate_by_gate(monkeypatch, q, python_copy):
    import sdim.gatedata as gatedata
    if python_copy:     # else sdim._native.gate_table_copy, when the extension is loaded
        monkeypatch.setattr(gatedata, "_copy_table", gatedata._no_copy_table)
    copied = gatedata.GateData(q)
    monkeypatch.setattr(gatedata, "_DEFAULT_GATES", [])
    built = gatedata.GateData(q)
    assert pickle.dumps(copied) == pickle.dumps(built) and copied == built
    assert list(vars(copied).items()) == list(vars(built).items())
    for a, b in zip(copied.gateMap.values(), built.gateMap.values()):
        assert list(vars(a).items()) == list(vars(b).items())
    # Each table has its own gates and defaults, which a caller may change.
    other = gatedata.GateData(q)
    assert other.gateMap["N1"] is not copied.gateMap["N1"]
    assert other.gateMap["N1"].defaults is not copied.gateMap["N1"].defaults
    other.gateMap["N1"].defaults["prob"] = 0.5
    assert gatedata.GateData(q).gateMap["N1"].defaults["prob"] == 0.01


_FAILING_MALLOC = """
#include <stddef.h>
extern void *__libc_malloc(size_t), *__libc_calloc(size_t, size_t), *__libc_realloc(void *, size_t);
static __thread long left = -1;
static __thread int fired;
static int now(void) { return left >= 0 && left-- == 0 ? (fired = 1) : 0; }
void *malloc(size_t n) { return now() ? NULL : __libc_malloc(n); }
void *calloc(size_t n, size_t m) { return now() ? NULL : __libc_calloc(n, m); }
void *realloc(void *p, size_t n) { return now() ? NULL : __libc_realloc(p, n); }
void fail_malloc(long number) { fired = 0; left = number; }
int stop_failing(void) { left = -1; return fired; }
"""

_FIRST_CALLS_WITHOUT_MEMORY = """
import ctypes
import os
import sys
from sdim import Circuit, _backend
from sdim import _backend

assert _backend._native() is not None
shim = ctypes.CDLL(None)
shim.fail_malloc.argtypes = [ctypes.c_long]

old = []

def new():
    return Circuit(3, 3)

def changed():
    circuit = Circuit(3, 3)
    circuit.gate_data.gateMap["H"].note = 1      # so its table is no copy of the default one
    return circuit

def freed():
    # Frees two circuits, one with a table of its own. The extension hears of it in a callback of CPython.
    old.clear()
    return Circuit(3, 3)

def one(circuit):
    circuit.add_gate("H", 0)
    circuit.add_gate("N1", 1, prob=0.25)

def rows(circuit):
    circuit._append_rows([("H", 0, None, None), ("N1", 1, None, {"prob": 0.25})])

def read(circuit):
    return [(op.name, op.qudit_index, op.params) for op in circuit.operations]

def child(make, calls, number):
    # The calls that Python has checked once go through the extension. This circuit is freed before the count.
    calls(Circuit(3, 3))
    want = [("H", 0, {}), ("N1", 1, {"noise_channel": "d", "prob": 0.25})]
    held = make() if make is changed else None
    if make is freed:
        old[:] = [changed(), new()]
        for circuit in old:
            calls(circuit)
        del circuit
    shim.fail_malloc(number)
    try:
        circuit = make() if held is None else held
        calls(circuit)
        done = True
    except (MemoryError, RuntimeError) as error:
        # CPython's RLock() says it with a RuntimeError.
        assert type(error) is MemoryError or str(error) == "can't allocate lock"
        done = False
    fired = shim.stop_failing()
    if done:
        assert [(a, b, c or {}) for a, b, c in read(circuit)] == want
    for build in (new, changed, new):
        again = build()
        calls(again)
        assert [(a, b, c or {}) for a, b, c in read(again)] == want
    return 0 if fired else 3

for make in (new, changed, freed):
    for calls in (one, rows):
        number, bad = 0, []
        while True:
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    code = child(make, calls, number)
                except BaseException:
                    import traceback
                    traceback.print_exc()
                finally:
                    os._exit(code)
            status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
            if status == 3:
                break
            if status:
                bad.append((number, status))
            number += 1
        print(make.__name__, calls.__name__, number > 0, bad)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux") or _backend._native() is None,
                    reason="replaces the malloc of glibc under the extension")
def test_the_first_calls_without_memory_do_not_end_the_process(tmp_path):
    """Each malloc of the first calls fails once, in a process of its own. A call raises MemoryError or is done whole."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("needs a C compiler")
    if "san" in os.environ.get("LD_PRELOAD", ""):
        pytest.skip("a sanitizer has a malloc of its own")
    source, shim = tmp_path / "shim.c", tmp_path / "shim.so"
    source.write_text(_FAILING_MALLOC)
    built = subprocess.run([compiler, "-shared", "-fPIC", "-O1", "-fno-builtin", "-o", str(shim), str(source)],
                           capture_output=True, text=True)
    if built.returncode:
        pytest.skip("cannot build the library here")         # not glibc, say
    done = subprocess.run([sys.executable, "-P", "-c", _FIRST_CALLS_WITHOUT_MEMORY], capture_output=True, text=True,
                          env={**os.environ, "LD_PRELOAD": str(shim)})
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.split("\n")[:-1] == [f"{make} {calls} True []" for make in ("new", "changed", "freed")
                                            for calls in ("one", "rows")], done.stdout + done.stderr[-3000:]
