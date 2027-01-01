"""
What reads the store of a circuit in C++, as the first thing that a process does with the extension.

The extension learns the slots of an _OperationStore at the first use of one of them.  Every native entry and every caller
in Python has to do the same before the first add_gate as after it.  A child process imports sdim, which may load the
extension but doesn't tell it the slots, and forks once for each case, so each case is the first call.
"""
import json
import os
import pickle
import subprocess
import sys

import pytest

import sdim
from sdim import Circuit, _backend

NATIVE = _backend._native() is not None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="forks for each case")

_FORKS = r'''
import json, os, pickle, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import sdim._streams
from sdim import Circuit, Program
from sdim import circuit as module

given = json.loads(sys.stdin.read())

def result(case):
    try:
        return json.loads(json.dumps(case()))
    except BaseException as error:
        return f"raised {type(error).__name__}: {error}"

def start(case):
    read, write = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read)
        with os.fdopen(write, "w") as file:
            file.write(json.dumps(result(case)))
        os._exit(0)
    os.close(write)
    return child, read

def in_forks(cases, at_once=4):
    """{name: what case() returns, or how its process ended}, each in a process of its own."""
    out, running, waiting = {}, [], list(cases.items())
    while running or waiting:
        while waiting and len(running) < at_once:
            name, case = waiting.pop(0)
            running.append((name, *start(case)))
        name, child, read = running.pop(0)
        with os.fdopen(read) as file:
            text = file.read()
        status = os.waitpid(child, 0)[1]
        out[name] = json.loads(text) if status == 0 else f"ended with status {status}"
    return out

def after_an_append(cases):
    """The same with all cases in one process, after an append, which has always told the extension the slots."""
    def all_of_them():
        Circuit(1).add_gate("H", 0)
        return {name: result(case) for name, case in cases.items()}
    return in_forks({"all": all_of_them})["all"]
'''

_ENTRIES = _FORKS + r'''
import re
import sdim._native as native                       # as it is before sdim configures it
from sdim.circuit import CircuitInstruction, _EMPTY, _OperationStore

none, one = np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
bits, flags = np.zeros(8, dtype=np.uint8), np.zeros(64, dtype=bool)
wide = np.zeros((2, 2), dtype=np.uint32)
table = np.zeros(64, dtype=np.int64)
names = ("X", "X", "X")
CALLS = {
    "circuit_again": lambda s, c: (c, c, 1, _OperationStore),
    "flat_ops": lambda s, c: (s, 2, 2, {}),
    "flat_store_log": lambda s, c: (s, {}, 2, 3, {}, "scalar", 1 << 20),
    "flat_store_shot": lambda s, c: (s, {}, 2, 3, {}, False, (1, 1), "scalar"),
    "loop_reference_prep": lambda s, c: (s, 2, 2, 2, "", flags, table, table, flags, flags, table, table, 0, flags, flags,
                                         None, False, {}),
    "pauli_store_string_qubits": lambda s, c: (s, bits, False, True),
    "pauli_store_string_qudits": lambda s, c: (s, wide, 3, False),
    "pauli_store_words_qubits": lambda s, c: (s, bits),
    "pauli_store_words_qudits": lambda s, c: (s, 2, 3),
    "periods_maybe": lambda s, c: (s, 1, 20, [14]),
    "store_again": lambda s, c: (s, s, 1),
    "store_append": lambda s, c: (s, ()),
    "store_arrays": lambda s, c: (s,),
    "store_close_loop": lambda s, c: (s,),
    "store_cut": lambda s, c: (s, 0, 0),
    "store_fits_shot": lambda s, c: (s, 2),
    "store_has_gate": lambda s, c: (s, bytes(64)),
    "store_instructions": lambda s, c: (s, CircuitInstruction, 0, 0),
    "store_length": lambda s, c: (s,),
    "store_counts": lambda s, c: (s,),
    "store_open_loop": lambda s, c: (s, 2),
    "store_params": lambda s, c: (s, 0),
    "store_params_list": lambda s, c: (s, 0),
    "store_put_calls": lambda s, c: (s, s, None),
    "store_record_row": lambda s, c: (s, c.gate_data, 33, *names[:2], (), (), [0], -1, 1),
    "store_slice": lambda s, c: (s, s, 0, 0),
    "store_sums": lambda s, c: (s, none, none),
    "store_sums_in_range": lambda s, c: (s, {}),
    "store_terms_row": lambda s, c: (s, c.gate_data, 19, *names[:2], [], [], 2, 0),
    "store_terms_rows": lambda s, c: (s, (), none, none, none, 2, 0),
    "store_tuples": lambda s, c: (s, 0, 0),
    "store_unfold": lambda s, c: (s, 0, 0),
    "write_chp": lambda s, c: (s, [], str, str),
}

def case(name, make):
    circuit = make()
    store = circuit.__dict__["operations"]
    assert type(store) is _OperationStore
    try:
        made = "gave " + repr(getattr(native, name)(*CALLS[name](store, circuit)))
    except (TypeError, ValueError, IndexError) as error:
        assert "incompatible function arguments" not in str(error), str(error)
        made = f"raised {type(error).__name__}: {error}"
    return re.sub("0x[0-9a-f]+", "", made)

cases = {}
for name in CALLS:
    for kind, make in (("empty", lambda: Circuit(2, 3)), ("copy", lambda: Circuit(2, 3).copy())):
        cases[f"{name} {kind}"] = lambda name=name, make=make: case(name, make)
takes_store = [name for name in dir(native) if "(store: object" in (getattr(native, name).__doc__ or "")]
print(json.dumps([sorted(set(takes_store) - set(CALLS)), in_forks(cases), after_an_append(cases)]))
'''

_CALLERS = _FORKS + r'''
import random

def pauli(name, circuit):
    from sdim._pauli_string import PauliString
    return str(getattr(PauliString([1, 0], [0, 1], circuit.dimension), name)(circuit))

def tableau(circuit):
    from sdim._clifford_tableau import CliffordTableau
    made = CliffordTableau.from_circuit(circuit)
    return [str(p) for p in (*made.xs, *made.zs)]

def pauli_run(circuit):
    from sdim._pauli_run import PauliRun
    from sdim._pauli_string import PauliString
    return str(PauliString([1, 1], [0, 1], circuit.dimension).after(PauliRun(circuit)))

def symbols(circuit):
    from sdim._symbol_run import SymbolRun
    made = SymbolRun(circuit)
    return [made.constant.tolist(), made.start.tolist(), made.symbol.tolist()]

def symbol_tableau(circuit):
    from sdim._symbol_tableau import SymbolTableau
    made = SymbolTableau(circuit)
    return [str(p) for p in made.tableau.zs]

def fixed(circuit):
    from sdim._fixed_records import FixedRecords
    return len(FixedRecords(circuit))

def seeded(run):
    np.random.seed(5)
    random.seed(5)
    return run()

def samples(name, shots, fills, circuit):
    sdim._streams.EVENTS = bool(fills)
    return seeded(lambda: np.asarray(getattr(Program(circuit), name)(shots)).tolist())

def detectors(circuit):
    return seeded(lambda: [np.asarray(part).tolist() for part in Program(circuit).sample_detectors(3)])

def simulate(circuit):
    program = Program(circuit)
    seeded(program.simulate)
    return program.stabilizer_tableau.x_block.tolist()

def error_model(circuit):
    from sdim import dem
    return str(dem.DetectorErrorModel.from_circuit(circuit)) if hasattr(dem.DetectorErrorModel, "from_circuit") else None

def written(circuit):
    import tempfile
    from sdim.circuit_io import read_circuit, write_circuit
    with tempfile.TemporaryDirectory() as folder:
        write_circuit(circuit, "made.chp", directory=folder)
        with open(os.path.join(folder, "made.chp")) as file:
            return file.read()

def as_stim(circuit):
    from sdim.stim_io import to_stim
    return str(to_stim(circuit)) if circuit.dimension == 2 else None

def periods(circuit):
    from sdim import _periods
    return [name for name in dir(_periods) if name == "find_periods"] and repr(_periods.find_periods(circuit.operations))

def added(circuit):
    twice = circuit.copy()
    twice += circuit
    twice += circuit
    return [(op.gate_id, op.qudit_index, op.target_index) for op in twice.operations]

CALLERS = {
    "PauliString.after": lambda c: pauli("after", c), "PauliString.before": lambda c: pauli("before", c),
    "CliffordTableau.from_circuit": tableau, "PauliRun": pauli_run, "SymbolRun": symbols, "SymbolTableau": symbol_tableau,
    "FixedRecords": fixed, "simulate": simulate, "write_circuit": written, "to_stim": as_stim, "added": added,
    "operations": lambda c: len(c.operations), "sample_detectors": detectors,
    "one shot": lambda c: samples("sample_measurements", 1, False, c),
    "shots": lambda c: samples("sample_measurements", 5, False, c),
    "one shot with fills": lambda c: samples("sample_measurements", 1, True, c),
    "shots with fills": lambda c: samples("sample_measurements", 5, True, c),
}

def from_stim(text=given["stim"]):
    from sdim.stim_io import from_stim
    made = from_stim(text)
    return made if isinstance(made, Circuit) else made[0]

KINDS = {
    "empty": lambda q: Circuit(2, q),
    "copy": lambda q: Circuit(2, q).copy(),
    "unpickled": lambda q: pickle.loads(bytes.fromhex(given["gates"][str(q)])),
    "unpickled empty": lambda q: pickle.loads(bytes.fromhex(given["nothing"][str(q)])),
    "from_stim": lambda q: from_stim(),
}

def without_measurements(circuit):
    made = Circuit(circuit.num_qudits, circuit.dimension)
    made.operations = [op for op in circuit.operations if op.gate_name != "M"]
    return made

UNITARY = ("PauliString.after", "PauliString.before", "CliffordTableau.from_circuit", "PauliRun")

cases = {}
for name, call in CALLERS.items():
    for kind, make in KINDS.items():
        for q in (2, 3) if kind != "from_stim" else (2,):
            key = f"{name}, {kind}, q = {q}"
            if name in UNITARY and kind == "from_stim":
                make = lambda q: from_stim("H 0\nCX 0 1\n")
            elif name in UNITARY and kind == "unpickled":
                make = (lambda q, made=KINDS[kind]: without_measurements(made(q)))
            cases[key] = lambda call=call, make=make, q=q: call(make(q))
assert module._NATIVE_STORE[0] is None
if "SDIM_NO_NATIVE" in os.environ:
    import numba        # once, and not in each process
print(json.dumps([in_forks(cases), after_an_append(cases)]))
'''


def child(code, given, native=True):
    environment = {k: v for k, v in os.environ.items() if k != "SDIM_NO_NATIVE"}
    if not native:
        environment["SDIM_NO_NATIVE"] = "1"
    done = subprocess.run([sys.executable, "-c", code, ROOT], input=json.dumps(given), capture_output=True, text=True,
                          env=environment)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
def test_every_native_entry_works_as_the_first_call():
    without_a_case, first, later = child(_ENTRIES, {})
    assert not without_a_case
    assert first == later
    assert not {name: how for name, how in first.items() if not how.startswith(("gave", "raised"))}
    assert not {name: how for name, how in first.items() if "AssertionError" in how}


@pytest.mark.parametrize("native", (True, False))
def test_every_caller_works_as_the_first_call(native):
    if native and not NATIVE:
        pytest.skip("needs the extension")
    circuits = {}
    for q in (2, 3):
        circuit = Circuit(2, q)
        circuit.add_gate("H", 0)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("P", 1)
        circuit.add_gate("M", [0, 1])
        circuits[q] = pickle.dumps(circuit).hex()
    first, later = child(_CALLERS, {"gates": circuits, "nothing": {q: pickle.dumps(Circuit(2, q)).hex() for q in (2, 3)},
                                    "stim": "H 0\nCX 0 1\nM 0 1\n"}, native)
    assert first == later
    wrong = {name: how for name, how in first.items() if isinstance(how, str)
             and how.startswith(("ended", "raised"))}
    assert not wrong
    assert len(first) > 100
