"""
The C++ functions that take the store of a circuit, called first in a new process: before the first add_gate, which
prepares the others.
"""
import os
import pathlib
import re
import subprocess
import sys

import pytest

from sdim import Circuit, _backend
from sdim.circuit_io import read_circuit, write_circuit

SOURCES = pathlib.Path(__file__).resolve().parent.parent / "native" / "src"
native = pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")


def _run(code, *args):
    path = os.pathsep.join([str(pathlib.Path(Circuit.__init__.__code__.co_filename).parent.parent), *sys.path])
    done = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "PYTHONPATH": path})
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    return done.stdout


CIRCUITS = {
    "constructor": "circuit = Circuit(2, 3)",
    "copy": "circuit = Circuit(2, 3).copy()",
    "sum": "circuit = Circuit(2, 3); circuit += Circuit(2, 3)",
    "chp": "circuit = read_circuit(sys.argv[2])",
    "pickle": "circuit = pickle.loads(bytes.fromhex(sys.argv[3]))",
    "deepcopy": "circuit = copy.deepcopy(Circuit(2, 3))",
}


@pytest.mark.parametrize("made", CIRCUITS)
@pytest.mark.parametrize("thread", [False, True])
def test_an_empty_circuit_is_written_first(tmp_path, made, thread):
    import pickle
    source = write_circuit(Circuit(2, 3), "source.chp", directory=str(tmp_path))
    code = f"""
import copy, pickle, sys, threading
from sdim import Circuit
from sdim.circuit_io import read_circuit, write_circuit
{CIRCUITS[made]}
def write():
    write_circuit(circuit, "made.chp", directory=sys.argv[1])
if {thread}:
    threads = [threading.Thread(target=write) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
else:
    write()
circuit.add_gate("H", 0)
assert [op.gate_name for op in circuit.operations] == ["H"]
"""
    _run(code, str(tmp_path), source, pickle.dumps(Circuit(2, 3)).hex())
    assert (tmp_path / "made.chp").read_text() == pathlib.Path(source).read_text()
    assert read_circuit(str(tmp_path / "made.chp")).num_qudits == 2


# Function: the other arguments of a call with a store.
CALLS = {
    "write_chp": "[], str, str", "store_has_gate": "bytes(64)", "flat_ops": "1, 2, {}", "periods_maybe": "1, 20, [14]",
    "store_length": "", "store_fits_shot": "2", "store_counts": "", "store_arrays": "", "store_tuples": "0, 0", "store_params_list": "0", "store_params": "0",
    "store_instructions": "object, 0, 0", "store_unfold": "0, 0", "store_slice": "store, 0, 0", "store_again": "store, 0",
    "store_put_calls": "store, None", "store_cut": "0, 0", "store_open_loop": "1", "store_close_loop": "",
    "store_append": "()", "symbol_values_of_store": "1, 2, True, 'scalar', 0, 0, 1",
    "symbol_kept_shots": "1, 2, True, 'scalar', 0, 1",
}


@native
@pytest.mark.parametrize("name", CALLS)
def test_a_native_function_is_called_first(name):
    """It returns or raises for an empty store, and raises for what is no store."""
    if not hasattr(_backend._native(), name):
        pytest.skip("this extension does not have it")
    _run(f"""
from sdim import _native
from sdim.circuit import _OperationStore
class Other:
    __slots__ = tuple("abcdefghijkl")
for store in (_OperationStore(), object(), [], None, Other(), _OperationStore()):
    try:
        _native.{name}(store, {CALLS[name]})
    except (TypeError, ValueError, IndexError) as error:
        failed = error
    else:
        failed = None
    assert type(store) is _OperationStore or type(failed) is TypeError, store
""")




@pytest.mark.skipif(not SOURCES.is_dir(), reason="needs the sources of the extension")
def test_every_native_function_checks_its_store():
    """A function that is bound to Python and has a parameter `store` starts with a check of it, or calls one that does."""
    texts = {path.name: path.read_text() for path in SOURCES.glob("*.cpp")}
    functions, checked, bound = {}, set(), set()
    for name, text in texts.items():
        for match in re.finditer(r"\b(\w+)\(([^;{}()]*\bnb::handle store\b[^;{}]*?)\)(?: const| override)* \{", text):
            depth, at = 1, match.end()
            while depth:
                depth += {"{": 1, "}": -1}.get(text[at], 0)
                at += 1
            functions[match[1]] = text[match.end():at]
        bound |= set(re.findall(r"def\(\"\w+\",\s*&(?:\w+::)*(\w+)", text))
        for match in re.finditer(r"\]\(([^()]*\bnb::handle store\b[^()]*)\)[^{;]*\{\s*([^;]*;)", text):
            assert match[2].startswith("check_store(store)"), (name, match[0])
    for _ in range(4):
        for name, body in functions.items():
            called = re.search(r"(?<![.>\w])(\w+)\(store\b", body)
            if called and (called[1] == "check_store" or called[1] in checked):
                checked.add(name)
    found = set(functions) & bound
    assert len(found) > 15
    assert found - checked == set()
