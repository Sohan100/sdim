"""
Reading a text leaves the C++ side of the stores to the first call that needs it. Every such call has to ask
circuit._native_store for it: one that reads circuit._NATIVE_STORE itself finds None there and takes the slow way in Python.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sdim import _backend, _observable_sums, circuit as module, stim_io

ROOT = Path(module.__file__).resolve().parents[1]
needs_native = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")


def uses(tree, name, inside=""):
    for node in ast.iter_child_nodes(tree):
        if name in (getattr(node, "id", None), getattr(node, "attr", None), getattr(node, "value", None)) \
                or isinstance(node, ast.alias) and node.name == name:
            yield inside
        yield from uses(node, name, node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else inside)


def test_only_the_lookup_reads_the_list():
    assert [*uses(ast.parse("def f():\n    g(c._NATIVE_STORE[0])\nfrom a import _NATIVE_STORE as b\nx = '_NATIVE_STORE'"), "_NATIVE_STORE")] == ["f", "", ""]
    found = {}
    sources = [*Path(module.__file__).parent.rglob("*.py"), *(ROOT / "shepherd" / "src").rglob("*.py")]
    assert len(sources) > 50
    for path in sources:
        text = path.read_text(encoding="utf-8")
        if "_NATIVE_STORE" in text:
            found[path.name] = {*uses(ast.parse(text), "_NATIVE_STORE")}
    assert found == {"circuit.py": {"", "_load_store", "_native_store"}}, "ask circuit._native_store() instead"


# What the first use of a read circuit calls, in the extension and in Python, with the stores set up before it or not.
SCRIPT = r"""
import collections, json, os, sys, traceback
import numpy
import sdim, sdim.circuit, sdim.stim_io, sdim.program, sdim.dem, sdim.magic, sdim.attempts, sdim._periods, sdim._observable_sums
from sdim import _extension, circuit as module
from sdim.stim_io import from_stim, to_stim

LOOP = "R 0 1 2\nREPEAT 9 {\n X_ERROR(0.1) 0 1\n CX 0 2 1 2\n MR 2\n DETECTOR rec[-1]\n}\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
TEXTS = {
    "loop": LOOP,
    "flat": "R 0 1\n" + "X_ERROR(0.1) 0\nCX 0 1\nMR 1\nDETECTOR rec[-1]\n" * 400 + "M 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "sums": LOOP + "OBSERVABLE_INCLUDE(0) rec[-2]\n",
}
Program, Model = sdim.program.Program, sdim.dem.DetectorErrorModel

def iadd(c):
    c += c
def add_gate(c):
    c.add_gate("H", 0)
def add_gates(c):
    c.add_gates("H", [0, 1])
USES = dict(
    model=Model.from_circuit,
    sampler=lambda c: Model.from_circuit(c).compile_sampler(seed=1).sample(5),
    magic=lambda c: sdim.magic.compile_sampler(c, seed=1).sample(5),
    attempts=lambda c: sdim.attempts.compile_attempts(c, [0] * Model.from_circuit(c).num_detectors),
    decisions=lambda c: sdim.attempts.compile_attempts(c, [0] * Model.from_circuit(c).num_detectors, decisions=True),
    simulate=lambda c: Program(c).simulate(shots=2),
    shot=lambda c: Program(c).simulate(),
    detectors=lambda c: Program(c).sample_detectors(20),
    repeat=lambda c: sdim._observable_sums.repeat([c]),
    repeats=lambda c: sdim._observable_sums.repeat([c, c]),
    periods=lambda c: sdim._periods.find_periods(c, min_rows=1),
    length=lambda c: len(c.__dict__["operations"]),
    flat=lambda c: c.__dict__["operations"].flat(),
    arrays=lambda c: c.__dict__["operations"].block_arrays(),
    operations=lambda c: c.operations,
    first=lambda c: c.__dict__["operations"][0],
    add=lambda c: c + c, iadd=iadd, times=lambda c: c * 3, copy=lambda c: c.copy(), text=to_stim,
    add_gate=add_gate, add_gates=add_gates,
)
native, seen = _extension.load(), collections.Counter()
SETUP = {"_first_append_known", "circuit_append_configure", "store_configure", "_load_store", "_native_store", "loaded", "load"}

def counted(name, call):
    def count(*args, **kwargs):
        seen["C++ " + name] += 1
        return call(*args, **kwargs)
    return count

def watch(frame, event, arg):
    name = frame.f_code.co_name
    if event == "call" and f"{os.sep}sdim{os.sep}" in frame.f_code.co_filename and name not in SETUP:
        seen[name] += 1

for name, call in [*vars(native).items()]:
    if type(call).__name__ == "nb_func" and name not in SETUP:
        setattr(native, name, counted(name, call))
from_stim("H 0\nM 0\n", 3)
assert module._NATIVE_STORE == [None]
for text in TEXTS:
    for name, use in USES.items():
        for ready in (True, False):
            sys.stdout.flush()
            if not os.fork():
                died = 1
                try:
                    c = from_stim(TEXTS[text], 3)
                    assert module._NATIVE_STORE == [None] and c.__dict__["operations"].unread is not None
                    if ready:
                        module._load_store()
                    seen.clear()
                    sys.setprofile(watch)
                    try:
                        use(c)
                        error = None
                    except ValueError as caught:
                        error = str(caught)
                    sys.setprofile(None)
                    print(json.dumps([text, name, ready, error, c.__dict__["operations"].unread is not None
                                      if type(c.__dict__["operations"]) is module._OperationStore else None, seen,
                                      module._NATIVE_STORE != [None]]))
                    sys.stdout.flush()
                    died = 0
                finally:
                    if died:
                        traceback.print_exc()
                    os._exit(died)
            assert not os.wait()[1]
"""


@needs_native
@pytest.mark.skipif(not hasattr(os, "fork"), reason="starts from one import with os.fork")
def test_the_first_use_after_a_read_takes_the_native_way():
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", SCRIPT], capture_output=True, text=True, timeout=300,
                         env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONHASHSEED": "0"})
    assert not run.returncode, run.stderr
    lines = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(lines) == 2 * 3 * 23, run.stderr
    wrong = {}
    for (text, name, _, *ready, _), (_, _, _, *first, _) in zip(lines[::2], lines[1::2]):
        if ready != first:
            calls = {key: (ready[2].get(key, 0), first[2].get(key, 0)) for key in {**ready[2], **first[2]}}
            wrong[text, name] = ready[:2], first[:2], {key: both for key, both in calls.items() if both[0] != both[1]}
    assert not wrong
    # Only two unread texts at once go to the code in Python for their observables.
    for text, name, _, _, _, calls, _ in lines:
        assert "_repeats" not in calls or name == "repeats", (text, name)
    # The error model needs no arrays of a text that is as its lines say, and no stores.
    assert [line[4] for line in lines if line[:2] == ["loop", "model"]] == [True, True]
    assert [line[6] for line in lines if line[:2] == ["loop", "model"]] == [True, False]


@needs_native
@pytest.mark.parametrize("text", ["M 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n", "M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n",
                                  "REPEAT 3 {\nM 0\n}\nOBSERVABLE_INCLUDE(1) rec[-1]\n", "M 0\n"])
def test_an_unread_text_has_no_repeated_index_as_the_extension_says(text):
    circuit = stim_io.from_stim(text, 3)
    assert circuit.__dict__["operations"].unread is not None
    assert _observable_sums.repeat([circuit]) is False
    assert module._native_store().indices_repeat([circuit]) is False
    assert circuit.__dict__["operations"].unread is not None
