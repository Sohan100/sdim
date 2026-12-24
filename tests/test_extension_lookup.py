"""An error while sdim._native is loaded that can pass does not switch the extension off for good."""
import os
import subprocess
import sys

import pytest

from sdim import _backend

needs_native = pytest.mark.skipif(not _backend.native_available(), reason="needs the C++ extension")


def _run(code, **variables):
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, **variables}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@needs_native
@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no limit on file descriptors to set")
def test_no_file_descriptor_during_the_first_circuit():
    _run("""
import importlib.machinery, resource
import sdim
import sdim.circuit as module
from sdim import Circuit, _extension, gatedata
import linecache, traceback
limits = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (0, limits[1]))
try:
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
finally:
    resource.setrlimit(resource.RLIMIT_NOFILE, limits)
assert module._NATIVE_STORE == [None] and _extension._module is None and _extension.error
for _ in range(8):
    circuit.add_gate("N1", 1, prob=0.25, noise_channel="d")
assert module._NATIVE_STORE[0] is _extension._module and _extension._module
assert module._append_known is _extension._module.append_known
from sdim import _backend
assert _backend.backend() == "native"
Circuit(2, 3)
assert gatedata._copy_table is _extension._module.gate_table_copy
assert [op.gate_name for op in circuit.operations] == ["H"] + 8 * ["N1"]
assert (circuit * 20).copy().operations[180 - 1].params == {"prob": 0.25, "noise_channel": "d"}
""")


@needs_native
def test_backend_names_what_the_store_uses():
    _run("""
import sdim._extension as extension
from importlib import import_module
import importlib
def failing(name, *args):
    if name != "._native":
        return import_module(name, *args)
    raise ImportError("no file descriptor")
importlib.import_module = failing
from sdim import Circuit, _backend
import sdim.circuit as module
circuit = Circuit(2, 3)
circuit.add_gate("H", 0)
assert _backend.backend() == "numba" and "no file descriptor" in _backend.report()
importlib.import_module = import_module
while _backend.backend() == "numba":
    assert module._NATIVE_STORE == [None] and extension._asked < 40
assert module._NATIVE_STORE == [extension._module]
""")


def test_an_error_that_stays_is_not_tried_for_ever():
    _run("""
import importlib
import sdim._extension as extension
tries, import_module = [], importlib.import_module
def failing(name, *args):
    if name != "._native":
        return import_module(name, *args)
    tries.append(1)
    raise ImportError("undefined symbol")
importlib.import_module = failing
extension._MAX_TRIES = 5
from sdim import Circuit, _backend
import sdim.circuit as module
circuit = Circuit(2, 3)
for k in range(100):
    circuit.add_gate("H", k % 2)
assert len(tries) == 5 and module._append_known is module._no_append_known
assert _backend.backend() == "numba" and "undefined symbol" in _backend.report()
""", SDIM_NO_NATIVE="")


def test_the_tries_get_rarer():
    """At the first question, and at the 2nd, 4th, 8th, ... one, as each try costs a search of the folders."""
    _run("""
import importlib
import sdim._extension as extension
import_module = importlib.import_module
def failing(name, *args):
    if name != "._native":
        return import_module(name, *args)
    raise OSError("too many open files")
importlib.import_module = failing
extension._module, extension._tries, extension._asked = None, 0, 0
at = []
for question in range(1, 101):
    before = extension._tries
    assert extension.load() is None
    if extension._tries != before:
        at.append(question)
assert at == [1, 2, 4, 8, 16, 32, 64], at
""", SDIM_NO_NATIVE="")


@pytest.mark.parametrize("missing", [True, False])
def test_a_missing_extension_and_the_switch_are_for_good(missing):
    _run(f"""
import importlib, os
import sdim._extension as extension
tries, import_module = [], importlib.import_module
def failing(name, *args):
    if name != "._native":
        return import_module(name, *args)
    tries.append(1)
    raise ModuleNotFoundError("No module named 'sdim._native'", name="sdim._native")
importlib.import_module = failing
if not {missing}:
    os.environ["SDIM_NO_NATIVE"] = "1"
from sdim import Circuit, _backend
import sdim.circuit as module
Circuit(2, 3).add_gate("H", 0)
assert module._append_known is module._no_append_known
os.environ["SDIM_NO_NATIVE"] = ""
Circuit(2, 3).add_gate("H", 0)
assert module._append_known is module._no_append_known and module._NATIVE_STORE == [None]
assert len(tries) == {missing:d}
assert not {missing} or _backend.backend() == "numba"
""", SDIM_NO_NATIVE="")
