"""An error while sdim._native is loaded that can pass does not switch the extension off for good."""
import contextlib
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, frame_events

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


_ROWS = """
import random, resource
import numpy as np
import numba, scipy.sparse, scipy.linalg            # so that only the extension is not to be had below
from sdim import Circuit, Program, dem, magic, program, _magic_xdem, _extension, _geometric, dem_fast, _magic_sample
from sdim.dem import DetectorErrorModel
from sdim import _backend

def circuit(magic_gate):
    c = Circuit(4, 3)
    for r in range(3):
        for k in range(4):
            c.add_gate("H", k)
            if magic_gate and k == 1:
                c.add_gate("T", k)
            c.add_gate("N1", k, prob=0.2, noise_channel="d")
            if magic_gate and k == 1:
                c.add_gate("T_INV", k)
            c.add_gate("H_INV", k)
        for k in range(4):
            c.add_gate("M", k)
            if r:
                c.add_gate("DETECTOR", expr="rec[-1] - rec[-5]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c

def rows(sampler, model, program):
    np.random.seed(1)
    random.seed(1)
    drawn = [dem.CompiledDemSampler(model, 5).sample(700)]
    drawn += [sampler.sample(700), sampler.sample(300)]
    drawn += [program.sample_detectors(700), program.sample_detectors(100000)]
    return [np.asarray(a) for pair in drawn for a in pair[:2]]
"""


@needs_native
@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no limit on file descriptors to set")
@pytest.mark.parametrize("moment", ["no file descriptor", "without native"])
def test_one_moment_without_the_extension_is_not_kept(moment):
    """What asks for the extension first in such a moment gets it later, with the same rows."""
    _run(_ROWS + f"""
first = {moment!r}
import contextlib

@contextlib.contextmanager
def no_file():
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, limits[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)

moment = no_file if first == "no file descriptor" else _backend._without_native
with moment():
    assert dem._native_walk() is None and not program._mt_reader() and _magic_xdem._native_redraw() is None
with _backend._without_native():
    model = DetectorErrorModel.from_circuit(circuit(False))
    sampler = magic.MagicSampler(magic.model(circuit(True)), seed=4)
    kept = Program(circuit(False))
    want = rows(magic.MagicSampler(magic.model(circuit(True)), seed=4), model, kept)
    assert sampler._shot_walk() is None and sampler._free_walk(1000) is None
while _backend._native() is None:
    assert _extension._asked < 40
found = rows(sampler, model, kept)
assert len(found) == len(want) and all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(found, want))
assert dem._native_walk() is not None and program._mt_reader() and _magic_xdem._native_redraw() is not None
assert sampler._shot_walk() is not None
""")


@needs_native
def test_an_event_layout_asks_again(monkeypatch):
    """The C++ runner of a layout that was first used without the extension."""
    kept, native = [], frame_events._Layout.native

    def noted(layout):
        kept.append((layout, native(layout)))
        return kept[-1][1]
    monkeypatch.setattr(frame_events._Layout, "native", noted)
    circuit = Circuit(3, 2)
    for r in range(3):
        circuit.add_gate("N1", [0, 1, 2], prob=0.01, noise_channel="f")
        for k in range(3):
            circuit.add_gate("M", k)
            circuit.add_gate("DETECTOR", expr="rec[-1] + rec[-4]" if r else "rec[-1]")
    program, found = Program(circuit), []
    for without in (True, True, False):         # a Program keeps the layout from the second call on
        random.seed(1)
        np.random.seed(1)
        with _backend._without_native() if without else contextlib.nullcontext():
            found.append(program.sample_detectors(200000)[0])
    second, last = kept[-2:]
    assert second[1] is None and last[0] is second[0] and last[1] is not None
    assert found[0].any() and all(np.array_equal(found[0], again) for again in found)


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
