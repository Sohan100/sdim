"""
The "pymatching" decoder loads the pymatching package, with networkx, scipy and matplotlib, only when a
shot needs one of its graphs. Each script here runs in a process of its own.
"""

import importlib.util
import subprocess
import sys

import pytest

from sdim import _backend

pytestmark = pytest.mark.skipif(importlib.util.find_spec("pymatching") is None, reason="needs PyMatching")
native = pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")

_MODEL = """
import pickle, sys
import numpy as np
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd import Decoder

def model(q, weights=(0.01, 0.013, 0.017), n=12):
    chain = [ErrorMechanism(weights[i % len(weights)], [{i: 1, i + 1: q - 1}]) for i in range(n - 1)]
    return DetectorErrorModel(q, n, 1, chain + [ErrorMechanism(0.01, [{0: 1, n: 1}]), ErrorMechanism(0.01, [{n - 1: 1}])])

def compiled(dem):
    return Decoder.create("pymatching").compile_decoder_for_dem(dem)

def loaded():
    return "pymatching" in sys.modules

def sparse(decoder, shots):
    rows, columns = np.nonzero(shots)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(shots)))])
    return decoder.decode_shots_sparse(offsets, columns, shots[rows, columns])
"""


def _run(script):
    done = subprocess.run([sys.executable, "-P", "-c", _MODEL + script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


@native
def test_certain_shots_do_not_load_it():
    _run("""
decoder = compiled(model(2))
shots = np.zeros((4, 12), dtype=np.uint8)
shots[1, 0] = shots[2, 11] = shots[3, 4] = shots[3, 5] = 1
found = [decoder.decode_shots(shots), sparse(decoder, shots), np.concatenate([decoder.decode_shots(s[None]) for s in shots])]
again = pickle.loads(pickle.dumps(decoder))
found.append(again.decode_shots(shots))
assert not loaded() and not {"scipy", "networkx", "matplotlib"} & set(sys.modules)
import pymatching
want = compiled(model(2))
assert "_matching" in want.__dict__
assert all(np.array_equal(f, want.decode_shots(shots)) for f in found) and want.decode_shots(shots)[:, 0].tolist() == [0, 1, 0, 0]
""")


@native
@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("call", ("lambda d, s: d.decode_shots(s)", "sparse",
                                  "lambda d, s: np.concatenate([d.decode_shots(r[None]) for r in s])"))
def test_a_shot_that_needs_it_loads_it(q, call):
    # With equal weights and a chain of 11 detectors, the middle one is as far from both ends.
    _run(f"""
call = {call}
dem = model({q}, (0.01,), 11)
shots = np.random.default_rng(1).integers(0, {q}, (3000, 11)) * (np.random.default_rng(2).random((3000, 11)) < 0.2)
shots[0] = 0
shots[0, 5] = 1
shots = shots.astype(np.uint8)
decoder = compiled(dem)
assert not loaded()
found = call(decoder, shots)
assert loaded()
want = compiled(dem)
assert "_matching" in want.__dict__
assert np.array_equal(found, want.decode_shots(shots))
""")


@native
def test_a_long_call_loads_it():
    _run("""
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
matching._ALONE_SECONDS = 0.0
shots = np.zeros((1000, 12), dtype=np.uint8)
shots[:, 0] = 1
decoder = compiled(model(2))
assert decoder.decode_shots(shots).all() and loaded() and decoder._first[2] == 256
""")


def test_without_the_package_the_decoder_is_refused():
    _run("""
sys.modules["pymatching"] = None
try:
    Decoder.create("pymatching")
except ImportError as e:
    assert "needs PyMatching. Install it with" in str(e)
else:
    raise AssertionError("no error")
""")
