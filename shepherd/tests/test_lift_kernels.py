"""
`sdim._native.decode_distinct_events` and `decode_lift_pass`, the kernels of the "pymatching"
decoder at q > 2, against the numba kernels they stand in for: the same arrays, updates and
errors. And a first decode at q > 2 loads no numba.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoders import pymatching_binarized_qudit_syndromes as _decoders
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder

native = _decoders._sdim_native()
pytestmark = pytest.mark.skipif(getattr(native, "decode_lift_pass", None) is None,
                                reason="sdim._native has no decode_lift_pass")

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)


def same_arrays(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(a, b)


@pytest.mark.parametrize("shots, nodes, extra, density", [
    (0, 5, 0, 0.5), (1, 0, 3, 0.5), (50, 7, 0, 0.0), (400, 6, 2, 0.3), (60, 130, 5, 0.05), (4, 3000, 0, 0.9),
])
def test_distinct_events_equal_the_numba_kernel(shots, nodes, extra, density):
    rng = np.random.default_rng(1)
    residuals = (rng.random((shots, nodes + extra)) < density) * rng.integers(1, 5, size=(shots, nodes + extra))
    residuals = np.ascontiguousarray(residuals, dtype=np.int64)
    matchable = rng.random(nodes) < 0.8
    for active in (np.arange(shots, dtype=np.int64), np.arange(0, shots, 3, dtype=np.int64),
                   np.zeros(0, dtype=np.int64)):
        same_arrays(native.decode_distinct_events(residuals, active, matchable),
                    _decoders._distinct_events(residuals, active, matchable))


def random_decoder(rng, d, nodes, observables, boundary=0.3):
    """A decoder on a random graph; the last two detectors have no edge."""
    edges = max(1, 2 * nodes)
    u = rng.integers(0, nodes, size=edges)
    v = np.where(rng.random(edges) < boundary, -1, rng.integers(0, nodes, size=edges))
    u, v = u[u != v], v[u != v]
    pairs = np.unique(np.stack([np.where(v < 0, u, np.minimum(u, v)), np.where(v < 0, -1, np.maximum(u, v))], 1),
                      axis=0)
    if not len(pairs):
        pairs = np.array([[0, -1]])
    u, v = pairs[:, 0], pairs[:, 1]
    m = len(u)
    return CompiledMatchingDecoder(
        dimension=d, num_detectors=nodes + 2, num_observables=observables, edge_u=u,
        edge_cu=rng.integers(1, d, size=m), edge_v=v, edge_cv=rng.integers(1, d, size=m),
        edge_obs=rng.integers(0, d, size=(m, observables)), edge_weight=rng.integers(1, 9, size=m).astype(float))


def decode_both(decoder, detections, monkeypatch):
    """`decode_shots` with the native kernels and with the numba ones."""
    got = decoder.decode_shots(detections)
    with monkeypatch.context() as patch:
        for name in ("decode_distinct_events", "decode_lift_pass"):
            patch.delattr(native, name)
        assert getattr(_decoders._sdim_native(), "decode_lift_pass", None) is None
        want = decoder.decode_shots(detections)
    return got, want


@pytest.mark.parametrize("d", DIMENSIONS)
def test_predictions_equal_the_numba_kernels(d, monkeypatch):
    rng = np.random.default_rng(d)
    for nodes, observables, density in ((1, 1, 0.9), (8, 2, 0.4), (40, 1, 0.1), (2500, 3, 0.8)):
        decoder = random_decoder(rng, d, nodes, observables)
        monkeypatch.setattr(decoder, "_batch", False)
        width = decoder.num_detectors
        detections = (rng.random((20, width)) < density) * rng.integers(0, d, size=(20, width))
        detections[0] = 0
        # An odd component without a boundary is refused by PyMatching in both.
        got, want = decode_both(decoder, detections, monkeypatch)
        assert got.dtype == want.dtype and np.array_equal(got, want)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_residuals_and_record_equal_the_numba_kernels(d, monkeypatch):
    rng = np.random.default_rng(d + 1)
    decoder = random_decoder(rng, d, 30, 2, boundary=1.0 if d == 3 else 0.4)
    decoder._build_lift()
    detections = rng.integers(0, d, size=(50, decoder.num_detectors)) * (rng.random((50, decoder.num_detectors)) < 0.2)
    results = []
    for numba in (False, True):
        with monkeypatch.context() as patch:
            if numba:
                for name in ("decode_distinct_events", "decode_lift_pass"):
                    patch.delattr(native, name)
            residuals = np.array(detections, dtype=np.int64, order="C")
            out = np.zeros((50, 2), dtype=np.int64)
            record = []
            decoder._match_and_lift(residuals, out, 4, record)
            results.append((residuals, out, *record))
    same_arrays(results[0], results[1])


def int64(*values):
    return np.array(values, dtype=np.int64)


def lift_arguments(pairs, inverse=1, d=3):
    """One shot on the path 0 - 1 - 2 with a boundary edge at 2, for a direct `decode_lift_pass` call."""
    residuals = int64(1, 2, 0).reshape(1, 3)
    out = np.zeros((1, 1), dtype=np.int64)
    pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    inverses = int64(inverse, inverse, inverse)
    return [residuals, out, int64(0), pairs, int64(0, len(pairs)), int64(0, 1, 3, 5), int64(1, 0, 2, 1, -1),
            int64(0, 0, 1, 1, 2), int64(0, 1, 2), int64(1, 2, -1), int64(1, 1, 1), int64(1, 1, 1), inverses,
            inverses, int64(1, 1, 1).reshape(3, 1), d]


@pytest.mark.parametrize("pairs, inverse", [
    ([(0, 1), (2, -1)], 1), ([(-1, 2)], 1), ([(0, 2)], 1), ([(-1, -1)], 1), ([(7, 0)], 1), ([(0, 1)], 0),
])
def test_statuses_equal_the_numba_kernel(pairs, inverse):
    got_args, want_args = lift_arguments(pairs, inverse), lift_arguments(pairs, inverse)
    got = native.decode_lift_pass(*got_args)
    want = _decoders._lift_pass(*want_args)
    assert tuple(int(x) for x in got) == tuple(int(x) for x in want)
    same_arrays(got_args[:2], want_args[:2])


@pytest.mark.parametrize("position, value", [(2, [5]), (4, [0, 9]), (7, [9, 9, 9, 9, 9]), (8, [9, 1, 2]),
                                             (10, [1, 1])])
def test_indices_outside_the_arrays_are_refused(position, value):
    arguments = lift_arguments([(0, 1)])
    arguments[position] = np.array(value, dtype=np.int64)
    with pytest.raises(ValueError, match="decode_lift_pass"):
        native.decode_lift_pass(*arguments)


def test_distinct_events_refuse_rows_and_nodes_outside_residuals():
    residuals = np.ones((2, 3), dtype=np.int64)
    with pytest.raises(ValueError, match="a row outside"):
        native.decode_distinct_events(residuals, np.array([2], dtype=np.int64), np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="more matching nodes"):
        native.decode_distinct_events(residuals, np.array([0], dtype=np.int64), np.ones(4, dtype=bool))


ALLOCATIONS = r"""
import resource
import numpy as np
from sdim._backend import _native

native = _native()
nd = 1 << 25
residuals = np.zeros((1, nd), dtype=np.int64)
residuals[0, :2] = 1
out = np.zeros((1, 1), dtype=np.int64)
one = lambda *values: np.array(values, dtype=np.int64)
start = np.zeros(nd + 1, dtype=np.int64)
start[1:] = 1
pairs = one(0, -1).reshape(1, 2)
lift = [residuals, out, one(0), pairs, one(0, 1), start, one(-1), one(0), one(0), one(-1), one(1), one(1), one(1),
        one(1), one(1).reshape(1, 1), 3]
active, matchable = one(0), np.ones(nd, dtype=bool)
with open("/proc/self/statm") as f:
    used = int(f.read().split()[0]) * resource.getpagesize()
limit = resource.getrlimit(resource.RLIMIT_AS)
# Room for less than one more array of nd int64.
resource.setrlimit(resource.RLIMIT_AS, (used + (nd << 2), limit[1]))
try:
    native.decode_lift_pass(*lift)
    raise AssertionError("no MemoryError")
except MemoryError:
    pass
assert residuals[0, 0] == 1 and out[0, 0] == 0
resource.setrlimit(resource.RLIMIT_AS, limit)
assert native.decode_lift_pass(*lift) == (0, 0, 0)
assert residuals[0, 0] == 0 and out[0, 0] == 1
residuals.fill(1)
resource.setrlimit(resource.RLIMIT_AS, (used + (nd << 2), limit[1]))
try:
    native.decode_distinct_events(residuals, active, matchable)
    raise AssertionError("no MemoryError")
except MemoryError:
    pass
resource.setrlimit(resource.RLIMIT_AS, limit)
assert native.decode_distinct_events(residuals, active, matchable)[2].shape == (nd,)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="limits the address space through /proc and RLIMIT_AS")
def test_a_failing_allocation_is_a_memory_error_and_writes_nothing():
    subprocess.run([sys.executable, "-c", ALLOCATIONS], check=True, timeout=300)


FIRST_DECODE = r"""
import sys
import numpy as np
import shepherd.decoders
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd.decoder import Decoder

q = int(sys.argv[1])
model = DetectorErrorModel(dimension=q, num_detectors=3, num_observables=1, mechanisms=[
    ErrorMechanism(0.01, [{0: 1, 3: 1}]), ErrorMechanism(0.01, [{0: 1, 1: 1}]),
    ErrorMechanism(0.01, [{1: 1, 2: q - 1}]), ErrorMechanism(0.01, [{2: 1}])])
decoder = Decoder.create("pymatching").compile_decoder_for_dem(model)
detections = np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0]])
decoder.decode_shots(detections)
decoder.decode_shots_sparse(np.array([0, 1]), np.array([0]), np.array([1]))
assert "numba" not in sys.modules, "numba was imported"
"""


@pytest.mark.parametrize("q", [3, 65537, 2147483629])
def test_a_first_decode_at_odd_q_does_not_load_numba(q):
    subprocess.run([sys.executable, "-c", FIRST_DECODE, str(q)], check=True, timeout=300)
