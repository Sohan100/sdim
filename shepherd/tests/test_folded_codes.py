"""
The decoders on the graph of a few passes (`shepherd.decoders._folded`) on memory circuits, against the
decoders of the same circuits with all rounds: predictions, lines, threads and pickles.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim.dem import DetectorErrorModel  # noqa: E402

from shepherd.benchmarking.ler import z_memory_circuit  # noqa: E402
from shepherd.codes.css import repetition_code, surface_code  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import _folded  # noqa: E402
from shepherd.decoders._folded import FoldedMatching, FoldedUnionFind, NotFolded, fired_share  # noqa: E402
from shepherd.decoders._jit import sdim_native  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "decode_match_folded"),
                                reason="sdim._native without decode_match_folded")

BUILD = {"surface": surface_code, "repetition": repetition_code}
CELLS = [("surface", 3, 2), ("surface", 3, 3), ("surface", 3, 7), ("surface", 5, 2), ("repetition", 5, 2),
         ("repetition", 5, 3), ("repetition", 3, 2147483629)]


def memory(code, d, q, rounds, p):
    return DetectorErrorModel.from_circuit(z_memory_circuit(BUILD[code](d, q), p=p, rounds=rounds))


def folded(name, code, d, q, passes, p, short=8, length=None, **settings):
    decoder = Decoder.create(name, **settings)
    cls = FoldedUnionFind if name == "union_find" else FoldedMatching
    return cls(lambda k: decoder.compile_decoder_for_dem(memory(code, d, q, k, p)), passes, short, length)


def cell(name, code, d, q, passes, p, shots=60, **settings):
    dem = memory(code, d, q, passes, p)
    whole = Decoder.create(name, **settings).compile_decoder_for_dem(dem)
    detections = dem.compile_sampler(7).sample(shots)[0]
    return dem, whole, detections, folded(name, code, d, q, passes, p, length=18, **settings)


@pytest.mark.parametrize("code, d, q", CELLS)
@pytest.mark.parametrize("p", (0.003, 0.02, 0.06))
def test_union_find(code, d, q, p):
    for passes in (19, 47):
        _, whole, detections, short = cell("union_find", code, d, q, passes, p)
        np.testing.assert_array_equal(short.decode_shots(detections), whole.decode_shots(detections))


@pytest.mark.parametrize("settings", ({}, {"matching_passes": 1}, {"fast": True}))
@pytest.mark.parametrize("code, d, q", CELLS)
def test_matching(code, d, q, settings):
    """These weights leave ties, in which PyMatching may choose otherwise on the shorter graph."""
    for p in (0.003, 0.02):
        _, whole, detections, short = cell("pymatching", code, d, q, 47, p, 200, **settings)
        got, want = short.decode_shots(detections), whole.decode_shots(detections)
        assert np.count_nonzero((got != want).any(axis=1)) <= 4
        np.testing.assert_array_equal(short.decode_shots(detections), got)
        np.testing.assert_array_equal(short.decode_shots(detections[50:90]), got[50:90])


def entries(ptr, line, power) -> list:
    return [sorted(zip(line[a:b].tolist(), power[a:b].tolist())) for a, b in zip(ptr[:-1], ptr[1:])]


@pytest.mark.parametrize("name", ("union_find", "pymatching"))
@pytest.mark.parametrize("code, d, q", CELLS)
def test_lines(name, code, d, q):
    dem, whole, detections, short = cell(name, code, d, q, 47, 0.02)
    want, *behind = whole.decode_shots_with_lines(detections)
    got, ptr, line, power = short.decode_shots_with_lines(detections)
    if name == "union_find":
        np.testing.assert_array_equal(got, short.decode_shots(detections))
        assert entries(ptr, line, power) == entries(*behind)
    same = sum(a == b for a, b in zip(entries(ptr, line, power), entries(*behind)))
    assert same >= 0.8 * len(detections)
    assert np.count_nonzero((got != want).any(axis=1)) <= 2
    # The lines of a shot move the observables of its prediction.
    nd = dem.num_detectors
    moved = np.zeros_like(got)
    for shot in range(len(detections)):
        for k in range(ptr[shot], ptr[shot + 1]):
            for target, value in dem.mechanisms[line[k]].generators[0].items():
                if target >= nd:
                    moved[shot, target - nd] = (moved[shot, target - nd] + int(power[k]) * value) % q
    np.testing.assert_array_equal(moved, got)


@pytest.mark.parametrize("name", ("union_find", "pymatching"))
@pytest.mark.parametrize("q", (2, 3))
def test_threads_and_pickles(name, q, monkeypatch):
    monkeypatch.setattr(_folded, "_EVENTS_PER_THREAD", 1)
    _, _, detections, short = cell(name, "surface", 3, q, 47, 0.1, 200)
    loaded = pickle.loads(pickle.dumps(short))
    # The first calls add longer graphs, here on several threads at once.
    want = short._decode_shots_threads(detections, 4)
    assert len(short._levels) > 1
    rows = sdim_native().fired_detectors(np.ascontiguousarray(detections), q)
    for decoder in (short, loaded, pickle.loads(pickle.dumps(short))):
        np.testing.assert_array_equal(decoder.decode_shots(detections), want)
        np.testing.assert_array_equal(decoder._decode_shots_sparse_threads(*rows, 3), want)
    levels = [level.passes for level in short._levels]
    assert levels == sorted(set(levels))
    got, want = loaded.decode_shots_with_lines(detections), short.decode_shots_with_lines(detections)
    assert all(np.array_equal(a, b) for a, b in zip(got, want))
    with pytest.raises(ValueError, match="threads"):
        short._decode_shots_threads(detections, 0)
    with pytest.raises(ValueError, match="shape"):
        short.decode_shots(detections[:, 1:])


@pytest.mark.parametrize("name", ("union_find", "pymatching"))
@pytest.mark.parametrize("q", (2, 5))
def test_the_length_follows_the_noise(name, q):
    """The expected share of fired detectors is the measured one, and it sets the length of the graph."""
    lengths = []
    for p in (0.002, 0.03):
        decoder = Decoder.create(name)
        cls = FoldedUnionFind if name == "union_find" else FoldedMatching
        short = cls.fitted(lambda k: decoder.compile_decoder_for_dem(memory("surface", 3, q, k, p)), 10 ** 6)
        dem = memory("surface", 3, q, 20, p)
        share = fired_share(dem, 12 + short.period.detectors, short.period.detectors)
        fired = np.count_nonzero(dem.compile_sampler(3).sample(4000)[0][:, 12:-12]) / (4000 * (dem.num_detectors - 24))
        assert share == pytest.approx(fired, rel=0.1)
        lengths.append(short._levels[0].passes)
    assert lengths[0] == _folded._SHORTEST and lengths[1] > 2 * lengths[0]
    with pytest.raises(NotFolded, match="small enough"):
        cls.fitted(lambda k: decoder.compile_decoder_for_dem(memory("surface", 3, q, k, 0.03)), 1000)


