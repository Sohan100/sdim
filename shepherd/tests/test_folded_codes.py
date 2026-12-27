"""
The decoders on the graph of a few passes (`shepherd.decoders._folded`) on memory circuits, against the
decoders of the same circuits with all rounds: predictions, lines, threads and pickles.
"""

from __future__ import annotations

import json
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402

from shepherd.benchmarking.ler import LogicalErrorRate, z_memory_circuit  # noqa: E402
from shepherd.codes.css import hgp, repetition_code, surface_code  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import _folded  # noqa: E402
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching  # noqa: E402
from shepherd.decoders._folded import FoldedMatching, FoldedUnionFind, NotFolded, TooLong, fired_share  # noqa: E402
from shepherd.decoders._jit import sdim_native  # noqa: E402
from shepherd.noise_model import NoiseModel  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "decode_match_folded"),
                                reason="sdim._native without decode_match_folded")

TIES = pathlib.Path(__file__).with_name("folded_ties.json")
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


class WindowsNumPy:
    """NumPy before 2 as on Windows, where np.arange gives 32-bit integers."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def arange(*args, dtype=np.int32):
        return np.arange(*args, dtype=dtype)


def test_matching_with_32_bit_ranges(monkeypatch):
    monkeypatch.setattr(_folded, "np", WindowsNumPy())
    test_matching("surface", 3, 3, {})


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
    for p in (0.002, 0.05):
        decoder = Decoder.create(name)
        cls = FoldedUnionFind if name == "union_find" else FoldedMatching
        short = cls.fitted(lambda k: decoder.compile_decoder_for_dem(memory("surface", 7, q, k, p)), 10 ** 6)
        dem = memory("surface", 7, q, 20, p)
        share = fired_share(dem, 84 + short.period.detectors, short.period.detectors)
        fired = np.count_nonzero(dem.compile_sampler(3).sample(4000)[0][:, 84:-84]) / (4000 * (dem.num_detectors - 168))
        assert share == pytest.approx(fired, rel=0.1)
        lengths.append(short._levels[0].passes)
    assert lengths[0] == cls._shortest or name == "pymatching" and q > 2
    assert lengths[1] > lengths[0]
    with pytest.raises(NotFolded, match="whole graph"):
        cls.fitted(lambda k: decoder.compile_decoder_for_dem(memory("surface", 7, q, k, 0.05)), 400)



def equal_weights(code, d, q, passes):
    """The model with every mechanism at one probability, so that many shots have a tie."""
    dem = memory(code, d, q, passes, 0.01)
    return DetectorErrorModel(q, dem.num_detectors, dem.num_observables,
                              [ErrorMechanism(0.004, m.generators) for m in dem.mechanisms])


@pytest.mark.parametrize("code, d", (("surface", 3), ("surface", 5), ("repetition", 4)))
def test_ties_as_on_the_whole_graph(code, d, monkeypatch):
    """With `as_whole` a tie gets the whole graph's answer, and every prediction is the one of today."""
    monkeypatch.setattr("sdim._streams.EVENTS", False)      # shots of sdim 2.0, some with a tie at each distance
    decoder = Decoder.create("pymatching")
    compile_passes = lambda k: decoder.compile_decoder_for_dem(equal_weights(code, d, 2, k))  # noqa: E731
    short = FoldedMatching(compile_passes, 40, 8, 18, as_whole=True)
    detections = equal_weights(code, d, 2, 40).compile_sampler(5).sample(3000)[0]
    out, whole, _, parts, _ = short._parts(*sdim_native().fired_detectors(np.ascontiguousarray(detections), 2), False)
    assert parts, "no shot has a tie"
    np.testing.assert_array_equal(short.decode_shots(detections), compile_passes(40).decode_shots(detections))
    with pytest.raises(NotFolded, match="q > 2"):
        FoldedMatching(lambda k: decoder.compile_decoder_for_dem(equal_weights(code, 3, 3, k)), 40, 8, 18,
                       as_whole=True)


def test_always():
    """A model that is folded already gets the short graph, whatever the whole one would cost."""
    for name, cls, q in (("union_find", FoldedUnionFind, 3), ("pymatching", FoldedMatching, 2)):
        decoder = Decoder.create(name)
        compile_passes = lambda k: decoder.compile_decoder_for_dem(memory("surface", 3, q, k, 0.01))  # noqa: E731
        with pytest.raises(NotFolded):
            cls.fitted(compile_passes, 300)
        assert cls.fitted(compile_passes, 300, always=True)._levels[0].passes < 300


def test_lifted_matching_takes_the_whole_graph_while_it_fits():
    """At q > 2 matching takes the whole graph below 1 GiB, and says early when neither graph will do."""
    decoder = Decoder.create("pymatching")

    def fitted(code, d, passes, always=True):
        return FoldedMatching.fitted(lambda k: decoder.compile_decoder_for_dem(memory(code, d, 3, k, 0.001)), passes,
                                     always=always)

    for always in (True, False):
        with pytest.raises(NotFolded, match="fits in memory"):
            fitted("surface", 5, 5000, always)
    assert fitted("surface", 5, 10 ** 6)._levels[0].passes < 100
    with pytest.raises(TooLong, match="40 edges from the boundary.*GiB. Use the union_find decoder"):
        fitted("repetition", 81, 10 ** 6)
    with pytest.raises(NotFolded, match="too slow"):
        fitted("repetition", 81, 10 ** 6, False)


@pytest.mark.parametrize("name", ("union_find", "pymatching"))
def test_a_code_without_a_boundary(name):
    """The toric code with circuit-level noise, where every event needs a partner."""
    q, passes = 2, 60
    ring = (np.eye(4, dtype=np.int64) + np.roll(np.eye(4, dtype=np.int64), 1, axis=1)) % q

    def model(rounds):
        code, experiment = hgp(ring, ring, q, distance=4), LogicalErrorRate(q, rounds=rounds)
        noise = NoiseModel.circuit_level(q, 0.002)
        return DetectorErrorModel.from_circuit(experiment.noise_model(noise).apply(experiment.build(code)))

    decoder = Decoder.create(name)
    compile_passes = lambda k: decoder.compile_decoder_for_dem(model(k))  # noqa: E731
    cls = FoldedUnionFind if name == "union_find" else FoldedMatching
    settings = {} if name == "union_find" else {"as_whole": True}
    short = cls(compile_passes, passes, 8, 20, **settings)
    detections = model(passes).compile_sampler(4).sample(400)[0]
    np.testing.assert_array_equal(short.decode_shots(detections), compile_passes(passes).decode_shots(detections))
    # An odd event once grew over the whole graph before it met its partner.
    assert [level.passes for level in short._levels] == [20]
    if name == "pymatching":
        with pytest.raises(TooLong, match="without a path to the boundary"):
            whole = Decoder.create("pymatching")
            FoldedMatching.fitted(lambda k: whole.compile_decoder_for_dem(ring_model(k)), 10 ** 8, always=True)


def ring_model(passes):
    """Four detectors a pass on a ring at q = 3, each joined to the next one and to the next pass."""
    lines = [{4 * r + i: 1, 4 * r + (i + 1) % 4: 2} for r in range(passes) for i in range(4)]
    lines += [{4 * r + i: 1, 4 * r + 4 + i: 2} for r in range(passes - 1) for i in range(4)]
    return DetectorErrorModel(3, 4 * passes, 1, [ErrorMechanism(0.01, [line]) for line in lines])


INTERRUPTED = """
import _thread, signal, sys, threading, time
import numpy as np
sys.path.insert(0, sys.argv[1])
from test_folded_codes import memory, sdim_native
from shepherd.decoder import Decoder
from shepherd.decoders._folded import FoldedMatching, FoldedUnionFind
name, q, d = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cls = FoldedMatching if name == "pymatching" else FoldedUnionFind
decoder = Decoder.create(name)
short = cls(lambda k: decoder.compile_decoder_for_dem(memory("repetition", d, q, k, 0.02)), 10 ** 6, 8, 80)
rng = np.random.default_rng(1)
det = np.flatnonzero(rng.random(short.num_detectors) < 0.05)
# At d = 41 each shot has about two million events. Checking 200 copies alone took over 9 GiB.
shots = 4 if d == 41 else 200
ptr = np.arange(shots + 1, dtype=np.int64) * det.size
rows = ptr, np.tile(det, shots), np.ones(shots * det.size, dtype=np.int64)
native = sdim_native()
decode = getattr(native, short._kernel)
interrupted = False

def interrupt(*args):
    # Arm after checking the input. Both kernels write a nonnegative status after each shot.
    global interrupted
    status = args[-1]
    status[-1] = -1
    timer = None
    if hasattr(signal, "setitimer"):
        signal.signal(signal.SIGALRM, signal.default_int_handler)
        signal.setitimer(signal.ITIMER_REAL, 0.5)
    else:           # Windows
        timer = threading.Timer(0.5, _thread.interrupt_main)
        timer.start()
    try:
        # A short level can return quickly to request a longer graph.
        # Allow the retry and arm a fresh timer only inside that call.
        return decode(*args)
    except KeyboardInterrupt:
        interrupted = status[-1] == -1
        raise
    finally:
        if timer is None:
            signal.setitimer(signal.ITIMER_REAL, 0)
        else:
            timer.cancel()

setattr(native, short._kernel, interrupt)
began = time.perf_counter()
try:
    short.decode_shots_sparse(*rows)
except KeyboardInterrupt:
    if not interrupted:
        raise
    print("stopped", time.perf_counter() - began)
else:
    raise AssertionError("the decoder finished before the interrupt")
"""


@pytest.mark.parametrize("name, q, d", (("union_find", 2, 5), ("pymatching", 2, 5), ("pymatching", 3, 41)))
def test_ctrl_c(name, q, d):
    """A signal stops a long sparse decode while the native kernel still has shots to do."""
    out = subprocess.run([sys.executable, "-c", INTERRUPTED, str(pathlib.Path(__file__).parent), name, str(q), str(d)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.startswith("stopped"), out.stderr
    assert float(out.stdout.split()[1]) < 10


LONG = """
import numpy as np
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd.decoder import Decoder
from shepherd.decoders._folded import FoldedMatching

Q, WIDTH, PASSES = {q}, 3, 500


def model(passes):
    \"\"\"A ring of detectors in every pass, whose only boundary is before the first pass.\"\"\"
    n, lines = WIDTH * passes, []
    lines += [(0.011, {{x: 1, n: 1}}) for x in range(WIDTH)]
    for t in range(passes):
        for x in range(WIDTH):
            a, b = t * WIDTH + x, t * WIDTH + (x + 1) % WIDTH
            lines.append((0.013, {{a: 1, b: Q - 1, **({{n: 1}} if x == 0 else {{}})}}))
            if t + 1 < passes:
                lines.append((0.011 + 0.001 * x, {{a: 1, a + WIDTH: Q - 1}}))
    return DetectorErrorModel(Q, n, 1, [ErrorMechanism(p, [line]) for p, line in lines])


decoder = Decoder.create("pymatching")
folded = FoldedMatching(lambda k: decoder.compile_decoder_for_dem(model(k)), PASSES, 12, 24)
rows = np.zeros((6, WIDTH * PASSES), dtype=np.int64)
for row, events in zip(rows, ({far}, (30, 750), (30, 33), (600, 900, 1200), (0,), ())):
    row[list(events)] = 1
    if len(events) == 2:
        row[events[1]] = Q - 1
got = folded.decode_shots(rows)
assert np.array_equal(folded.decode_shots(rows[::-1]), got[::-1])
# The paths along the passes cost least: from the boundary, which moves the observable, or between events.
print(got[:, 0].tolist())
"""


@pytest.mark.parametrize("q, want", ((2, [1, 0, 0, 1, 1, 0]), (3, [1, 0, 0, 0, 1, 0])))
def test_clusters_longer_than_the_integers_of_pymatching(q, want):
    """
    PyMatching 2.4.0 does not return for an event 65 of the heaviest edges from the boundary. The short graph
    does not ask it to: the first event here is 401 edges away.
    """
    run = subprocess.run([sys.executable, "-c", LONG.format(q=q, far="(1200,)")], capture_output=True, text=True,
                         timeout=60)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == str(want).split()


def pass_weight(compiled, detections) -> np.ndarray:
    """The weight of PyMatching's edges in the first pass, for every shot."""
    weights = {(min(u, v), max(u, v)): w for u, v, w in
               zip(compiled.edge_u.tolist(), compiled.edge_v.tolist(), compiled.edge_weight.tolist())}
    call = matching._edges_call(compiled._matching)
    return np.array([sum(weights[min(a, b), max(a, b)] for a, b in call(np.flatnonzero(row)).tolist())
                     for row in detections])


@pytest.mark.parametrize("cell", json.loads(TIES.read_text()), ids=lambda c: f"d{c['d']}-q{c['q']}")
def test_shots_that_differ(monkeypatch, cell):
    """
    Shots of 60 rounds on which the short graph once gave another prediction than the whole one (17 and 2 at
    q = 3 with the circuit's weights, 60 at q = 2 with equal weights). The first matching pass has the weight
    of the whole graph's all the same.
    """
    monkeypatch.setattr(_folded, "_FLAT_MEMORY", 0)
    d, q, p = cell["d"], cell["q"], cell["p"]
    decoder = Decoder.create("pymatching")

    def compile_passes(k):
        return decoder.compile_decoder_for_dem(equal_weights("surface", d, q, k) if p is None else
                                               memory("surface", d, q, k, p))

    short, whole = FoldedMatching.fitted(compile_passes, 60, always=True), compile_passes(60)
    detections = np.zeros((len(cell["shots"]), whole.num_detectors), dtype=np.int64)
    for row, (events, values) in zip(detections, cell["shots"]):
        row[events] = values
    assert len(detections) == {(3, 3): 17, (5, 3): 2, (5, 2): 60}[d, q]
    out, left, _, parts, _ = short._parts(*sdim_native().fired_detectors(detections, q), True)
    assert left.size == 0
    total = np.zeros(len(detections))
    for compiled, _, shot, _, ptr, det, _ in parts:
        rows = np.zeros((shot.size, compiled.num_detectors), dtype=np.int64)
        rows[np.repeat(np.arange(shot.size), np.diff(ptr)), det] = 1
        np.add.at(total, shot, pass_weight(compiled, rows))
    np.testing.assert_allclose(total, pass_weight(whole, detections), atol=1e-4)
    got = short.decode_shots(detections)
    np.testing.assert_array_equal(short.decode_shots(detections[::-1])[::-1], got)
    np.testing.assert_array_equal(np.concatenate([short.decode_shots(row[None]) for row in detections]), got)
    assert (got != whole.decode_shots(detections)).any()
    if q == 2:
        exact = FoldedMatching.fitted(compile_passes, 60, always=True, as_whole=True)
        np.testing.assert_array_equal(exact.decode_shots(detections), whole.decode_shots(detections))


@pytest.mark.parametrize("name, q, p, want", (("union_find", 2, 0.002, 160), ("union_find", 2, 0.03, None),
                                              ("pymatching", 2, 0.03, None), ("pymatching", 3, 0.03, None)))
def test_the_choice_of_graph_is_fixed_by_the_model(monkeypatch, name, q, p, want):
    """No call changes the length: not its shots, their number or order, the threads or a pickle."""
    monkeypatch.setattr(_folded, "_FLAT_MEMORY", 0)
    decoder = Decoder.create(name)
    cls = FoldedUnionFind if name == "union_find" else FoldedMatching

    def build():
        return cls.fitted(lambda k: decoder.compile_decoder_for_dem(memory("surface", 3, q, k, p)), 300, always=True)

    first, second = build(), build()
    length = first._levels[0].passes
    assert length == second._levels[0].passes == (want or length)
    detections = memory("surface", 3, q, 300, p).compile_sampler(4).sample(40)[0]
    noisy = np.random.default_rng(5).integers(0, q, (3, first.num_detectors))
    out = first.decode_shots(detections)
    second.decode_shots(noisy)                  # a call that needs longer graphs
    np.testing.assert_array_equal(second._decode_shots_threads(detections[::-1], 3)[::-1], out)
    for decoder_ in (first, second, pickle.loads(pickle.dumps(second))):
        assert decoder_._levels[0].passes == length
        np.testing.assert_array_equal(np.concatenate([decoder_.decode_shots(row[None]) for row in detections]), out)


def test_a_solve_that_fails_does_not_ask_for_longer_graphs():
    """
    At q = 3 two errors that share a detector leave three events, and the third is matched over many edges,
    here 20 to the boundary. Its list of near detectors once ended too early, and every longer graph up to the
    whole one was built in vain.
    """
    short = FoldedMatching(
        lambda k: Decoder.create("pymatching").compile_decoder_for_dem(memory("repetition", 81, 3, k, 0.001)),
        5000, 12, 160)
    s = short.period.detectors
    rows = np.zeros((2, short.num_detectors), dtype=np.int64)
    rows[0, 2500 * s + 40] = 1
    rows[1, [2500 * s + 40, 2501 * s + 40, 2502 * s + 41]] = 1
    short.decode_shots(rows)
    assert short._whole is None and all(twin._whole is None for twin in short._twins.values())
    assert short._levels[-1].passes <= 640
