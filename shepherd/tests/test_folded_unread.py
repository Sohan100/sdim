"""
The detectors that the folded decoders leave out because no observable can see them (native/src/folded_unread.hpp): the marks
against the parts of the graph that is written out, and the predictions against the decoders of that graph.
"""

from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim._codes import generated  # noqa: E402
from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402

from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import _folded, _from_circuit  # noqa: E402
from shepherd.decoders._folded import FoldedMatching, FoldedUnionFind, NotFolded, TooLong, _LoopMatching  # noqa: E402
from shepherd.decoders._jit import sdim_native  # noqa: E402
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "growth_folded_unread"),
                                reason="sdim._native without growth_folded_unread")

NAMES = ("union_find", "pymatching")
PRIMES = (2, 3, 257, 65537, 2147483647)


def surface(d, q, rounds, p, basis="z", code="surface_code:rotated_memory_"):
    return generated(code + basis if code.endswith("_") else code, distance=d, rounds=rounds, dimension=q,
                     after_clifford_depolarization=p, before_round_data_depolarization=p,
                     before_measure_flip_probability=p, after_reset_flip_probability=p)


def dense(rows, shots, detectors):
    out = np.zeros((shots, detectors), dtype=np.int64)
    out[np.repeat(np.arange(shots), np.diff(rows[0])), rows[1]] = rows[2]
    return out


class Chains:
    """
    Detectors in rows along the passes. Row a has one detector in each pass, joined to the next pass, and an edge to the boundary
    in every pass where `walls[a]` is "all", in the first or the last one, or nowhere. `seen` are the (row, pass) whose edge moves
    the observable, with negative passes from the end. `steps[a]` is how many passes the edges of row a go ahead, so that the row
    falls into as many parts. The values of an edge between two detectors add up to zero, but those of row a to 1 - `gains[a]`.
    """

    def __init__(self, q, walls, seen=(), steps=None, rungs=(), p=0.02, gains=None):
        self.q, self.walls, self.seen, self.p = q, walls, seen, p
        self.steps, self.rungs, self.gains = steps or [1] * len(walls), rungs, gains or [1] * len(walls)

    def __call__(self, passes):
        s, q, lines = len(self.walls), self.q, []
        seen = {(a, r % passes) for a, r in self.seen}
        for r in range(passes):
            for a, wall in enumerate(self.walls):
                moves = {s * passes: 1} if (a, r) in seen else {}
                if r + self.steps[a] < passes:
                    lines.append({s * r + a: 1, s * (r + self.steps[a]) + a: -self.gains[a] % q} | moves)
                if wall == "all" or wall == "first" and r < self.steps[a] or wall == "last" and r >= passes - self.steps[a]:
                    lines.append({s * r + a: 1} | (moves if r + self.steps[a] >= passes else {}))
            for a, b in self.rungs:
                lines.append({s * r + a: 1, s * r + b: q - 1})
        # In the order of the first detector, as a pass has to follow the other. The rates differ, so that few shots have a tie.
        lines.sort(key=min)
        return DetectorErrorModel(q, s * passes, 1, [ErrorMechanism(self.p * (1 + 0.1 * (min(line) % s)), [line]) for line in lines])


def both(name, model, passes, short=10, length=24, **settings):
    decoder = Decoder.create(name)
    cls = FoldedUnionFind if name == "union_find" else FoldedMatching if model.q == 2 else _LoopMatching
    return (cls(lambda k: decoder.compile_decoder_for_dem(model(k)), passes, short, length, as_whole=True, **settings),
            decoder.compile_decoder_for_dem(model(passes)))


def marked(decoder):
    return np.array([decoder._unread is not None and decoder._unread.steps(t) > 0 for t in range(decoder.num_detectors)])


def unread(whole):
    """The detectors of the written-out graph in parts with a boundary and without an edge that moves an observable."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    if hasattr(whole, "edge_u"):
        u, v, obs = whole.edge_u, whole.edge_v, whole.edge_obs
    else:
        first, last = whole._edge_ptr[:-1], whole._edge_ptr[1:] - 1
        u, obs = whole._edge_det[first], whole._edge_obs
        v = np.where(last > first, whole._edge_det[last], -1)
    inner, n = v >= 0, whole.num_detectors
    count, part = connected_components(csr_matrix((np.ones(inner.sum()), (u[inner], v[inner])), shape=(n, n)), directed=False)
    read, wall = np.zeros(count, dtype=bool), np.zeros(count, dtype=bool)
    read[part[u[(obs != 0).any(axis=1)]]] = True
    wall[part[u[~inner]]] = True
    return (wall & ~read)[part]


# -- the marks -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("basis", "zx")
def test_half_of_a_surface_code(name, q, basis):
    circuit = surface(3, q, 1400, 0.002, basis)
    short = _from_circuit._on_a_short_graph(Decoder.create(name), _from_circuit._folded_model(circuit), for_task=True)
    whole = Decoder.create(name).compile_decoder_for_dem(DetectorErrorModel.from_circuit(circuit))
    got, want = marked(short), unread(whole)
    np.testing.assert_array_equal(got, want)
    assert 0.45 < got.mean() < 0.55 and short._unread.marked >= got.sum()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("q", (2, 3, 2147483647))
def test_a_repetition_code_keeps_every_detector(name, q):
    circuit = surface(5, q, 5000, 0.002, code="repetition_code:memory")
    short = _from_circuit._on_a_short_graph(Decoder.create(name), _from_circuit._folded_model(circuit), for_task=True)
    assert short._unread is None


CASES = {
    # (walls, seen, steps, rungs), and the rows that are marked
    "nothing sees the second row": ((["all", "all"], [(0, 0)]), {1}),
    "seen in the first pass": ((["all", "all"], [(0, 0), (1, 0)]), set()),
    "seen in the last pass": ((["all", "all", "all"], [(0, 0), (1, -1)]), {2}),
    "seen over a second row": ((["all", "all", "all"], [(0, -1)], None, [(0, 1)]), {2}),
    "a wall in the first pass only": ((["all", "first"], [(0, 0)]), set()),
    "no wall": ((["all", "none"], [(0, 0)]), set()),
    "two parts in one row, one is seen": ((["all", "all", "all"], [(0, 0), (1, 0)], [1, 2, 2]), {2}),
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("q", (2, 5))
@pytest.mark.parametrize("passes", (11, 25, 60, 61, 117))
def test_planted_parts(case, name, q, passes):
    arguments, rows = CASES[case]
    model = Chains(q, *arguments)
    try:
        short, whole = both(name, model, passes)
    except NotFolded:
        assert q > 2 and name == "pymatching"           # no bound on the search, or no room for its regions
        return
    got = marked(short)
    assert not (got & ~unread(whole)).any()             # right, whatever the number of passes
    if passes > 24:
        assert {t % len(model.walls) for t in np.flatnonzero(got)} == rows
    for p in (0.02, 0.1):
        detections = Chains(q, *arguments, p=p)(passes).compile_sampler(passes).sample(300)[0]
        want = whole.decode_shots(detections)
        np.testing.assert_array_equal(short.decode_shots(detections), want)
        np.testing.assert_array_equal(short._decode_shots_threads(detections, 3), want)


@pytest.mark.parametrize("q", (3, 5, 2147483647))
def test_edges_whose_values_do_not_cancel(q):
    """Union-find may hand a cluster with such edges to its other kernel, so it keeps them. Matching doesn't look at the values."""
    for gains, rows in (([1, 1, 2], {1}), ([2, 1, 1], {1, 2})):
        model = Chains(q, ["all"] * 3, [(0, 0)], gains=gains)
        short, whole = both("union_find", model, 60)
        assert {t % 3 for t in np.flatnonzero(marked(short))} == rows
        detections = model(60).compile_sampler(1).sample(300)[0]
        np.testing.assert_array_equal(short.decode_shots(detections), whole.decode_shots(detections))
        assert {t % 3 for t in np.flatnonzero(marked(both("pymatching", model, 400)[0]))} == {1, 2}


@pytest.mark.parametrize("width", (255, 256))
def test_the_most_steps_to_the_boundary(width):
    """The steps are kept in a byte. A sheet with one wall is marked up to 255 rows, and one more row keeps all of it."""
    model = Chains(2, ["all", "all"] + ["none"] * (width - 1), [(0, 0)], rungs=[(a, a + 1) for a in range(1, width)])
    short, whole = both("union_find", model, 40, 10, 16)
    if width == 256:
        assert short._unread is None
    else:
        assert short._unread.farthest == 255 and short._unread.marked == 40 * width
    detections = np.zeros((2, whole.num_detectors), dtype=np.int64)
    detections[0, [5, width - 3 + 3 * (width + 1)]] = 1
    detections[1, ::97] = 1
    np.testing.assert_array_equal(short.decode_shots(detections), whole.decode_shots(detections))


def test_marks_take_detectors_of_their_model_only():
    native = sdim_native()
    short = both("pymatching", Chains(3, ["all", "all"], [(0, 0)]), 400)[0]
    marks, size = short._unread, short.num_detectors
    assert [marks.steps(1), marks.steps(size - 1)] == [1, 1]
    for t in (-1, size, 10 ** 15):
        with pytest.raises(IndexError, match="no such detector"):
            marks.steps(t)
    one = np.ones(1, dtype=np.int64)
    take = native.match_read_events
    assert [a.tolist() for a in take(np.array([0, 2, 2, 3]), np.array([4, 5, 7]), np.arange(3), marks)] == [[0, 1, 1, 1], [4], [0]]
    for offsets in ([0, 2], [1, 1], [0, 2, 1]):
        with pytest.raises(ValueError, match="match_read_events"):
            take(np.array(offsets), one, one, marks)
    for t in (-1, size, 10 ** 15):
        with pytest.raises(ValueError, match="invalid event list"):
            native.match_regions(np.array([0, 1]), t * one, one, 4, marks)
        with pytest.raises(ValueError, match="invalid event list"):
            take(np.array([0, 1]), t * one, one, marks)
    for name, q in (("union_find", 3), ("pymatching", 2)):
        short = both(name, Chains(q, ["all", "all"], [(0, 0)]), 100)[0]
        short._unread = marks
        with pytest.raises(ValueError, match="marks of another model"):
            short.decode_shots(np.ones((1, 200), dtype=np.int64))


def test_a_pass_that_is_too_long_has_no_marks():
    """The detectors [lo, hi) have to hold two passes. Otherwise nothing is marked, and no memory is taken for the classes."""
    compiled = both("pymatching", Chains(3, ["all", "all"], [(0, 0)]), 400)[0]._levels[0].compiled
    graph = [np.ascontiguousarray(a, dtype=np.int64) for a in
             (compiled._adj_start, compiled._adj_other, compiled._adj_edge, compiled.edge_obs)]
    n = compiled.num_detectors
    make = lambda *place: sdim_native().match_folded_unread(*graph, np.array(place))        # noqa: E731
    assert make(4, n - 4, 2, 50).marked
    for length in ((n - 8) // 2 + 1, n, 10 ** 12, 2 ** 60):
        assert make(4, n - 4, length, 1) is None
    with pytest.raises(ValueError, match="no such graph"):
        make(4, n - 4, 2, 2 ** 62)


def test_small_calls_with_the_whole_graph(monkeypatch):
    """Once matching at q > 2 has the whole graph, a call with few events goes straight to it. Each call gives the same answer."""
    circuit = surface(3, 3, 1400, 0.0004)
    short = _from_circuit._on_a_short_graph(Decoder.create("pymatching"), _from_circuit._folded_model(circuit), for_task=True)
    rows = tuple(DetectorErrorModel.from_circuit(circuit).compile_sampler(3).sample_sparse(40)[0])
    want = short.decode_shots_sparse(*rows)
    short._whole_graph()
    looks, native = [], sdim_native()

    class Counted:
        def __getattr__(self, name):
            return getattr(native, name)

        def match_read_events(self, *r):
            looks.append(r[1].size)
            return native.match_read_events(*r)
    monkeypatch.setattr(_folded, "sdim_native", lambda: Counted())
    for s in range(40):
        part = slice(rows[0][s], rows[0][s + 1])
        for events in (0, 1, _folded._FEWEST_TO_LOOK - 1, _folded._FEWEST_TO_LOOK, 1000):
            det, val = rows[1][part][:events], rows[2][part][:events]
            got = short.decode_shots_sparse(np.array([0, det.size]), det, val)
            np.testing.assert_array_equal(got, short._whole.decode_shots_sparse(np.array([0, det.size]), det, val))
        np.testing.assert_array_equal(got[0], want[s])
    assert looks and min(looks) >= _folded._FEWEST_TO_LOOK


@pytest.mark.parametrize("shots", (1, 200))
def test_when_matching_takes_the_whole_graph(shots, monkeypatch):
    """Small calls count all of their events, and large ones those that are left and some of the others."""
    circuit = surface(3, 2, 1400, 0.001)
    rows = tuple(DetectorErrorModel.from_circuit(circuit).compile_sampler(3).sample_sparse(shots)[0])
    short = _from_circuit._on_a_short_graph(Decoder.create("pymatching"), _from_circuit._folded_model(circuit), for_task=True)
    events = rows[1].size
    left_out = events * short._unread.marked // short.num_detectors
    counted = events - max(0, left_out - _folded._LEFT_OUT_PER_CALL)
    assert counted == events if shots == 1 else counted < 0.6 * events
    want = short._decode_piece(*rows)
    assert short._seen == counted
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 3.5 * counted / (short.passes * short.period.edges))
    for calls in (2, 3, 4):
        np.testing.assert_array_equal(short.decode_shots_sparse(*rows), want)
        assert (short._whole is not None) == (calls == 4)


# -- what a shot can ask for -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("basis", "zx")
def test_predictions_and_lines(name, q, basis):
    """Rows, sparse rows, pieces, threads and a loaded pickle, from little noise up to far above the threshold."""
    circuit = surface(3, q, 1400, 0.002, basis)
    dem = DetectorErrorModel.from_circuit(circuit)
    short = _from_circuit._on_a_short_graph(Decoder.create(name), _from_circuit._folded_model(circuit), for_task=True)
    whole = Decoder.create(name).compile_decoder_for_dem(dem)
    assert short._unread is not None
    for p in (0.0005, 0.005, 0.02):
        rows = DetectorErrorModel.from_circuit(surface(3, q, 1400, p, basis)).compile_sampler(3).sample_sparse(40)[0]
        rows = tuple(rows)
        detections = dense(rows, 40, dem.num_detectors)
        want = whole.decode_shots(detections)
        again = pickle.loads(pickle.dumps(short))
        assert again._unread is not None
        for got in (short.decode_shots(detections), short.decode_shots_sparse(*rows), short._decode_piece(*rows),
                    short._decode_shots_sparse_threads(*rows, 3), again.decode_shots(detections)):
            np.testing.assert_array_equal(got, want)
        named, flat = short.decode_shots_with_lines(detections), whole.decode_shots_with_lines(detections)
        np.testing.assert_array_equal(named[0], flat[0])
        np.testing.assert_array_equal(named[1], flat[1])        # as many lines for each shot, those of the marked parts too


@pytest.mark.parametrize("name", NAMES)
def test_threads_at_once(name):
    circuit = surface(3, 2, 2000, 0.004)
    short = _from_circuit._on_a_short_graph(Decoder.create(name), _from_circuit._folded_model(circuit), for_task=True)
    rows = tuple(DetectorErrorModel.from_circuit(circuit).compile_sampler(3).sample_sparse(200)[0])
    want = short._decode_piece(*rows)
    with ThreadPoolExecutor(4) as pool:
        for got in pool.map(lambda _: short._decode_piece(*rows), range(12)):
            np.testing.assert_array_equal(got, want)


def test_a_limit_on_the_memory_keeps_every_detector():
    """A cluster that is too long for it is an error, and no observable has to see the cluster."""
    model = Chains(2, ["all", "all"], [(0, 0)])
    for name in NAMES:
        assert both(name, model, 200)[0]._unread is not None
        assert both(name, model, 200, most_memory=10_000)[0]._unread is None
    short = both("union_find", Chains(2, ["all", "first"], [(0, 0)]), 200, most_memory=100_000)[0]
    row = np.zeros((1, 400), dtype=np.int64)
    row[0, 201] = 1
    with pytest.raises(TooLong, match="a cluster that needs the graph"):
        short.decode_shots(row)


def test_matching_without_the_predictions_of_the_whole_graph_keeps_every_detector():
    decoder, model = Decoder.create("pymatching"), Chains(2, ["all", "all"], [(0, 0)])
    assert FoldedMatching(lambda k: decoder.compile_decoder_for_dem(model(k)), 200, 10, 24)._unread is None


@pytest.mark.parametrize("q", (2, 3))
def test_more_marked_detectors_than_one_elimination_takes(q):
    """48,000 of them, in a sheet twelve wide with one wall. A dense stretch could be one cluster, so its events are decoded."""
    model = Chains(q, ["all", "all"] + ["none"] * 11, [(0, 0)], rungs=[(a, a + 1) for a in range(1, 12)])
    short, whole = both("union_find", model, 4000)
    assert short._unread.marked == 48_000 and short._unread.farthest == 12
    for p, kept in ((0.002, False), (0.01, False), (0.12, True)):
        model.p = p
        rows = tuple(model(4000).compile_sampler(1).sample_sparse(3)[0])
        np.testing.assert_array_equal(short.decode_shots_sparse(*rows), whole.decode_shots_sparse(*rows))
        few = short._decode(*rows)[1][1:3]                      # the graphs it needs are made by now
        unmarked, short._unread = short._unread, None
        every = short._decode(*rows)[1][1:3]
        short._unread = unmarked
        # `last_counts`: the windows, and the events that were decoded again.
        assert (few == every).all() if kept else few.sum() < every.sum()


@pytest.mark.parametrize("q", (2, 3, 2147483647))
def test_an_edge_as_long_as_the_window(q):
    """A chain of 65,538 marked detectors with edges over four passes. They jump over the inside of a window of 17 detectors."""
    decoder, model = Decoder.create("union_find"), Chains(q, ["all", "all"], [(1, -1)], steps=[4, 3])
    short = FoldedUnionFind(lambda k: decoder.compile_decoder_for_dem(model(k)), 262_152, 16, 16, as_whole=True)
    level, marks = short._levels[0], short._unread
    assert marks.marked > 46_340 and level.hi - level.lo < 3 * 8          # an edge joins detectors up to 8 apart
    det = np.arange(0, 524_304, 8)
    assert all(marks.steps(int(t)) for t in det[::997])
    # Only the kernel. The cluster is too large for the decoder of the whole graph.
    found, status = np.zeros((1, 1), dtype=np.int64), np.zeros(1, dtype=np.int64)
    short._call([level], (np.array([0, det.size]), det, np.ones_like(det)), False, found, status)
    assert status[0] == 1                       # its events are decoded, and ask for a longer graph


def grid(q, width, gain=1):
    """
    A model with an even and an odd row of `width` detectors in each pass, one between the other. Detector i is joined to i + 2 and
    to the same one of the next pass, with one weight for all, and the first of each row to the boundary. Edges of the even row
    alone move the observable. `gain` is the coefficient at the far end of the odd row's edges.
    """
    s = 2 * width

    def edges(passes):
        for a in range(s * passes):
            i, seen = a % s, a % 2 == 0
            if i < 2:
                yield a, -1, 0, 0
            if i + 2 < s:
                yield a, a + 2, 1 if seen else gain, int(i == 0)
            if a + s < s * passes:
                yield a, a + s, 1, int(i == width // 2 * 2)

    def make(passes):
        u, v, far, obs = np.array(list(edges(passes)), dtype=np.int64).T
        return CompiledMatchingDecoder(
            dimension=q, num_detectors=s * passes, num_observables=1, edge_u=u.copy(), edge_cu=np.ones_like(u), edge_v=v.copy(),
            edge_cv=np.where(v < 0, 0, -far % q), edge_obs=obs.reshape(-1, 1).copy(), edge_weight=np.full(u.size, 1.25))
    return make


def test_values_that_are_not_reduced(monkeypatch):
    """Sparse rows may have any integers as values, and the answer is that of the values mod q before and after the switch."""
    make = grid(2, 3)
    whole, short = make(60), FoldedMatching(make, 60, 12, 24, as_whole=True)
    assert short._unread is not None
    odd = np.arange(1, 360, 2)
    ptr = np.append(np.arange(71) * odd.size, 70 * odd.size + 1)
    det, val = np.append(np.tile(odd, 70), 2), np.append(np.ones(70 * odd.size, dtype=np.int64), 2)
    np.testing.assert_array_equal(short.decode_shots_sparse(ptr, det, val), whole.decode_shots_sparse(ptr, det, val))
    rng = np.random.default_rng(3)
    size = rng.integers(0, 30, 50)
    ptr = np.append(0, np.cumsum(size))
    det = np.concatenate([np.sort(rng.choice(360, k, replace=False)) for k in size])
    for val in (rng.integers(-3, 4, det.size), 2 * rng.integers(-3, 4, det.size), 2 * rng.integers(-3, 4, det.size) + 1,
                rng.integers(0, 2, det.size).astype(bool), rng.integers(0, 2 ** 64, det.size, dtype=np.uint64)):
        want = whole.decode_shots_sparse(ptr, det, val)
        for marks in (short._unread, None):
            made = FoldedMatching(make, 60, 12, 24, as_whole=True)
            made._unread = marks
            np.testing.assert_array_equal(made.decode_shots_sparse(ptr, det, val), want)
            np.testing.assert_array_equal(made._decode_shots_sparse_threads(ptr, det, val, 3), want)
            assert made._whole is None
            made._whole_graph()
            monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 0)
            np.testing.assert_array_equal(made.decode_shots_sparse(ptr, det, val), want)
            monkeypatch.undo()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("q", (3, 65537, 2147483647))
def test_values_that_are_not_reduced_above_two(name, q):
    model = Chains(q, ["all", "all"], [(0, 0)])
    short, whole = both(name, model, 400)
    assert short._unread is not None
    rng = np.random.default_rng(4)
    for values in ([0, 1, q, q + 1, -q, 2 * q - 1], [q, -q, 0]):
        for _ in range(20):
            det = np.sort(rng.choice(800, 40, replace=False))
            rows = np.array([0, 25, 25, 40]), det, rng.choice(values, 40)
            np.testing.assert_array_equal(short.decode_shots_sparse(*rows), whole.decode_shots_sparse(*rows))


def test_a_coefficient_without_an_inverse_keeps_every_detector():
    """No public way makes such a model. A correction over the edge is an error, and no observable has to see it."""
    short = _LoopMatching(grid(4, 2, gain=2), 180, 12, 48, as_whole=True)
    assert short._unread is None
    for _ in range(2):                          # on the short graph and on the whole one
        with pytest.raises(ValueError, match="has no inverse"):
            short.decode_shots_sparse(np.array([0, 1]), np.array([3]), np.array([2]))
        short._whole_graph()
    assert _LoopMatching(grid(5, 2, gain=2), 180, 12, 48, as_whole=True)._unread is not None


def test_an_older_extension(monkeypatch):
    """Without the functions that find and take the marks, nothing is left out."""
    class Older:
        def __getattr__(self, name):
            if name in ("growth_folded_unread", "match_folded_unread", "match_regions"):
                raise AttributeError(name)
            return getattr(native, name)
    native = sdim_native()
    circuit = surface(3, 3, 1400, 0.004)
    rows = tuple(DetectorErrorModel.from_circuit(circuit).compile_sampler(3).sample_sparse(100)[0])
    for name in NAMES:
        make = lambda: _from_circuit._on_a_short_graph(Decoder.create(name), _from_circuit._folded_model(circuit),  # noqa: E731
                                                       for_task=True)
        want = make().decode_shots_sparse(*rows)
        with monkeypatch.context() as patch:
            patch.setattr(_folded, "sdim_native", lambda: Older())
            older = make()
            assert older._unread is None
            np.testing.assert_array_equal(older.decode_shots_sparse(*rows), want)
