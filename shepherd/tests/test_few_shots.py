"""
Calls of `decode_shots` with one shot or a few, which sdim's native module takes whole
(`MatchRows`, `LiftRows` and `GrowthRows`), against the general way in Python: the same
predictions, dtypes, errors and messages, for every kind of argument, with threads, copies and
interrupts.
"""

from __future__ import annotations

import copy
import gc
import pickle
import sys
import threading
import weakref

import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoder import Decoder
from shepherd.decoders import pymatching_binarized_qudit_syndromes as _matching
from shepherd.decoders import union_find as _union_find

from test_pymatching_batch import compare_decoder

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
DECODERS = ["pymatching", "union_find"]


def native_rows() -> bool:
    return hasattr(_matching._sdim_native(), "MatchRows")


def make(name: str, q: int, L: int = 3, p: float = 0.02, family: str = "surface", noise: str = "dep"):
    """A fresh decoder and 300 sampled shots."""
    _, dem = compare_decoder(family, True, L, q, noise, p)
    detections, _ = dem.sample(300, seed=5)
    return Decoder.create(name).compile_decoder_for_dem(dem), np.array(detections, dtype=np.int64)


def general(decoder, detections) -> np.ndarray:
    """`decode_shots` without the calls for a few shots."""
    if isinstance(decoder, _matching.CompiledMatchingDecoder):
        kept = _matching._FEW_SHOTS, _matching._MORE_SHOTS
        _matching._FEW_SHOTS = _matching._MORE_SHOTS = 0
        try:
            return decoder.decode_shots(detections)
        finally:
            _matching._FEW_SHOTS, _matching._MORE_SHOTS = kept
    kept, decoder._few = decoder._few, None
    try:
        return decoder.decode_shots(detections)
    finally:
        decoder._few = kept


def same(got, expected) -> None:
    assert type(got) is type(expected) is np.ndarray
    assert got.dtype == expected.dtype and got.shape == expected.shape
    assert got.flags.writeable and got.flags.c_contiguous
    assert got.tobytes() == expected.tobytes()


def made_tables(decoder) -> None:
    """Makes the tables of the "pymatching" decoder at q = 2, where it can have some."""
    if isinstance(decoder, _matching.CompiledMatchingDecoder) and decoder._batch:
        kept, _matching._BUILD_SCALE = _matching._BUILD_SCALE, 0
        decoder._few_due = 0.0
        try:
            decoder.decode_shots(np.zeros((1, decoder.num_detectors), dtype=np.uint8))
        finally:
            _matching._BUILD_SCALE = kept


class Rows(np.ndarray):
    """A subclass."""


def layouts(values: np.ndarray, dtype) -> list:
    """The values as arrays of `dtype` in the layouts that a caller may have."""
    plain = values.astype(dtype)
    wide = np.zeros((2 * len(plain), 2 * plain.shape[1] + 1), dtype=dtype)
    wide[::2, 1::2] = plain
    raw = np.zeros(plain.nbytes + 1, dtype=np.uint8)
    shifted = raw[1:].view(dtype).reshape(plain.shape)
    shifted[...] = plain
    padded = np.zeros((len(plain), plain.shape[1] + 3), dtype=dtype)
    padded[:, 2:-1] = plain
    fixed = plain.copy()
    fixed.flags.writeable = False
    return [plain, np.asfortranarray(plain), wide[::2, 1::2], plain[::-1].copy()[::-1], plain[:, ::-1].copy()[:, ::-1],
            shifted, padded[:, 2:-1], fixed, plain.astype(plain.dtype.newbyteorder(">")), plain.view(Rows)]


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("name", DECODERS)
def test_a_few_shots_get_the_predictions_of_the_general_way(name, q):
    decoder, detections = make(name, q)
    expected = general(decoder, detections)
    assert expected.any()
    for tables in (False, True):
        if tables:
            made_tables(decoder)
        for shots in (1, 2, 7, 64, 65, 256, 257, 300):
            same(decoder.decode_shots(detections[:shots]), expected[:shots])
        for s in range(len(detections)):
            same(decoder.decode_shots(detections[s:s + 1]), expected[s:s + 1])
        same(decoder.decode_shots(detections[:0]), expected[:0])


@pytest.mark.parametrize("q", [2, 3, 7, 2147483629])
@pytest.mark.parametrize("name", DECODERS)
def test_every_dtype_and_layout_decodes_as_the_general_way(name, q):
    decoder, detections = make(name, q)
    made_tables(decoder)
    rng = np.random.default_rng(3)
    for dtype in (np.bool_, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64):
        if dtype is np.bool_:
            values = detections != 0
            residues = values.astype(np.int64)
        else:
            # Values outside [0, q), among them the smallest and the largest of the dtype.
            info = np.iinfo(dtype)
            values = np.where(detections != 0, rng.integers(info.min, info.max, detections.shape, dtype, True), 0).astype(dtype)
            values[0, :2] = info.min, info.max
            residues = np.array([[int(v) % q for v in row] for row in values], dtype=np.int64)
        for shots in (1, 5):
            expected = general(decoder, residues[:shots])
            for array in layouts(values[:shots], dtype):
                same(decoder.decode_shots(array), expected)
    whole = detections[:4].astype(np.float64)
    for array in (whole, whole.astype(object)):
        try:
            expected = general(decoder, array)
        except Exception as error:      # noqa: BLE001 - the same error is expected below
            with pytest.raises(type(error)) as raised:
                decoder.decode_shots(array)
            assert str(raised.value) == str(error)
        else:
            same(decoder.decode_shots(array), expected)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("name", DECODERS)
def test_a_boolean_is_true_whatever_its_byte_is(name, q):
    """Bytes other than 0 and 1 come from views of other arrays. Integers count mod q."""
    decoder, detections = make(name, q, L=5)
    fired = detections != 0
    many = np.tile(fired, (40, 1))
    rng = np.random.default_rng(4)
    for tables in (False, True):
        if tables:
            made_tables(decoder)
        expected = general(decoder, fired.astype(np.int64))
        for rows, want in ((fired, expected), (many, np.tile(expected, (40, 1)))):
            odd = np.where(rows, rng.integers(1, 256, rows.shape), 0).astype(np.uint8).view(np.bool_)
            for shots in (1, 9, len(rows)):
                same(decoder.decode_shots(odd[:shots]), want[:shots])
                same(general(decoder, odd[:shots]), want[:shots])
            same(decoder._decode_shots_threads(odd, 2), want)
        twos = (2 * fired).astype(np.uint8)
        same(decoder.decode_shots(twos[:9]), general(decoder, 2 * fired[:9].astype(np.int64) % q))


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("name", DECODERS)
def test_wrong_arguments_raise_the_errors_of_the_general_way(name, q):
    decoder, detections = make(name, q)
    made_tables(decoder)
    n = decoder.num_detectors
    for wrong in (detections[0], detections[:1, :-1], np.zeros((1, n + 1), np.uint8), np.zeros((1, n, 1), np.uint8),
                  np.zeros((0, n + 1), np.uint8), np.uint8(1), None, "text", np.full((1, n), "x")):
        with pytest.raises(Exception) as expected:      # noqa: B017, PT011 - compared below
            general(decoder, wrong)
        with pytest.raises(type(expected.value)) as raised:
            decoder.decode_shots(wrong)
        assert type(raised.value) is type(expected.value) and str(raised.value) == str(expected.value)


@pytest.mark.parametrize("noise", ["dep", "biased"])
@pytest.mark.parametrize("tables", [False, True])
def test_shots_that_the_tables_leave_go_to_pymatching(noise, tables):
    decoder, _ = make("pymatching", 2, L=5, noise=noise)
    rng = np.random.default_rng(8)
    rows = (rng.random((256, decoder.num_detectors)) < 0.3).astype(np.uint8)
    if tables:
        made_tables(decoder)
    expected = general(decoder, rows)
    for shots in (1, 16, 256):
        for s in range(0, 256, shots):
            same(decoder.decode_shots(rows[s:s + shots]), expected[s:s + shots])


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("tables", [False, True])
def test_a_shot_that_pymatching_refuses_predicts_no_shift(q, tables):
    """A chain without a boundary, where a shot of odd parity has no matching, and a detector without edges."""
    n = 6
    decoder = _matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=n + 2, num_observables=2, edge_u=np.arange(n - 1), edge_cu=np.ones(n - 1, np.int64),
        edge_v=np.arange(1, n), edge_cv=np.full(n - 1, q - 1), edge_obs=np.eye(n - 1, 2, dtype=np.int64),
        edge_weight=np.arange(1.0, n))
    if tables:
        made_tables(decoder)
    rows = np.random.default_rng(2).integers(0, q, (256, n + 2)).astype(np.uint8)
    expected = general(decoder, rows)
    assert expected.any() and not expected.any(axis=1).all()
    for shots in (1, 3, 256):
        for s in range(0, 256, shots):
            same(decoder.decode_shots(rows[s:s + shots]), expected[s:s + shots])


def test_an_error_of_the_lift_is_raised_and_the_next_shot_decodes():
    decoder = _matching.CompiledMatchingDecoder(
        dimension=4, num_detectors=2, num_observables=1, edge_u=np.array([0, 1]), edge_cu=np.array([2, 1]),
        edge_v=np.array([-1, -1]), edge_cv=np.array([0, 0]), edge_obs=np.array([[1], [1]]),
        edge_weight=np.array([1.0, 1.0]))
    good, bad = np.array([[0, 3]]), np.array([[2, 3]])
    for _ in range(3):
        same(decoder.decode_shots(good), np.array([[3]]))
        with pytest.raises(ValueError, match="edge 0 at detector 0 has no inverse mod 4"):
            decoder.decode_shots(bad)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("name", DECODERS)
def test_copied_and_pickled_decoders_decode_a_few_shots(name, q):
    decoder, detections = make(name, q)
    expected = general(decoder, detections)
    made_tables(decoder)
    decoder.decode_shots(detections[:1])
    for other in (pickle.loads(pickle.dumps(decoder)), copy.copy(decoder), copy.deepcopy(decoder)):
        same(other.decode_shots(detections[:9]), expected[:9])
        made_tables(other)
        same(other.decode_shots(detections[:9]), expected[:9])
    same(decoder.decode_shots(detections[:9]), expected[:9])


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("name", DECODERS)
def test_threads_that_decode_single_shots_with_one_decoder(name, q):
    """The work arrays belong to one call at a time, also while the tables are made and PyMatching runs."""
    decoder, detections = make(name, q, L=5)
    expected = general(decoder, detections)
    fresh = pickle.loads(pickle.dumps(decoder))
    errors = []
    barrier = threading.Barrier(4)

    def run(k: int) -> None:
        barrier.wait()
        try:
            for turn in range(6):
                shots = 1 + 20 * (turn % 2)
                for s in range(k, len(detections) - shots, 5):
                    same(fresh.decode_shots(detections[s:s + shots]), expected[s:s + shots])
        except BaseException as error:      # noqa: BLE001 - reported below
            errors.append(error)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=run, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    assert not errors, errors


@pytest.mark.parametrize("q", [2, 3])
def test_an_interrupt_in_pymatching_leaves_a_decoder_that_works(q, monkeypatch):
    monkeypatch.setattr(_matching, "_BUILD_SCALE", float("inf"))
    decoder, detections = make("pymatching", q)
    decoder._local = None       # without any tables PyMatching gets every shot
    expected = general(decoder, detections)
    matching = decoder._matching
    s = int(np.flatnonzero(detections.any(axis=1))[0])

    class Interrupted:
        num_detectors = matching.num_detectors

        def stop(self, *args, **kwargs):
            raise KeyboardInterrupt

        decode_batch = decode_to_edges_array = stop

    for _ in range(3):
        decoder._matching = Interrupted()
        with pytest.raises(KeyboardInterrupt):
            decoder.decode_shots(detections[s:s + 1])
        decoder._matching = matching
        same(decoder.decode_shots(detections[:9]), expected[:9])


def test_a_cycle_through_the_native_call_is_collected(monkeypatch):
    decoder, detections = make("pymatching", 3)
    call = _matching._edges_call(decoder._matching)
    monkeypatch.setattr(_matching, "_edges_call", lambda matching, kept=decoder: lambda events: (kept, call(events))[1])
    decoder.decode_shots(detections[:9])
    monkeypatch.undo()
    gone = weakref.ref(decoder)
    del decoder
    gc.collect()
    assert gone() is None


@pytest.mark.parametrize("q", [2, 3])
def test_union_find_reports_large_clusters_of_a_few_shots(q):
    """`last_sparse_rows` and the counts of the last batch are those of the general way."""
    decoder, detections = make("union_find", q, L=5)
    for cells in (decoder.max_cluster_cells, 4, 0):
        decoder.max_cluster_cells = cells
        for shots in (1, 8):
            for s in range(0, 64, shots):
                rows = detections[s:s + shots]
                expected = general(decoder, rows)
                sparse, fill, dense = decoder.last_sparse_rows, decoder.last_sparse_fill, decoder.last_dense_fallbacks
                same(decoder.decode_shots(rows), expected)
                same(decoder.last_sparse_rows, sparse)
                assert decoder.last_sparse_fill == fill and decoder.last_dense_fallbacks == dense


@pytest.mark.skipif(not native_rows(), reason="sdim._native has no MatchRows")
def test_plain_rows_take_the_native_call(monkeypatch):
    """The general way is not entered for a plain array of a few shots."""
    def general_way(*args, **kwargs):
        raise AssertionError("the general way")

    monkeypatch.setattr(_matching, "_check_shape", general_way)
    monkeypatch.setattr(_union_find.CompiledUnionFind, "_decode_sparse", general_way)
    for name in DECODERS:
        for q in (2, 3):
            decoder, detections = make(name, q)
            for tables in (False, True):
                if tables:
                    made_tables(decoder)
                for dtype in (np.bool_, np.uint8, np.int64):
                    decoder.decode_shots(detections[:1].astype(dtype))
                    decoder.decode_shots(detections[:64].astype(dtype))


@pytest.mark.skipif(not native_rows(), reason="sdim._native has no MatchRows")
def test_pymatching_is_not_asked_when_the_tables_settle_every_shot():
    decoder, detections = make("pymatching", 2)
    made_tables(decoder)
    if decoder._few is None:
        pytest.skip("no tables without the JIT")
    decoder._matching = None        # any use of it would raise
    decoder.decode_shots(np.zeros((3, decoder.num_detectors), dtype=np.uint8))
    single = np.flatnonzero((detections != 0).sum(axis=1) == 1)[:1]
    assert decoder.decode_shots(detections[single]).shape == (1, 1)


@pytest.mark.skipif(not native_rows(), reason="sdim._native has no MatchRows")
def test_first_shots_do_not_make_pymatchings_graph_or_the_full_tables(monkeypatch):
    """A new decoder decodes them with `_local_tables`. The graph of a large one is made when it is first read."""
    monkeypatch.setattr(_matching, "jit_enabled", lambda: True)
    decoder, detections = make("pymatching", 2, L=11, p=0.001)
    assert "_matching" not in decoder.__dict__
    got = [decoder.decode_shots(detections[s:s + 1]) for s in range(20)]
    decoder.decode_shots(detections)
    assert decoder._local and decoder._certified is None
    assert "_matching" not in decoder.__dict__
    same(np.concatenate(got), general(decoder, detections[:20]))


@pytest.mark.skipif(not native_rows(), reason="sdim._native has no MatchRows")
def test_calls_get_the_full_tables_once_they_pay(monkeypatch):
    """After `_AMORTIZE` times their cost and `_SHORT_RUN_SECONDS`, or, for a batch, after their cost."""
    monkeypatch.setattr(_matching, "jit_enabled", lambda: True)
    monkeypatch.setattr(_matching, "_BUILD_SCALE", 1.0)
    decoder, detections = make("pymatching", 2, L=5)
    many = np.tile(detections, (2, 1))
    expected = general(pickle.loads(pickle.dumps(decoder)), many)
    cost = decoder._build_cost(True)
    assert _matching._AMORTIZE * cost < 0.5 * _matching._SHORT_RUN_SECONDS
    for rows, least in ((detections[:1], _matching._SHORT_RUN_SECONDS), (detections[:256], _matching._SHORT_RUN_SECONDS),
                        (many, cost)):
        fresh = pickle.loads(pickle.dumps(decoder))
        same(fresh.decode_shots(rows), expected[:len(rows)])
        fresh._costs[5] = 0.3 * least
        same(fresh.decode_shots(rows), expected[:len(rows)])
        assert fresh._certified is None
        fresh._costs[5] = 1.01 * least
        same(fresh.decode_shots(rows), expected[:len(rows)])
        assert fresh._certified and fresh._few is not None


@pytest.mark.parametrize("noise", ["dep", "biased"])
def test_batches_up_to_the_most_shots_of_the_native_call(noise):
    decoder, detections = make("pymatching", 2, L=3, noise=noise)
    rows = np.tile(detections, (14, 1)).astype(np.uint8)
    for tables in (False, True):
        if tables:
            made_tables(decoder)
        for shots in (1024, 4096, 4097):
            same(decoder.decode_shots(rows[:shots]), general(decoder, rows[:shots]))


@pytest.mark.skipif(not native_rows(), reason="sdim._native has no MatchRows")
@pytest.mark.parametrize("weights, ends, fired, local", [(2, True, 8, True), (2, True, 9, False), (3, True, 100, True),
                                                         (2, False, 2, False), (3, False, 2, False)])
def test_first_small_calls_that_go_to_pymatching(weights, ends, fired, local):
    """With one or two weights those with more than a fiftieth fired, and all without a boundary."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism

    n = 400
    p = [0.01 + 0.003 * (i % weights) for i in range(n)]
    if ends:
        mechanisms = [ErrorMechanism(p[i], [{i: 1, n: i % 2}]) for i in range(n)]
    else:
        mechanisms = [ErrorMechanism(p[i], [{i: 1, (i + 1) % n: 1, n: int(i == 7)}]) for i in range(n)]
    decoder = _matching.MatchingDecoder().compile_decoder_for_dem(DetectorErrorModel(2, n, 1, mechanisms))
    row = np.zeros((1, n), dtype=np.uint8)
    row[0, :fired] = 1
    want = general(decoder, row)
    same(decoder.decode_shots(row), want)
    asked = []

    class Owner:
        @property
        def _rows_graph(self):
            asked.append(self)
            return decoder._rows_graph

    call, has_tables = decoder._packed
    same(call(row, Owner()), want)
    assert has_tables == ends and bool(asked) == (not local)


def _open_grid(width, equal):
    """Detectors on a square with a boundary on two sides and an observable along one of them."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism

    rng = np.random.default_rng(2)
    n = width * width
    mechanisms = []
    for a in range(n):
        effects = [{a: 1, a + 1: 1} if a % width + 1 < width else {a: 1}]
        effects += [{a: 1, n: 1}] if a % width == 0 else []
        effects += [{a: 1, a + width: 1}] if a + width < n else []
        mechanisms += [ErrorMechanism(0.01 if equal else float(rng.uniform(0.001, 0.05)), [e]) for e in effects]
    return DetectorErrorModel(2, n, 1, mechanisms)


@pytest.mark.skipif(not native_rows(), reason="sdim._native has no MatchRows")
@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("equal", [False, True])
def test_shots_that_take_too_much_work_go_to_pymatching(equal, tables):
    """Events at random places do, and after three of them only one shot of 32 is tried. No prediction changes."""
    dem = _open_grid(30, equal)
    rng = np.random.default_rng(4)
    far = (rng.random((150, 900)) < 0.02).astype(np.uint8)
    near = np.asarray(dem.sample(150, seed=6)[0]).astype(np.uint8)
    reference = _matching.MatchingDecoder().compile_decoder_for_dem(dem)
    reference._certified = False
    decoder = _matching.MatchingDecoder().compile_decoder_for_dem(dem)
    if tables:
        made_tables(decoder)
    seen = set()
    for rows in (near, far, near, np.concatenate([near[:20], far[:20]])[rng.permutation(40)]):
        want = general(reference, rows)
        for s in range(len(rows)):
            same(decoder.decode_shots(rows[s:s + 1]), want[s:s + 1])
            seen.add((decoder._few or decoder._packed[0]).leaves)
        same(decoder.decode_shots(rows), want)
    assert seen == {False, True}
    if not tables:
        # Shots of the model itself are tried again and stay.
        for s in range(150):
            decoder.decode_shots(near[s:s + 1])
        assert equal or not (decoder._few or decoder._packed[0]).leaves


@pytest.mark.skipif(not native_rows(), reason="sdim._native has no MatchRows")
def test_the_first_shots_share_the_work_that_pymatchings_graph_is_worth():
    """Shots that take too much work get the graph made soon, though none of the first takes as much as the graph."""
    dem = _open_grid(70, False)
    far = (np.random.default_rng(4).random((100, 4900)) < 0.02).astype(np.uint8)
    reference = _matching.MatchingDecoder().compile_decoder_for_dem(dem)
    reference._certified = False
    want = general(reference, far)
    decoder = _matching.MatchingDecoder().compile_decoder_for_dem(dem)
    made = []
    for s in range(100):
        same(decoder.decode_shots(far[s:s + 1]), want[s:s + 1])
        made.append("_matching" in decoder.__dict__)
    assert not made[0] and made[40]
