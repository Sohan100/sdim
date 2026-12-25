"""
Decoders set up from the arrays of a model (sdim._model_store.ModelStore) against the same decoders
set up from its list of mechanisms and, for "union_find", against the loop over the lines in Python,
which is the oracle: equal edges, bit for bit, equal errors and equal predictions.
"""

import base64
import copy
import functools
import pickle
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from sdim import _backend
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable, _line_probability
from shepherd import Decoder
from shepherd.decoders import _matching_edges, union_find
from shepherd.decoders.edges import has_tables, largest_mechanism_lines, model_store
from shepherd.decoders.union_find import CompiledUnionFind, QuditUnionFindDecoder

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)
needs_native = pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")
LISTS = ("edge_dets", "edge_coefs", "_det_edges")
ARRAYS = ("edge_obs", "edge_prob", "_det_ptr", "_det_edge", "_edge_ptr", "_edge_det", "_edge_coef", "_edge_obs")
NUMBERS = ("dimension", "num_detectors", "num_observables", "num_edges", "num_ambiguous", "num_invisible",
           "max_cluster_cells", "edges", "approximate_tables")
# pickle.dumps(QuditUnionFindDecoder().compile_decoder_for_dem(_pickled_model()), 4) of 2.0.1
# with NumPy 1.23.2, which every later NumPy reads.
OLD_UNION_FIND = base64.b64decode(
    "gASVswIAAAAAAACMHHNoZXBoZXJkLmRlY29kZXJzLnVuaW9uX2ZpbmSUjBFDb21waWxlZFVuaW9uRmluZJSTlCmBlH2UKIwJZGlt"
    "ZW5zaW9ulEsFjA1udW1fZGV0ZWN0b3JzlEsDjA9udW1fb2JzZXJ2YWJsZXOUSwGMCWVkZ2VfZGV0c5RdlChLAEsBhpRLAUsChpRL"
    "AoWUZYwKZWRnZV9jb2Vmc5RdlChLAUsEhpRLAUsBhpRLAYWUZYwIZWRnZV9vYnOUjBVudW1weS5jb3JlLm11bHRpYXJyYXmUjAxf"
    "cmVjb25zdHJ1Y3SUk5SMBW51bXB5lIwHbmRhcnJheZSTlEsAhZRDAWKUh5RSlChLAUsDSwGGlGgWjAVkdHlwZZSTlIwCaTiUiYiH"
    "lFKUKEsDjAE8lE5OTkr/////Sv////9LAHSUYolDGAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAJR0lGKMCWVkZ2VfcHJvYpRoFWgY"
    "SwCFlGgah5RSlChLAUsDhZRoH4wCZjiUiYiHlFKUKEsDaCNOTk5K/////0r/////SwB0lGKJQxiamZmZmZm5P5qZmZmZmck/mpmZ"
    "mZmZqT+UdJRijA1udW1fYW1iaWd1b3VzlEsBjA1udW1faW52aXNpYmxllEsBjBFtYXhfY2x1c3Rlcl9jZWxsc5RNAECMBWVkZ2Vz"
    "lIwKZ2VuZXJhdG9yc5SMEmFwcHJveGltYXRlX3RhYmxlc5SJjA9lZGdlX2xpbmVfc2NhbGWUaBVoGEsAhZRoGoeUUpQoSwFLA4WU"
    "aCKJQxgDAAAAAAAAAAEAAAAAAAAAAgAAAAAAAACUdJRijAllZGdlX2xpbmWUaBVoGEsAhZRoGoeUUpQoSwFLA4WUaCKJQxgAAAAA"
    "AAAAAAIAAAAAAAAAAwAAAAAAAACUdJRidWIu")


def _pickled_model():
    return DetectorErrorModel(5, 3, 1, [
        ErrorMechanism(0.1, [{0: 2, 1: 3}], "a"), ErrorMechanism(0.02, [{0: 1, 1: 4, 3: 2}], "b"),
        ErrorMechanism(0.2, [{1: 1, 2: 1}], "c"), ErrorMechanism(0.05, [{2: 3, 3: 1}], "d"),
        ErrorMechanism(0.3, [{3: 1}], "e")])


def _tied_model(rng, q):
    """A random model on few detectors, so that many lines share theirs, with few probabilities."""
    nd, no = rng.randint(1, 9), rng.randint(0, 2)
    probabilities = [rng.choice([0.01, 0.02, 0.1, 0.3]) for _ in range(rng.choice([1, 2, 4]))]
    coefficients = [1, q - 1] if rng.random() < 0.5 else [1, q - 1, *range(1, min(q, 9))]
    mechanisms = []
    for _ in range(rng.choice([0, 1, 5, 20, 50])):
        generators = []
        for _ in range(rng.choice([1, 1, 1, 2, 2, 3])):
            near = rng.randrange(nd)
            gen = {min(nd - 1, near + rng.randint(0, 2)): rng.choice(coefficients)
                   for _ in range(rng.choice([1, 2, 2, 3]))}
            if no and rng.random() < 0.05:
                gen = {}                        # a line that touches no detector
            if no and rng.random() < 0.4 or not gen:
                gen[nd + rng.randrange(no)] = rng.choice(coefficients)
            generators.append(gen)
        mechanisms.append(ErrorMechanism(rng.choice(probabilities), generators, "m"))
    return DetectorErrorModel(q, nd, no, mechanisms)


def _with_arrays(dem, path):
    """The same model read from a file, which holds arrays where sdim has its extension."""
    dem.write_to_file(path)
    return DetectorErrorModel.read_from_file(path)


def _shots(dem, seed):
    rng = np.random.default_rng(seed)
    shape = (30, dem.num_detectors)
    return rng.integers(0, dem.dimension, size=shape) * (rng.random(shape) < 0.35)


def _same_array(a, b):
    assert (a.dtype, a.shape, a.flags.c_contiguous, a.flags.writeable) == (
        b.dtype, b.shape, b.flags.c_contiguous, b.flags.writeable)
    assert a.tobytes() == b.tobytes()


def _assert_same_union_find(got, want):
    for name in NUMBERS:
        a, b = getattr(got, name), getattr(want, name)
        assert type(a) is type(b) and a == b, name
    for name in ARRAYS:
        _same_array(getattr(got, name), getattr(want, name))
    for name in LISTS:
        assert repr(getattr(got, name)) == repr(getattr(want, name)), name


def _compiled(decoder, dem):
    try:
        return decoder.compile_decoder_for_dem(dem)
    except (ValueError, IndexError) as error:
        return f"{type(error).__name__}: {error}"


@pytest.mark.parametrize("edges", ["generators", "lines"])
@pytest.mark.parametrize("q", DIMENSIONS)
def test_union_find_edges_are_those_of_the_python_loop(q, edges, tmp_path, monkeypatch):
    rng = random.Random(q)
    decoder = QuditUnionFindDecoder(edges=edges)
    seen = {"ambiguous": 0, "invisible": 0, "arrays": 0}
    large = edges == "lines" and q > 7             # up to 65,538 lines for one mechanism, or a refusal
    for k in range(12 if large else 60):
        listed = _tied_model(rng, q)
        stored = _with_arrays(listed, tmp_path / "m.dem")
        seen["arrays"] += model_store(stored) is not None
        got = [_compiled(decoder, listed), _compiled(decoder, stored)]
        with monkeypatch.context() as m:
            m.setattr(union_find, "_native_edges", lambda dem, resolved: None)
            want = _compiled(decoder, listed)
        if isinstance(want, str):
            assert got == [want, want]
            continue
        seen["ambiguous"] += want.num_ambiguous
        seen["invisible"] += want.num_invisible
        shots = _shots(listed, k)
        for one in got:
            predicted = one.decode_shots(shots)      # before the lists are read
            assert not any(name in one.__dict__ for name in LISTS) or _backend._native() is None
            _same_array(predicted, want.decode_shots(shots))
            _assert_same_union_find(one, want)
            if want.num_edges < 1000:                # the reference eliminates a dense matrix
                np.testing.assert_array_equal(one.decode_shots_reference(shots[:3]), predicted[:3])
    assert large or seen["ambiguous"] > 50 and seen["invisible"] > 0
    assert _backend._native() is None or seen["arrays"] > (5 if large else 40)


@needs_native
@pytest.mark.parametrize("hyperedges", ["decompose", "drop", "raise"])
@pytest.mark.parametrize("edges", ["auto", "generators", "lines"])
@pytest.mark.parametrize("q", DIMENSIONS)
def test_matching_edges_from_arrays_are_those_from_the_list(q, edges, hyperedges, tmp_path, monkeypatch):
    """With the native code, and with the kernels that run without it."""
    pytest.importorskip("pymatching")
    rng = random.Random(q + 1)
    decoder = Decoder.create("pymatching", edges=edges, hyperedges=hyperedges)
    compiled = 0
    for k in range(25):
        listed = _tied_model(rng, q)
        stored = _with_arrays(listed, tmp_path / "m.dem")
        want = _compiled(decoder, listed)
        first = _compiled(decoder, stored)
        with monkeypatch.context() as m:
            m.setattr(_matching_edges, "native_matching_edges", lambda *args, **options: None)
            m.setattr("shepherd.decoders.pymatching_binarized_qudit_syndromes.native_matching_edges",
                      lambda *args, **options: None)
            second = _compiled(decoder, _with_arrays(listed, tmp_path / "m.dem"))
        if isinstance(want, str):
            assert [first, second] == [want, want]
            continue
        compiled += 1
        shots = _shots(listed, k)
        for got in (first, second):
            for name in ("edge_u", "edge_cu", "edge_v", "edge_cv", "edge_obs", "edge_weight"):
                _same_array(getattr(got, name), getattr(want, name))
            assert (got.edges, got.approximate_tables, got.num_dropped_hyperedges) == (
                want.edges, want.approximate_tables, want.num_dropped_hyperedges)
            _same_array(got.decode_shots(shots), want.decode_shots(shots))
    assert compiled > 3 or edges == "lines" and q > 7


@needs_native
@pytest.mark.parametrize("name", ["union_find", "pymatching"])
def test_set_up_makes_no_list_of_mechanisms(name, tmp_path):
    if name == "pymatching":
        pytest.importorskip("pymatching")
    rng = random.Random(3)
    for q in (2, 3, 65537):
        listed = _tied_model(rng, q)
        while not listed.mechanisms:
            listed = _tied_model(rng, q)
        stored = _with_arrays(listed, tmp_path / "m.dem")
        store = model_store(stored)
        assert store is not None and model_store(listed) is None
        decoder = Decoder.create(name)
        assert decoder.resolved_params(stored) == decoder.resolved_params(listed)
        assert largest_mechanism_lines(stored) == largest_mechanism_lines(listed)
        assert has_tables(stored) is False
        decoder.compile_decoder_for_dem(stored)
        assert model_store(stored) is store and not store.made


def test_a_pickled_or_copied_decoder_holds_what_it_held(tmp_path, monkeypatch):
    rng = random.Random(8)
    decoder = QuditUnionFindDecoder()
    for q in (2, 5):
        listed = _tied_model(rng, q)
        stored = _with_arrays(listed, tmp_path / "m.dem")
        got = decoder.compile_decoder_for_dem(stored)
        with monkeypatch.context() as m:
            m.setattr(union_find, "_native_edges", lambda dem, resolved: None)
            want = decoder.compile_decoder_for_dem(listed)
        a, b = got.__getstate__(), want.__getstate__()
        assert list(a) == list(b) and repr(a) == repr(b)
        for again in (pickle.loads(pickle.dumps(got)), copy.copy(got), copy.deepcopy(got)):
            _assert_same_union_find(again, want)


def test_a_pickle_does_not_depend_on_what_was_read_before(tmp_path):
    dem = _with_arrays(_tied_model(random.Random(8), 5), tmp_path / "m.dem")
    decoder = QuditUnionFindDecoder()
    unread, read = decoder.compile_decoder_for_dem(dem), decoder.compile_decoder_for_dem(dem)
    assert _backend._native() is None or not any(name in unread.__dict__ for name in LISTS)
    for name in LISTS:
        getattr(read, name)
    a, b = pickle.dumps(unread), pickle.dumps(read)
    assert a == b
    _assert_same_union_find(pickle.loads(a), read)


def test_a_decoder_pickled_by_2_0_1_loads():
    old, dem = pickle.loads(OLD_UNION_FIND), _pickled_model()
    new = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
    _assert_same_union_find(old, new)
    a, b = old.__getstate__(), new.__getstate__()
    assert list(a) == list(b) and repr(a) == repr(b)
    shots = _shots(dem, 1)
    _same_array(old.decode_shots(shots), new.decode_shots(shots))


@pytest.mark.parametrize("name", LISTS)
def test_two_first_reads_at_once_give_one_list(name, tmp_path):
    dem = _with_arrays(_tied_model(random.Random(4), 3), tmp_path / "m.dem")
    for _ in range(50):
        compiled = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
        start, found = threading.Barrier(2), []

        def read(start=start, found=found, compiled=compiled):
            start.wait()
            found.append(getattr(compiled, name))

        threads = [threading.Thread(target=read) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(found) == 2 and found[0] is found[1] is getattr(compiled, name)


def test_threads_read_one_list_of_edges(tmp_path):
    dem = _with_arrays(_tied_model(random.Random(4), 3), tmp_path / "m.dem")
    with ThreadPoolExecutor(8) as pool:
        for _ in range(20):
            compiled = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
            for name in LISTS:
                assert len(set(pool.map(lambda _, c=compiled, n=name: id(getattr(c, n)), range(16)))) == 1
    with pytest.raises(AttributeError, match="no_such_name"):
        compiled.no_such_name
    with pytest.raises(AttributeError, match="edge_dets"):
        CompiledUnionFind.__new__(CompiledUnionFind).edge_dets


def test_models_that_the_native_code_leaves_give_what_they_gave(monkeypatch):
    """Tables, targets out of range, a composite dimension, a subclass and odd numbers."""
    class Model(DetectorErrorModel):
        pass

    one = [ErrorMechanism(0.1, [{0: 1, 1: 2}], "m")]
    table = PauliTable(2, np.array([[1, 0], [0, 1]]), np.array([0.25, 0.25]))
    with_table = [*one, ErrorMechanism(0.5, [{0: 1}, {1: 1}], "t", table)]
    models = [DetectorErrorModel(3, 2, 1, with_table),
              DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 1, 3: 1}])]),
              DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{-1: 1, 0: 1}])]), DetectorErrorModel(4, 2, 1, one),
              Model(3, 2, 1, one), DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, []), *one]),
              DetectorErrorModel(3, 2, 1, [ErrorMechanism(1, [{0: 1}]), *one]), DetectorErrorModel(3, 0, 0, []),
              DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 3 * 2 ** 70 + 1}])])]
    for edges in ("generators", "lines"):
        decoder = QuditUnionFindDecoder(edges=edges)
        got = [_compiled(decoder, dem) for dem in models]
        with monkeypatch.context() as m:
            m.setattr(union_find, "_native_edges", lambda dem, resolved: None)
            want = [_compiled(decoder, dem) for dem in models]
        assert [k for k, w in enumerate(want) if isinstance(w, str)] == [1, 2, 3], want
        for a, b in zip(got, want):
            if isinstance(b, str):
                assert a == b
            else:
                _assert_same_union_find(a, b)
        assert got[0].approximate_tables is True


@needs_native
def test_native_edges_refuse_arrays_that_do_not_fit():
    native = _backend._native()
    ints = functools.partial(np.array, dtype=np.int64)
    good = (np.array([0.1]), ints([0, 1]), ints([0, 2]), ints([0, 1]), ints([1, 2]))

    def find(columns, d=3, nd=2, no=0):
        return native.union_find_edges(columns, d, nd, no, 100, _line_probability, True)

    assert find(good) is not None
    for k, bad in ((0, np.array([1.5])), (0, np.array([np.nan])), (0, np.array([1])), (1, ints([0, 2])),
                   (1, ints([0, 0])), (2, ints([0, 3])), (2, ints([1, 2])), (3, ints([0])),
                   (3, ints([0, 2])), (3, ints([-1, 1])), (4, np.array([1.0, 2.0]))):
        assert find(good[:k] + (bad,) + good[k + 1:]) is None, (k, bad)
    assert find(good[:4]) is None and find({}) is None
    for options in ({"d": 4}, {"d": 1}, {"nd": -1}, {"no": -1}, {"nd": 2 ** 40}):
        assert find(good, **options) is None
