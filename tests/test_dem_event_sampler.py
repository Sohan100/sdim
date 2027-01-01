"""The DEM sampler on noise events (sdim._streams.EVENTS): its rows, the calls on one stream and what keeps the default walk."""

import contextlib
import gc
import itertools
import os
import random
import subprocess
import sys
import threading
from fractions import Fraction

import numpy as np
import pytest

import sdim
from sdim import _backend, _streams
from sdim import _poisson_build as build
from sdim import _dem_event_sampler as events_module
from sdim import dem as dem_module
from sdim._backend import _without_native
from sdim._dem_event_sampler import EventDemSampler
from sdim._model_store import ModelStore
from sdim._poisson_build import build_plan
from sdim._poisson_kernel import EventStream
from sdim._poisson_plan import DEM_STREAM, MAX_PAIRS
from sdim._poisson_plan import value_bytes as plan_value_bytes
from sdim._poisson_rows import _row_rules, native_rows
from sdim.circuit import Circuit
from sdim.dem import CompiledDemSampler, DetectorErrorModel, ErrorMechanism, PauliTable
from sdim._poisson_fired import FiredLists
from sdim.program import Program
from ._streams import switched

from . import _law
from .testdata import make_event_vectors as vectors

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _events_on(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(dem_module, "_CHAIN_STREAM", False)


def _circuit(q, rounds=3):
    c = Circuit(5, q)
    for r in range(rounds):
        c.add_gate("N1", [0, 2, 4], noise_channel="d", prob=0.05)
        c.add_gate("CNOT", [0, 2], [1, 3])
        c.add_gate("N2", [0, 2], [1, 3], prob=0.04)
        c.add_gate("N1", [1, 3], noise_channel="f", prob=0.1)
        c.add_gate("M", [1, 3])
        c.add_gate("DETECTOR", expr="rec[-1]" if r == 0 else "rec[-1] - rec[-3]")
        c.add_gate("DETECTOR", expr="rec[-2]" if r == 0 else "rec[-2] - rec[-4]")
    c.add_gate("M", [0, 2, 4])
    c.add_gate("DETECTOR", expr="rec[-1]")
    return c


def _default(dem, seed, dtype=np.int64):
    saved, _streams.EVENTS = _streams.EVENTS, False
    try:
        sampler = dem.compile_sampler(seed, dtype)
    finally:
        _streams.EVENTS = saved
    assert type(sampler) is CompiledDemSampler
    return sampler


def _expected(dem, seed, shots):
    rows = EventStream(dem, seed).rows(shots)
    return rows[:, :dem.num_detectors], rows[:, dem.num_detectors:]


def _with_lists(dem, seed, shots):
    """The rows of the stream and the lists of the mechanisms that fired in them."""
    stream = EventStream(dem, seed)
    return *_expected(dem, seed, shots), FiredLists(dem, stream.plan).draw(stream, 0, shots)


def _equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if isinstance(x, tuple):
            _equal(x, y)
        else:
            assert np.array_equal(x, y)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3, 5, 6, 257, 65537, 2147483629])
def test_every_output_has_the_rows_of_the_stream(q, native, monkeypatch):
    monkeypatch.setattr("sdim._streams.events_at", lambda q: True)      # at q = 6 too
    dem = vectors.mixed_model(q)
    want = _expected(dem, 5, 2500)
    with _without_native() if not native else contextlib.nullcontext():
        for dtype in ("auto", np.uint32, np.int64):
            _equal(dem.sample(2500, 5, dtype), want)
            sampler = dem.compile_sampler(5, dtype)
            assert type(sampler) is EventDemSampler
            got = sampler.sample(2500)
            _equal(got, want)
            assert got[0].dtype == got[1].dtype == sampler.dtype
        sampler = dem.compile_sampler(5)
        into = np.full(want[0].shape, 7, dtype=np.int64), np.full(want[1].shape, 7, dtype=np.int64)
        sampler.sample_into(*into)
        _equal(into, want)
        sparse, obs = dem.compile_sampler(5, "auto").sample_sparse(2500)
        _equal((sparse.to_dense(dem.num_detectors), obs), want)
        assert sparse.offsets.dtype == sparse.detector_index.dtype == np.int64 and sparse.value.dtype == obs.dtype
        _equal(dem.compile_sampler(5, fast=True).sample(2500), want)
        _equal(dem.sample(2500, 5, fast=True), want)
        if q == 2:
            packed = tuple(np.packbits(x.astype(np.uint8), axis=1, bitorder="little") for x in want)
            _equal(dem.sample(2500, 5, bit_packed=True), packed)
            _equal(dem.compile_sampler(5).sample(2500, bit_packed=True), packed)


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_calls_of_every_kind_continue_one_stream(q):
    dem = vectors.mixed_model(q)
    total = 6000
    want = _expected(dem, 9, total)
    lists = _with_lists(dem, 9, total)
    rng = np.random.default_rng(q)
    for _ in range(6):
        sampler, at = dem.compile_sampler(9), 0
        while at < total:
            n = min(total - at, int(rng.choice([0, 1, 7, 32, 33, 255, 256, 700, 1024, 1500])))
            kind = int(rng.integers(6))
            part = tuple(x[at:at + n] for x in want)
            fired = (lists[0][at:at + n], lists[1][at:at + n], dem_module._fired_rows(lists[2], at, at + n))
            if kind == 0:
                _equal(sampler.sample(n), part)
            elif kind == 1:
                sparse, obs = sampler.sample_sparse(n)
                _equal((sparse.to_dense(dem.num_detectors), obs), part)
            elif kind == 2:
                into = np.ones(part[0].shape, dtype=np.int64), np.ones(part[1].shape, dtype=np.int64)
                sampler.sample_into(*into)
                _equal(into, part)
            elif kind == 3:
                _equal(sampler.sample(n, True), fired)
            elif kind == 4:
                sparse, obs, got = sampler.sample_sparse(n, True)
                _equal((sparse.to_dense(dem.num_detectors), obs, got), fired)
            else:
                keep = (part[0][:, [0, 2]] == 0).all(axis=1)
                got = sampler.sample(n, postselect=[2, 0])
                _equal(got[:2], tuple(x[keep] for x in part))
                assert got[2] == n - keep.sum()
            at += n


def test_iterators_and_fired_rows_with_a_mask():
    dem = vectors.mixed_model(3)
    want = _expected(dem, 4, 3000)
    chunks = list(dem.compile_sampler(4).iter_sample(3000, 700))
    _equal([np.concatenate(x) for x in zip(*chunks)], want)
    chunks = list(dem.compile_sampler(4).iter_sample_sparse(3000, 700))
    _equal([np.concatenate([s.to_dense(dem.num_detectors) for s, _ in chunks]),
            np.concatenate([o for _, o in chunks])], want)
    det, obs, lists = _with_lists(dem, 4, 900)
    keep = np.flatnonzero(det[:, 1] == 0)
    assert 0 < len(keep) < 900
    dense = dem.compile_sampler(4).sample(900, True, postselect=[1])
    sparse, *rest = dem.compile_sampler(4).sample_sparse(900, True, postselect=[1])
    for got in (dense, (sparse.to_dense(dem.num_detectors), *rest)):
        _equal(got[:2], (det[keep], obs[keep]))
        assert got[-1] == 900 - len(keep) and len(got[2].offsets) == len(keep) + 1
        for i, k in enumerate(keep.tolist()):
            _equal(dem_module._fired_rows(got[2], i, i + 1), dem_module._fired_rows(lists, k, k + 1))


@pytest.mark.parametrize("q", [2, 3])
def test_threads_do_not_change_the_rows(q, monkeypatch):
    dem = vectors.mixed_model(q)
    want = _expected(dem, 6, 50_000)
    from sdim import _poisson_kernel
    monkeypatch.setattr(_poisson_kernel, "_SERIAL_NS", 0)
    monkeypatch.setattr("sdim._poisson_plan.SERIAL_NS", 0)
    monkeypatch.setattr(_poisson_kernel, "_THREAD_NS", 1)
    monkeypatch.setattr(_poisson_kernel, "thread_count", lambda: 4)
    sampler = dem.compile_sampler(6, "auto")
    det, obs = np.ones(want[0].shape, sampler.dtype), np.ones(want[1].shape, sampler.dtype)
    sampler.sample_into(det[:333], obs[:333])
    sampler.sample_into(det[333:], obs[333:])
    _equal((det, obs), want)
    _equal(dem.sample(50_000, 6), want)


@pytest.mark.parametrize("q", [2, 3])
def test_a_large_call_into_arrays_starts_threads(q, monkeypatch):
    # The cost of the whole call counts, not that of a tile.
    if _backend._native() is None:
        pytest.skip("the numba kernel draws into an array of its own")
    from sdim import _poisson_kernel
    used = []
    monkeypatch.setattr(_poisson_kernel, "thread_count", lambda: 4)
    monkeypatch.setattr(dem_module, "_run_tasks", lambda task, parts, threads: (
        used.append(threads), [task(i) for i in range(parts)]))
    dem = vectors.mixed_model(q)
    sampler = dem.compile_sampler(6, "auto")
    sampler.sample(1)
    tiles = int(4 * _poisson_kernel._SERIAL_NS / sampler._events._tile_cost()) + 1
    shots = tiles * sampler._events.plan.shots
    want = _expected(dem, 6, shots + 1)
    det = np.empty((shots, dem.num_detectors), sampler.dtype)
    obs = np.empty((shots, dem.num_observables), sampler.dtype)
    used.clear()
    sampler.sample_into(det, obs)
    assert used == [4]
    _equal((det, obs), (want[0][1:], want[1][1:]))


def test_small_pieces_of_sparse_rows(monkeypatch):
    from sdim import _dem_event_sampler
    monkeypatch.setattr(_dem_event_sampler, "_SPARSE_PIECE_BYTES", 1)
    for q, native in itertools.product((2, 5), (True, False)):
        dem = vectors.mixed_model(q)
        want = _expected(dem, 2, 5000)
        with contextlib.nullcontext() if native else _without_native():
            sampler = dem.compile_sampler(2)
            parts = [sampler.sample_sparse(n) for n in (10, 4000, 990)]
        _equal((np.concatenate([s.to_dense(dem.num_detectors) for s, _ in parts]),
                np.concatenate([o for _, o in parts])), want)


def test_large_calls_count_the_draws_among_their_work(monkeypatch):
    asked = []
    monkeypatch.setattr(EventStream, "_share", lambda self, task, n, work, threads: asked.append(work) or task(0, n))
    dem = DetectorErrorModel.from_circuit(_circuit(5))
    sampler = dem.compile_sampler(3, np.int32)
    for det, _ in sampler.iter_sample(5000, 5000):
        assert np.array_equal(det, _expected(dem, 3, 5000)[0])
    if _backend._native() is not None:
        assert min(asked) >= 4 * sampler._events._tile_cost()


@pytest.mark.parametrize("q, dtype", [(2, np.int64), (2, np.bool_), (2, np.uint8), (2, np.float32), (3, np.uint8),
                                      (3, np.bool_), (257, np.uint16), (257, np.int64), (2147483629, np.int64)])
@pytest.mark.parametrize("native", [True, False])
def test_short_calls_give_the_rows_of_a_large_one(q, dtype, native):
    with contextlib.nullcontext() if native else _without_native():
        dem = DetectorErrorModel.from_circuit(_circuit(q))
        try:
            sampler = dem.compile_sampler(6, dtype)
        except (TypeError, ValueError):
            pytest.skip("the sampler does not have this type")
        want, at = [x.astype(dtype) for x in _expected(dem, 6, 6000)], 0
        for k, n in enumerate([1, 16, 0, 1, 1006, 1, 1024, 1023, 2, 256, 300, 1100, 1, 7]):
            packed = q == 2 and k % 3 == 1
            got = sampler.sample(n, bit_packed=packed)
            for a, b in zip(got, want):
                b = b[at:at + n]
                b = np.packbits(b != 0, axis=1, bitorder="little") if packed else b
                assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
                assert a.flags.c_contiguous and a.flags.writeable
            at += n


def test_short_calls_end_with_the_stream():
    # The stream of a model with many blocks ends before 2**63 shots.
    dem = DetectorErrorModel(2, 30, 0, [ErrorMechanism(2.0 ** -(k + 1), [{t: 1 for t in range(g, g + i + 1)} for g in range(rank)])
                                        for i in range(12) for rank in (1, 2) for k in range(4)])
    for native in (True, False):
        with contextlib.nullcontext() if native else _without_native():
            sampler = dem.compile_sampler(6)
            blocks = len(build_plan(dem).blocks)
            assert blocks > 8
            end = MAX_PAIRS // blocks * 1024
            sampler._events._next = end - 1
            assert sampler.sample(1)[0].shape == (1, dem.num_detectors)
            for _ in range(2):
                with pytest.raises(ValueError, match="no more shots"):
                    sampler.sample(1)
                assert sampler._events._next == end


def test_the_call_that_makes_its_arrays_checks_its_arguments():
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    dem = DetectorErrorModel.from_circuit(_circuit(3))
    rows, det, isa = native_rows(dem, 1, 3, DEM_STREAM)[3], dem.num_detectors, _backend.native_isa()
    good = [0, 5, np.dtype(np.int32), det, 0, False, isa]
    assert [x.shape for x in rows.sample_new(*good)] == [(5, det), (5, 0)]
    for at, value in ((0, -1), (0, 2 ** 63 - 1), (1, 0), (1, -1), (2, np.int32), (2, "i4"), (3, -1),
                      (3, 2 ** 40), (4, -1), (4, 1000), (6, "none")):
        # It raises, or gives None, and then the caller's other route raises.
        try:
            assert rows.sample_new(*good[:at], value, *good[at + 1:]) is None, (at, value)
        except (ValueError, TypeError):
            pass


def test_calls_from_several_threads_share_the_stream(monkeypatch):
    from sdim import _dem_event_sampler
    monkeypatch.setattr(_dem_event_sampler, "_SPARSE_PIECE_BYTES", 1)
    dem = DetectorErrorModel.from_circuit(_circuit(3))
    sampler, found, lock = dem.compile_sampler(8), [], threading.Lock()

    def work(k):
        for _ in range(8):
            rows = sampler.sample(1500)[0] if k % 2 else sampler.sample_sparse(1500)[0].to_dense(dem.num_detectors)
            with lock:
                found.append(rows.tobytes())

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    rows = _expected(dem, 8, 32 * 1500)[0]
    assert sorted(found) == sorted(rows[i:i + 1500].tobytes() for i in range(0, len(rows), 1500))


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_rows_have_the_law_of_the_circuit_model(q):
    dem = DetectorErrorModel.from_circuit(_circuit(q, 1 if q > 2 else 2))
    assert type(dem.__dict__["mechanisms"]) is ModelStore or _backend._native() is None
    law = _law.dem_law(dem)
    det, obs = dem.compile_sampler(3).sample(1_000_000)
    assert _law.chi_square_test(det, obs, law).passed


@pytest.mark.parametrize("q", [2, 3])
def test_a_model_from_a_circuit_never_makes_its_list(q):
    if _backend._native() is None:
        pytest.skip("the arrays come from the extension")
    dem = DetectorErrorModel.from_circuit(_circuit(q))
    rows = []
    for native in (True, False):
        with contextlib.nullcontext() if native else _without_native():
            sampler = dem.compile_sampler(7)
            rows.append(sampler.sample(3000))
            assert type(dem.__dict__["mechanisms"]) is ModelStore
    sampler.sample(5, True)
    assert type(dem.__dict__["mechanisms"]) is ModelStore
    _equal(*rows)
    assert dem.mechanisms                      # makes the list
    _equal(dem.compile_sampler(7).sample(3000), rows[0])


@pytest.mark.parametrize("read", [False, True])
def test_later_changes_to_the_model_do_not_reach_the_sampler(read):
    dem = DetectorErrorModel.from_circuit(_circuit(2))
    other = DetectorErrorModel.from_circuit(_circuit(2))
    if read:
        assert dem.mechanisms
    sampler = dem.compile_sampler(1)
    for m in dem.mechanisms:
        m.probability = 1.0
    del dem.mechanisms[2:]
    _equal(sampler.sample(500), _expected(other, 1, 500))
    det, obs, lists = _with_lists(other, 1, 1000)
    _equal(sampler.sample(500, True), (det[500:], obs[500:], dem_module._fired_rows(lists, 500, 1000)))
    _equal(sampler.fault_count_distribution(4), _default(other, 1).fault_count_distribution(4))
    _equal(sampler.sample_with_fault_count(2, 300), _default(other, 1).sample_with_fault_count(2, 300))
    fired = _default(other, 1).sample(200, True)
    _equal(sampler.apply_fired(fired[2]), fired[:2])


# Its exact sum is above 1, its sum in floating point is 1.
_ABOVE_1 = PauliTable(2, [(1, 0), (0, 1), (1, 1)], [0.1, 0.2, 0.7000000000000001])
_HALF = PauliTable(2, [(1, 0), (0, 1)], [0.2, 0.3])

# What the events do not take, with its rows or its error on the default walk.
_KEPT = {"below 0": (2, [ErrorMechanism(-0.1, [{0: 1}]), ErrorMechanism(0.2, [{1: 1}])]),
         "above 1": (3, [ErrorMechanism(1.5, [{0: 1}])]),
         "below 0 at a composite q": (4, [ErrorMechanism(-0.1, [{0: 1}])]),
         "below 0 without targets": (2, [ErrorMechanism(-0.1, []), ErrorMechanism(0.2, [{1: 1}])]),
         "above 1 without targets": (3, [ErrorMechanism(1.5, [{}]), ErrorMechanism(0.2, [{1: 1}])]),
         "dimension 1": (1, [ErrorMechanism(0.5, [{0: 1}])])}
_WRONG = {"nan": (2, [ErrorMechanism(float("nan"), [{0: 1}])]), "target": (2, [ErrorMechanism(0.1, [{9: 1}])]),
          "table above 1": (2, [ErrorMechanism(_ABOVE_1.probability, [{0: 1}, {1: 1}], table=_ABOVE_1)]),
          "table of another total": (2, [ErrorMechanism(0.4, [{0: 1}, {1: 1}], table=_HALF)]),
          "table with a generator too few": (3, [ErrorMechanism(0.5, [{0: 1}], table=_HALF)]),
          "dimension 0": (0, [ErrorMechanism(0.1, [{0: 1}])]),
          "dimension 2**31": (1 << 31, [ErrorMechanism(0.1, [{0: 1}])])}


def _changed_list(seed):
    seed[0] = 6


def _changed_inside(seed):
    seed.entropy[0] = 6


# How a seed is made, and what the caller does with it once the sampler is there.
_SEEDS = {
    "int": (lambda: 5, None),
    "numpy int": (lambda: np.int64(5), None),
    "list": (lambda: [5, 9], _changed_list),
    "array": (lambda: np.array([5, 9]), _changed_list),
    "sequence of an int": (lambda: np.random.SeedSequence(5), lambda seed: seed.spawn(3)),
    "sequence of a list": (lambda: np.random.SeedSequence([5, 9]), _changed_inside),
    "sequence of an array": (lambda: np.random.SeedSequence(np.array([5, 9])), _changed_inside),
    "child": (lambda: np.random.SeedSequence([5, 9], pool_size=8).spawn(2)[1], _changed_inside),
}


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("name", list(_SEEDS))
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_later_changes_to_the_seed_do_not_reach_the_sampler(q, name, stored, native):
    make, change = _SEEDS[name]
    dem = vectors.mixed_model(q)
    if stored:
        dem = DetectorErrorModel.from_circuit(_circuit(q))
    calls = (lambda s: s.sample(300), lambda s: s.sample(300, return_fired=True), lambda s: s.sample_with_fault_count(2, 300))
    with _without_native() if not native else contextlib.nullcontext():
        want = [call(dem.compile_sampler(make())) for call in calls]
        _equal(want[0], _expected(dem, make(), 300))
        for i, call in enumerate(calls):
            seed = make()
            sampler = dem.compile_sampler(seed)
            assert type(sampler) is EventDemSampler
            if change is not None:
                change(seed)
            _equal(call(sampler), want[i])
        _equal(want[1], _with_lists(dem, make(), 300))
        # The default walk behind the sampler has the seed of the caller, too.
        _equal(want[2], _default(dem, make()).sample_with_fault_count(2, 300))


def test_a_seed_changed_before_it_is_used_keeps_the_state_of_its_sequence():
    dem = vectors.mixed_model(2)
    entropy = [5, 9]
    seed = np.random.SeedSequence(entropy)
    entropy[0] = 6
    sampler = dem.compile_sampler(seed)
    _equal(sampler.sample(300), _expected(dem, [5, 9], 300))
    assert seed.entropy is entropy and seed.n_children_spawned == 0


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("seed", [np.random.default_rng(5), -1, [-1], "5", 1.5], ids=str)
def test_a_wrong_seed_gives_the_error_of_the_default_walk(monkeypatch, seed, fast):
    dem = vectors.mixed_model(2)
    errors = []
    for switch in (False, True):
        monkeypatch.setattr(_streams, "EVENTS", switch)
        with pytest.raises((TypeError, ValueError)) as error:
            dem.compile_sampler(seed, fast=fast)
        errors.append((error.type, str(error.value)))
    assert errors[0] == errors[1]


@pytest.mark.parametrize("name", list(_KEPT))
def test_a_model_that_keeps_the_default_walk(name):
    q, mechanisms = _KEPT[name]
    dem = DetectorErrorModel(q, 3, 1, mechanisms)
    want = _default(dem, 3).sample(700, True)
    sampler = dem.compile_sampler(3)
    assert type(sampler) is CompiledDemSampler
    _equal(sampler.sample(700, True), want)
    _equal(dem.sample(700, 3), want[:2])


@pytest.mark.parametrize("q", [2, 3, 4, 6])
def test_a_probability_that_is_no_number(q):
    dem = DetectorErrorModel(q, 3, 1, [ErrorMechanism(None, [{0: 1}]), ErrorMechanism(0.2, [{1: 1}])])
    for shots in (0, 5):
        def result(events, call):
            saved, _streams.EVENTS = _streams.EVENTS, events
            try:
                return [a.shape for a in call()]
            except Exception as error:
                return type(error), str(error)
            finally:
                _streams.EVENTS = saved
        for call in (lambda: dem.sample(shots, 3), lambda: dem.compile_sampler(3).sample(shots)):
            assert result(True, call) == result(False, call)


@pytest.mark.skipif(_backend._native() is None, reason="needs the compiled extension")
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_a_list_is_copied_and_the_default_walk_packed_when_a_call_needs_it(monkeypatch, q):
    listed = [ErrorMechanism(0.01 * (i % 7 + 1), [{i % 9: 1 + i % (q - 1), 9: -i}, {(i * i) % 9: 1}][:1 + i % 2])
              for i in range(60)]
    dem, other = (DetectorErrorModel(q, 9, 1, [ErrorMechanism(m.probability, [dict(g) for g in m.generators])
                                               for m in listed]) for _ in range(2))
    made = []
    init = events_module._DefaultSampler.__init__
    monkeypatch.setattr(events_module._DefaultSampler, "__init__", lambda self, *a, **k: (made.append(1), init(self, *a, **k))[1])
    sampler = dem.compile_sampler(1)
    dem.mechanisms[0].generators[0].clear()
    dem.mechanisms[1].probability = 1.0
    del dem.mechanisms[2:]
    _equal(sampler.sample(256), _expected(other, 1, 256))
    assert not made
    fired = sampler.sample(256, True)
    assert not made
    whole = _with_lists(other, 1, 512)
    _equal(fired, (whole[0][256:], whole[1][256:], dem_module._fired_rows(whole[2], 256, 512)))
    _equal(sampler.fault_count_distribution(3), _default(other, 1).fault_count_distribution(3))
    assert made == [1]


@pytest.mark.skipif(_backend._native() is None, reason="needs the compiled extension")
def test_the_arrays_of_a_list():
    native = _backend._native()

    def columns(mechanisms):
        dem = DetectorErrorModel(3, 4, 0, [])
        dem.__dict__["mechanisms"] = mechanisms
        made = native_rows(dem, 1, 3, DEM_STREAM)
        return None if made is None else native.unpacked_columns(made[4])

    a, b = ErrorMechanism(0.5, [{3: -1, 0: 2}, {}]), ErrorMechanism(0.25, [])
    got = columns([a, b])
    assert [x.tolist() for x in got] == [[0.5, 0.25], [0, 2, 2], [0, 2, 2], [3, 0], [-1, 2]]
    assert columns([]) is None      # the caller takes the usual route

    class Other(ErrorMechanism):
        pass

    for wrong in (Other(0.5, []), ErrorMechanism(1, []), ErrorMechanism(None, []), ErrorMechanism(0.5, ({0: 1},)),
                  ErrorMechanism(0.5, [{True: 1}]), ErrorMechanism(0.5, [{0: 1.0}]), ErrorMechanism(0.5, [{1 << 63: 1}]),
                  ErrorMechanism(0.5, [{0: np.int64(1)}]), ErrorMechanism(0.5, [[0]]), None,
                  ErrorMechanism(_HALF.probability, [{0: 1}, {1: 1}], table=_HALF)):
        assert columns([a, wrong]) is None
    assert columns((a,)) is None


@pytest.mark.parametrize("name", list(_WRONG))
def test_a_wrong_model_gives_the_error_of_the_default_walk(name):
    q, mechanisms = _WRONG[name]
    dem = DetectorErrorModel(q, 3, 1, mechanisms)
    with pytest.raises(ValueError) as want:
        _default(dem, 3)
    for call in (lambda: dem.compile_sampler(3), lambda: dem.sample(5, 3)):
        with pytest.raises(ValueError) as got:
            call()
        assert str(got.value) == str(want.value)


def _table(rows, probabilities):
    return PauliTable(len(rows[0]), rows, probabilities)


# Models that neither route takes: the mechanisms, then other fields of the model.
_PAIR = [{0: 1}, {1: 1}]
_REFUSED = {
    "rows above 1": ([(_table([(1, 0), (0, 1)], [0.6, 0.6]), [{0: 1}, {}], None)], {}),
    "a generator for two coordinates": ([(_HALF, [{0: 1}], None)], {}),
    "no generator": ([(_HALF, [], None)], {}),
    "three generators for two coordinates": ([(_HALF, [*_PAIR, {2: 1}], None)], {}),
    "a row below 0": ([(_table([(1, 0), (0, 1)], [0.6, -0.5]), _PAIR, None)], {}),
    "a row of 0": ([(_table([(1, 0), (0, 1)], [0.6, 0.0]), _PAIR, None)], {}),
    "a nan row": ([(_table([(1, 0), (0, 1)], [0.6, float("nan")]), _PAIR, None)], {}),
    "an infinite row": ([(_table([(1, 0), (0, 1)], [0.6, float("inf")]), _PAIR, None)], {}),
    "the identity as a row": ([(_table([(1, 0), (0, 0)], [0.2, 0.3]), _PAIR, None)], {}),
    "a coefficient of q or above": ([(_table([(1, 0), (0, 4)], [0.2, 0.3]), _PAIR, None)], {}),
    "a negative coefficient": ([(_table([(1, 0), (0, -1)], [0.2, 0.3]), _PAIR, None)], {}),
    "another total": ([(_HALF, _PAIR, 0.4)], {}),
    "a target outside": ([(_HALF, [{0: 1}, {7: 1}], None)], {}),
    "a negative target": ([(_HALF, [{0: 1}, {-1: 1}], None)], {}),
    "a wrong table after a right one": ([(_HALF, _PAIR, None), (_table([(1, 0), (0, 1)], [0.6, 0.6]), _PAIR, None)], {}),
    "approximate": ([(_HALF, _PAIR, None)], {"approximate": True}),
    "a nan mechanism": ([(None, [{0: 1}], float("nan"))], {}),
    "a mechanism with a target outside": ([(None, [{4: 1}], 0.1)], {}),
}


@pytest.mark.parametrize("q", [3, 4])
@pytest.mark.parametrize("name", list(_REFUSED))
def test_both_routes_refuse_the_same_models(monkeypatch, name, q):
    listed, fields = _REFUSED[name]

    def model():
        mechanisms = [ErrorMechanism(table.probability if p is None else p, generators, table=table)
                      for table, generators, p in listed]
        # Other mechanisms on both sides, so that the wrong one is not alone.
        dem = DetectorErrorModel(q, 3, 1, [ErrorMechanism(0.1, [{0: 1}]), *mechanisms, ErrorMechanism(0.1, [{1: 1}])])
        for field, value in fields.items():
            setattr(dem, field, value)
        return dem

    def errors():
        found = []
        for call in (lambda: model().compile_sampler(3), lambda: model().compile_sampler(3, fast=True),
                     lambda: model().sample(5, 3), lambda: model().sample(0, 3), lambda: model().sample(5, 3, fast=True),
                     lambda: CompiledDemSampler(model(), 3)):
            try:
                found.append(type(call()).__name__ and "nothing")
            except Exception as error:
                found.append((type(error), str(error).replace(repr(q), "q")))
        return found

    monkeypatch.setattr(_streams, "EVENTS", False)
    default = errors()
    monkeypatch.setattr(_streams, "EVENTS", True)
    events = errors()
    assert default[0][0] is ValueError and default[2][0] is ValueError
    # Without shots the default walk of `sample` does not read the mechanisms.
    default.pop(3), events.pop(3)
    assert events == default


@pytest.mark.parametrize("q", [2, 3])
def test_tables_without_rates_need_no_default_walk(q):
    """A table that has X and Z often and XZ never has a negative rate. Its first events have its law."""
    table = PauliTable(2, [(1, 0), (0, 1)], [0.2, 0.3])
    dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(table.probability, [{0: 1}, {1: 1}], table=table)])
    sampler = dem.compile_sampler(2)
    assert type(sampler) is EventDemSampler
    det, obs = sampler.sample(1_000_000)
    assert _law.chi_square_test(det, obs, _law.dem_law(dem)).passed


@pytest.mark.parametrize("q", [2, 3, 5, 257, 65537, 2147483629])
def test_the_rows_made_in_one_call_are_those_of_the_plan(q):
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    dem = DetectorErrorModel.from_circuit(_circuit(q))
    key = _backend._native().seed_stream_key(11)
    size, width, shots, rows, copy = native_rows(dem, *key, DEM_STREAM)
    assert copy is None
    plan = build_plan(dem)
    assert (size, width, shots) == plan[:3] and rows.blocks == len(plan.blocks)
    events = float(plan.mean[:, 2].sum()) + float(plan.mean[:, 1].sum(dtype=float)) / 2 ** 64
    assert rows.events == pytest.approx(events, rel=1e-12)
    stream = EventStream(dem, 11, plan=plan)
    out = np.empty(3 * shots * stream._stride * stream._dtype.itemsize, dtype=np.uint8)
    gc.collect()
    rows.draw(2, 3, out, _backend.native_isa())
    assert out.tobytes() == stream.tiles(2, 3).tobytes()


_PLAIN = [(0.05, [{0: 1}, {1: 1, 2: 1}]), (0.3, [{2: 1}]), (1.0, [{3: 1, 0: 1}]), (0.0, [{1: 1}]), (0.2, []), (0.1, [{}])]


@pytest.mark.parametrize("q, mechanisms", [
    (2, _PLAIN), (3, _PLAIN), (2, [(0.2, [{0: 3, 1: -1}, {4: 2}]), (0.01, [{4: 1}])]),
    (5, [(0.2, [{0: 3, 1: -1}, {4: 12}]), (0.01, [{4: 1}])]), (2147483629, [(0.3, [{0: 2147483628, 4: -7}, {1: 5}])]),
    (2, [(0.1, [{k: 1} for k in range(5)])])])
@pytest.mark.parametrize("seed", [7, np.random.SeedSequence(7)])
def test_a_list_is_copied_when_the_sampler_is_made(monkeypatch, q, mechanisms, seed):
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    made = [ErrorMechanism(p, generators) for p, generators in mechanisms]
    dem = DetectorErrorModel(q, 4, 1, made)
    same = DetectorErrorModel(q, 4, 1, [ErrorMechanism(p, [dict(g) for g in gs]) for p, gs in mechanisms])
    want, fired = _expected(same, 7, 3000), _with_lists(same, 7, 3000)
    monkeypatch.setattr(events_module, "_DefaultSampler", None)     # nothing of the default walk is made yet
    sampler, other = dem.compile_sampler(seed), dem.compile_sampler(seed)
    monkeypatch.undo()
    for m in made:
        m.probability = 0.5
        for g in m.generators:
            g.clear()
    made.append(ErrorMechanism(1.0, [{1: 1}]))
    _equal(sampler.sample(3000), want)
    _equal(other.sample(3000, True), fired)


def test_the_copy_of_a_list_gives_the_columns_back():
    native = _backend._native()
    if native is None:
        pytest.skip("a call of the extension")
    for mechanisms in (_PLAIN, [(0.25, [{3: -2 ** 31, 0: 2 ** 31 - 1}])], [(0.0, [])]):
        dem = DetectorErrorModel(3, 4, 1, [ErrorMechanism(*m) for m in mechanisms])
        copy = native_rows(dem, 1, 3, DEM_STREAM)[4]
        probability, first, offset, target, value = native.unpacked_columns(copy)
        assert [(p, [dict(zip(target[offset[g]:offset[g + 1]].tolist(), value[offset[g]:offset[g + 1]].tolist()))
                     for g in range(first[i], first[i + 1])]) for i, p in enumerate(probability.tolist())] == mechanisms
    for bad in (b"", copy[:-1], copy + b"0", bytes(32)[:31], b"\xff" * 32):
        with pytest.raises(ValueError):
            native.unpacked_columns(bad)


def test_lists_that_are_not_copied():
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    table = PauliTable(2, [[1, 0]], [0.25])
    # The constructors turn some of these into plain numbers, so they are set later.
    for change in ({"probability": 1}, {"probability": 1.5}, {"probability": float("nan")}, {"generators": ({0: 1},)},
                   {"generators": [{0: True}]}, {"generators": [{0.0: 1}]}, {"generators": [{0: 2 ** 31}]},
                   {"generators": [{0: 2 ** 70}]}, {"generators": [{5: 1}]}, {"generators": [{-1: 1}]},
                   {"generators": [{0: 1}, {1: 1}], "table": table}):
        dem = DetectorErrorModel(2, 4, 1, [ErrorMechanism(0.1, [{0: 1}]), ErrorMechanism(0.1, [{0: 1}])])
        assert native_rows(dem, 1, 3, DEM_STREAM) is not None
        for name, value in change.items():
            setattr(dem.mechanisms[1], name, value)
        assert native_rows(dem, 1, 3, DEM_STREAM) is None, change
    assert native_rows(DetectorErrorModel(2, 4, 1, []), 1, 3, DEM_STREAM) is None


def _every_shape(q, repeats, held=True):
    """
    A model with sources of one to three rows and one to seven entries, some with repeated or zero coefficients. It holds
    a ModelStore, or its list.
    """
    rng = random.Random(q)
    mechanisms = []
    for _ in range(repeats):
        for rank in (1, 1, 2, 2, 3):
            shift = rng.randrange(40)
            generators = []
            for g in range(rank):
                size = rng.choice((1, 2, 2, 3, 7))
                generators.append({(shift + g + t) % 60: rng.choice((1, 1, 1, q - 1, 2, q)) for t in range(size)})
            if rng.random() < 0.1:
                generators[-1] = dict(generators[0])
            mechanisms.append(ErrorMechanism(rng.choice((0.0, 0.001, 0.01, 0.02, 0.3)), generators))
    mechanisms += [ErrorMechanism((q - 1) / q, [{3: 1}]), ErrorMechanism(0.01, [{}]), ErrorMechanism(0.01, [])]
    dem = DetectorErrorModel(q, 57, 3, mechanisms)
    if not held:
        return dem
    copy = native_rows(dem, 1, 3, DEM_STREAM)[4]
    dem.__dict__["mechanisms"] = ModelStore.copied(_backend._native().unpacked_columns(copy))
    return dem


@pytest.mark.parametrize("q", [2, 3, 5, 7, 257, 65537, 2147483629])
@pytest.mark.parametrize("repeats, held", [(1, True), (60, True), (60, False)])
def test_a_plan_written_piece_by_piece_has_the_rows_of_the_whole_plan(q, repeats, held):
    """The blocks and the sources are written when a draw needs them, in whatever order the calls come."""
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    dem = _every_shape(q, repeats, held)
    plan = build_plan(dem)
    want = EventStream(dem, 5, plan=plan).sample(6000, np.int64)
    for sizes in ([6000], [1] * 40 + [5960], [32, 1, 3000, 1, 2966], [1] * 3 + [30, 31, 32] * 20 + [2048, 2089]):
        sampler = dem.compile_sampler(5)
        assert type(sampler) is EventDemSampler and sampler._events._made is not None
        at = 0
        for n in sizes:
            packed = q == 2 and n % 2 == 0
            part = tuple(x[at:at + n] for x in want)
            _equal(sampler.sample(n, bit_packed=packed),
                   tuple(np.packbits(x, axis=1, bitorder="little") for x in part) if packed else part)
            at += n
    # Shots from anywhere, each on a plan of which nothing is written.
    for first in (0, 1023, 1024, 2500, 5999):
        sampler = dem.compile_sampler(5)
        sampler._events._next = first
        _equal(sampler.sample(1), tuple(x[first:first + 1] for x in want))
        assert sampler._events._next == first + 1


@pytest.mark.parametrize("q", [2, 3])
def test_threads_that_write_the_plan_together(q):
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    dem = _every_shape(q, 60)
    want = EventStream(dem, 5, plan=build_plan(dem)).sample(4096, np.int64)
    native, columns, isa = _backend._native(), (dem.num_detectors, dem.num_observables), _backend.native_isa()
    key = native.seed_stream_key(5)
    for _ in range(20):
        rows = native_rows(dem, *key, DEM_STREAM)[3]
        gate, wrong = threading.Barrier(4), []

        def work(k, rows=rows, gate=gate, wrong=wrong):
            gate.wait()
            for i in range(30):
                first = (977 * i + 311 * k) % 4000
                n = 4000 - first if i == 20 + k else 1 + i % 32
                det, obs = np.empty((n, columns[0]), np.int64), np.empty((n, columns[1]), np.int64)
                rows.sample(first, 0, n, det, obs, *columns, False, 0, isa)
                if (det != want[0][first:first + n]).any() or (obs != want[1][first:first + n]).any():
                    wrong.append((k, i))

        threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
        for x in threads:
            x.start()
        for x in threads:
            x.join()
        assert not wrong


@pytest.mark.parametrize("q", [2, 3, 257, 65537, 2147483646, 2147483647])
def test_residues_and_larger_arrays_share_a_stream(q):
    if _backend._native() is None:
        pytest.skip("needs the native sampler")
    dem = _every_shape(q, 1)
    sizes = (1000, 1000, 8193, 513, 1024, 2048, 2049)
    sampler = dem.compile_sampler(79, dtype="auto")
    want = dem.compile_sampler(79, dtype=np.int64).sample(sum(sizes))
    got = [sampler.sample(n) for n in sizes]
    for pieces, reference in zip(zip(*got), want):
        np.testing.assert_array_equal(np.concatenate(pieces), reference)


@pytest.mark.parametrize("q", [2, 3, 6, 256, 257, 65537, 2147483646, 2147483647])
def test_fresh_rows_over_many_tiles(q):
    if _backend._native() is None:
        pytest.skip("needs the native sampler")
    dem = DetectorErrorModel(q, 24, 1, [ErrorMechanism(.25, [{0: 1, 24: 1}]), ErrorMechanism(.6, [{23: 1}])])
    sizes = [1, 2048, 2049, 2730, 2731, 3]
    sampler = dem.compile_sampler(81, dtype="auto")
    want = dem.compile_sampler(81, dtype=np.int64).sample(sum(sizes))
    rows = native_rows(dem, *_backend._native().seed_stream_key(81), DEM_STREAM)[3]
    dtype, isa = np.dtype(np.min_scalar_type(q - 1)), _backend.native_isa()
    for n in (2049, 2730):
        made = rows.sample_residues(1, n, dtype, 24, 1, False, isa)
        assert made is not None
        for part, expected in zip(made, want):
            np.testing.assert_array_equal(part, expected[1:1 + n])
    assert rows.sample_residues(1, 2731, dtype, 24, 1, False, isa) is None
    got = [sampler.sample(n) for n in sizes]
    for parts, expected in zip(zip(*got), want):
        np.testing.assert_array_equal(np.concatenate(parts), expected)


@pytest.mark.parametrize("q, kind", [(2, np.uint8), (3, np.uint8), (257, np.uint16),
                                     (65537, np.int32), (2147483647, np.uint32)])
@pytest.mark.parametrize("columns", [(64, 1), (1, 64)])
def test_fresh_array_limits(q, kind, columns):
    if _backend._native() is None:
        pytest.skip("needs the native sampler")
    dem = DetectorErrorModel(q, *columns, [ErrorMechanism(.01, [{0: 1, 64: 1}])])
    isa, dtype = _backend.native_isa(), np.dtype(kind)
    shots, rows = native_rows(dem, *_backend._native().seed_stream_key(5), DEM_STREAM)[2:4]
    assert shots == 1024
    # A partial tile, then part of the next, just below 64 Ki values.
    want = EventStream(dem, 5, plan=build_plan(dem)).sample(1026, np.int64)
    made = rows.sample_residues(3, 1023, dtype, *columns, False, isa)
    for x, y in zip(made, want):
        assert x.dtype == dtype and x.flags.owndata and np.array_equal(x, y[3:])
    assert rows.sample_residues(3, 1024, dtype, *columns, False, isa) is None
    # Even a one-block stream can exhaust the signed range before its last pair.
    for sample in (rows.sample_new, rows.sample_residues):
        assert sample((1 << 63) - 1, 1, dtype, *columns, False, isa) is None


@pytest.mark.parametrize("q", [2, 3, 257, 65537, 2147483646, 2147483647])
def test_the_call_that_makes_its_arrays(q):
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    dem = _every_shape(q, 1)
    columns, isa = (dem.num_detectors, dem.num_observables), _backend.native_isa()
    width, shots, rows = native_rows(dem, *_backend._native().seed_stream_key(5), DEM_STREAM)[1:4]
    want = EventStream(dem, 5, plan=build_plan(dem)).sample(shots, np.int64)
    for dtype in (np.uint8, np.int16, np.uint32, np.int64):
        made = rows.sample_new(3, 9, np.dtype(dtype), *columns, False, isa)
        if np.dtype(dtype).itemsize < (1 if q == 2 else plan_value_bytes(q)):
            assert made is None
            continue
        for x, y in zip(made, want):
            assert type(x) is np.ndarray and x.dtype == dtype and x.flags.owndata and x.flags.writeable
            assert x.flags.c_contiguous and np.array_equal(x, y[3:12])
    bits = rows.sample_new(3, 9, np.dtype(np.uint8), *columns, True, isa)
    if q == 2:
        for x, y in zip(bits, want):
            assert x.dtype == np.uint8 and np.array_equal(x, np.packbits(y[3:12], axis=1, bitorder="little"))
    else:
        assert bits is None
    dtype = np.dtype(np.uint8 if q <= 256 else np.uint16 if q <= 65536 else np.uint32)
    n = 65535 // max(columns)
    both = EventStream(dem, 5, plan=build_plan(dem)).sample(shots + n, np.int64)
    for first in (0, 1, shots - 1, shots):
        made = rows.sample_residues(first, n, dtype, *columns, False, isa)
        for x, y in zip(made, both):
            assert x.dtype == dtype and np.array_equal(x, y[first:first + n])
    for first in (-1, (1 << 63) - 1):
        assert rows.sample_residues(first, shots, dtype, *columns, False, isa) is None
    assert rows.sample_residues(0, n + 1, dtype, *columns, False, isa) is None
    assert rows.sample_residues(0, n, dtype, *columns, True, isa) is None
    assert rows.sample_residues(0, shots, np.dtype(np.int64), *columns, False, isa) is None
    for invalid in (np.dtype(np.float32), np.dtype(np.uint32).newbyteorder("S")):
        assert rows.sample_residues(0, 1, invalid, *columns, False, isa) is None
        assert rows.sample_new(0, 1, invalid, *columns, False, isa) is None
    if dtype.itemsize > 1:
        assert rows.sample_residues(0, shots, dtype.newbyteorder("S"), *columns, False, isa) is None
    # Arrays that the pool of buffers can take are for the other call.
    n = 65536 // (8 * columns[0])
    assert rows.sample_new(0, n, np.dtype(np.int64), *columns, False, isa) is not None
    assert rows.sample_new(0, n + 1, np.dtype(np.int64), *columns, False, isa) is None
    good = [3, 9, np.dtype(np.int64), *columns, False, isa]
    for at, value in ((0, -1), (0, shots - 5), (1, 0), (1, shots + 1), (2, "int64"), (2, np.int64), (3, -1),
                      (3, width + 64), (4, 1 << 40), (5, True)):
        assert rows.sample_new(*good[:at], value, *good[at + 1:]) is None


def test_the_native_call_checks_its_arguments():
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    store = DetectorErrorModel.from_circuit(_circuit(2)).__dict__["mechanisms"]
    call = _backend._native().event_rows_of_model
    good = [store.columns(), 2, 7, 1024, 1024, 16, 32, 16, 32, build._rate_words, build._slow_counts, 1, 1, 3, 0, 0]
    assert call(*good) is not None
    assert call(*[(1, 2), *good[1:]]) is None               # not the columns of a store
    assert call(*[*good[:2], 3, *good[3:]]) is None         # a target outside the model
    for at, value in ((3, 1000), (3, 0), (3, 8192), (4, 0), (6, -1), (6, 129), (7, 0), (8, 0), (11, 0), (11, 1 << 53)):
        with pytest.raises(ValueError):
            call(*good[:at], value, *good[at + 1:])


def test_models_and_calls_without_rows():
    for dem in (DetectorErrorModel(3, 2, 1, []), DetectorErrorModel(2, 0, 0, []),
                DetectorErrorModel(2, 2, 0, [ErrorMechanism(0.0, [{0: 1}])])):
        sampler = dem.compile_sampler(1)
        for n in (0, 5):
            det, obs = sampler.sample(n)
            assert det.shape == (n, dem.num_detectors) and obs.shape == (n, dem.num_observables)
            assert not det.any() and not obs.any()
            sparse, obs = sampler.sample_sparse(n)
            assert sparse.num_shots == n and not len(sparse.value) and obs.shape == (n, dem.num_observables)
            assert sampler.sample(n, True)[2].num_shots == n


@pytest.mark.parametrize("native", [True, False])
def test_a_call_that_raises_leaves_the_stream_where_it_was(native, monkeypatch):
    from sdim import _dem_event_sampler, _poisson_kernel
    if native and _backend._native() is None:
        pytest.skip("the way of the extension")
    with contextlib.nullcontext() if native else _without_native():
        dem = vectors.mixed_model(5)
        want = _expected(dem, 4, 4000)
        sampler = dem.compile_sampler(4)
        _equal(sampler.sample(100), tuple(x[:100] for x in want))
        calls = []

        def fails(det):
            calls.append(len(det))
            if len(calls) == 2:
                raise KeyboardInterrupt
            return dem_module._sparsify(det)

        def stops(parts, dtype):
            calls.append(len(parts))
            raise KeyboardInterrupt

        if native:
            # The extension draws the parts on threads, and the call ends while it joins them.
            monkeypatch.setattr(_dem_event_sampler, "_SPARSE_THREAD_NS", 1)
            monkeypatch.setattr(_poisson_kernel, "thread_count", lambda: 2)
            monkeypatch.setattr(_dem_event_sampler, "_join_sparse", stops)
        else:
            monkeypatch.setattr(_dem_event_sampler, "_SPARSE_PIECE_BYTES", 1)
            monkeypatch.setattr(_dem_event_sampler, "_sparsify", fails)
        with pytest.raises(KeyboardInterrupt):
            sampler.sample_sparse(3500)
        assert calls
        with pytest.raises(ValueError):
            sampler.sample(-1)
        _equal(sampler.sample(3900), tuple(x[100:] for x in want))


@pytest.mark.parametrize("q, error", [(2, KeyboardInterrupt), (5, MemoryError)])
def test_sparse_join_failure_restores_the_stream(q, error, monkeypatch):
    with _without_native():
        model = vectors.mixed_model(q)
        sampler = model.compile_sampler(4)
        shots = sampler._events.plan.shots + 1
        expected = _expected(model, 4, 11 + shots + 3)
        _equal(sampler.sample(11), tuple(x[:11] for x in expected))
        attempted = []

        def fail(parts, dtype):
            attempted.append(len(parts))
            raise error

        with monkeypatch.context() as m:
            m.setattr(events_module, "_SPARSE_PIECE_BYTES", 1)
            m.setattr(events_module, "_join_sparse", fail)
            with pytest.raises(error):
                sampler.sample_sparse(shots)
        assert attempted == [2]
        assert sampler._events._next == 11
        sparse, obs = sampler.sample_sparse(shots)
        _equal((sparse.to_dense(model.num_detectors), obs), tuple(x[11:-3] for x in expected))
        _equal(sampler.sample(3), tuple(x[-3:] for x in expected))


@pytest.mark.parametrize("stream", ["events", "default", "chain"])
@pytest.mark.parametrize("q", [2, 5, 6])
def test_no_stream_moves_for_a_refused_mask_or_a_failed_join(stream, q, monkeypatch):
    from sdim import _dem_chain_sampler
    model = vectors.mixed_model(q)
    if stream == "chain":
        monkeypatch.setattr(dem_module, "_CHAIN_STREAM", True)

    def started():
        sampler = _default(model, 4) if stream == "default" else model.compile_sampler(4)
        sampler.sample(11)
        return sampler

    want, sampler = started().sample(3000), started()
    with pytest.raises(ValueError):
        sampler.sample_sparse(700, postselect=[model.num_detectors])
    _equal(sampler.sample(3000), want)
    if stream == "events":
        return      # its joins have tests above

    def fail(*args):
        raise MemoryError

    calls = {"_join_sparse": [lambda s: s.sample_sparse(700)],
             "_join_fired": [lambda s: s.sample(700, True), lambda s: s.sample_sparse(700, True)]}
    for name, draws in calls.items():
        for draw in draws:
            sampler = started()
            with monkeypatch.context() as patch:
                for module in (dem_module, _dem_chain_sampler):
                    patch.setattr(module, name, fail)
                with pytest.raises(MemoryError):
                    draw(sampler)
            _equal(sampler.sample(3000), want)


_SEEDED = """
from sdim import dem
m = dem.DetectorErrorModel(2, 3, 0, [dem.ErrorMechanism(0.3, [{0: 1, 2: 1}]), dem.ErrorMechanism(0.2, [{1: 1}])])
print(type(m.compile_sampler(5)).__name__, m.sample(300, 5)[0].tobytes().hex(), m.compile_sampler(5).sample(300)[0].tobytes().hex())
"""


def test_the_switch_is_on_by_default_and_the_chain_goes_first():
    out = {}
    source = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    for events, chain in (("", ""), ("0", ""), ("0", "1"), ("", "1")):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([source] + [p for p in [env.get("PYTHONPATH")] if p])
        result = subprocess.run([sys.executable, "-P", "-c", switched(False if events else None, dem_chain=chain == "1") + _SEEDED], env=env, cwd=_ROOT, capture_output=True,
                                text=True, timeout=600)
        assert result.returncode == 0, result.stderr
        out[events + "/" + chain] = result.stdout.split()
    assert [out[k][0] for k in ("0/", "/", "/1")] == ["CompiledDemSampler", "EventDemSampler", "ChainDemSampler"]
    assert out["0/1"] == out["/1"]
    assert out["/"][1] != out["0/"][1] and all(rows[1] == rows[2] for rows in out.values())


@pytest.mark.parametrize("q", [2, 3, 65537])
@pytest.mark.parametrize("bit_packed", [False, True])
def test_a_program_draws_the_rows_of_the_sampler_of_its_model(q, bit_packed):
    if bit_packed and q > 2:
        pytest.skip("bits are for q = 2")
    program = Program(_circuit(q))
    model = DetectorErrorModel.from_circuit(_circuit(q))
    kind = {"dtype": np.uint32} if q > 2 else {"bit_packed": True} if bit_packed else {}
    for shots in (1, 700, 2500):
        np.random.seed(shots)
        seed = int(np.random.randint(0, 2 ** 64, dtype=np.uint64))
        want = model.compile_sampler(seed, dtype=kind.get("dtype", np.int64)).sample(shots, bit_packed=bit_packed)
        np.random.seed(shots)
        _equal(program.sample_detectors(shots, method="dem", **kind), want)
        for size in (1, 100, 256, 1000):
            if shots // size > 700:
                continue
            np.random.seed(shots)
            chunks = list(program.iter_detectors(shots, chunk_size=size, method="dem", **kind))
            _equal(tuple(np.concatenate(part) for part in zip(*chunks)), want)


def test_a_program_makes_its_model_again_when_the_switch_changes(monkeypatch):
    program = Program(_circuit(2))

    def rows():
        np.random.seed(4)
        return program.sample_detectors(900, method="dem")

    events = rows()
    kept = program._dem_cache
    _equal(rows(), events)
    assert program._dem_cache is kept
    monkeypatch.setattr(_streams, "EVENTS", False)
    default = rows()
    np.random.seed(4)
    _equal(Program(_circuit(2)).sample_detectors(900, method="dem"), default)
    assert not np.array_equal(default[0], events[0])
    monkeypatch.setattr(_streams, "EVENTS", True)
    _equal(rows(), events)


def test_a_program_whose_model_the_events_refuse_keeps_the_default_walk(monkeypatch):
    monkeypatch.setattr(events_module.ModelEvents, "of_model", classmethod(lambda cls, dem: None))
    np.random.seed(4)
    got = Program(_circuit(3)).sample_detectors(600, method="dem")
    monkeypatch.setattr(_streams, "EVENTS", False)
    np.random.seed(4)
    _equal(got, Program(_circuit(3)).sample_detectors(600, method="dem"))


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_threads_share_rows_that_own_their_arrays(q, tmp_path):
    # Calls of a few shots read the arrays while the first call of many shots makes the count tables. Every round has new
    # rows, whose tables are not made yet.
    if _backend._native() is None:
        pytest.skip("rows of the extension")
    listed = DetectorErrorModel(q, 59, 1, [ErrorMechanism(0.02, [{i % 60: 1 + i % (q - 1)}]) for i in range(4000)])
    path = tmp_path / "model.dem"
    listed.write_to_file(path)
    dem = DetectorErrorModel.read_from_file(path)
    assert type(dem.__dict__["mechanisms"]) is ModelStore
    dtype = np.uint8 if q < 256 else np.uint32
    end = 4 * 1024
    want = EventStream(dem, 9).rows(end)
    key = _backend._native().seed_stream_key(9)
    for round_ in range(12):
        rows = native_rows(dem, *key, DEM_STREAM)[3]
        gc.collect()
        start, wrong = threading.Barrier(4), []

        def work(number, rows=rows, start=start, wrong=wrong, round_=round_):
            rng = random.Random(100 * round_ + number)
            start.wait()
            for _ in range(30):
                n = rng.choice((1, 2, 7, 32, 33, 1024, 2000))
                first = rng.randrange(end - n)
                det, obs = np.empty((n, 59), dtype), np.empty((n, 1), dtype)
                rows.sample(first, 0, n, det, obs, 59, 1, False, 0, _backend.native_isa())
                if not np.array_equal(np.hstack((det, obs)), want[first:first + n]):
                    wrong.append((first, n))

        threads = [threading.Thread(target=work, args=(number,)) for number in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not wrong


def _read(tmp_path, dem):
    """The same model from a file, which holds arrays where the extension reads it."""
    path = tmp_path / "model.dem"
    dem.write_to_file(path)
    return DetectorErrorModel.read_from_file(path)


@pytest.mark.parametrize("q", [2, 3, 65537])
@pytest.mark.parametrize("mechanisms", ["none", "empty", "one without effect", "some probability 0"])
def test_models_with_little_or_nothing_to_draw(tmp_path, q, mechanisms):
    some = [ErrorMechanism(0.25, [{0: 1, 2: q - 1}])]
    listed = DetectorErrorModel(q, 3, 1, {
        "none": [], "empty": [ErrorMechanism(0.3, [{}]), ErrorMechanism(0.2, [{}, {}])],
        "one without effect": [ErrorMechanism(0.3, [{}])] + some, "some probability 0": [ErrorMechanism(0.0, [{1: 1}])] + some,
    }[mechanisms])
    dem = _read(tmp_path, listed)
    for shots in (1, 40, 2100):
        want = _expected(listed, 5, shots)
        _equal(dem.compile_sampler(5).sample(shots), want)
        _equal(dem.sample(shots, 5), want)
    assert want[0].any() == (mechanisms not in ("none", "empty"))


def test_a_store_that_the_native_call_gives_up_on(monkeypatch):
    # The call can stop after it has filled a part of its arrays. The rows then come from the plan in Python.
    dem = DetectorErrorModel.from_circuit(_circuit(3))
    want = _expected(dem, 5, 2100)
    asked = []
    monkeypatch.setattr("sdim._dem_event_sampler.native_rows", lambda *args: asked.append(args))
    _equal(dem.compile_sampler(5).sample(2100), want)
    assert len(asked) == (_backend._native() is not None)


@pytest.mark.parametrize("q", [2, 3, 65537, 2147483629])
def test_the_native_call_refuses_one_wrong_number(q):
    # At each place of the last mechanisms, of 1 to 8 entries. Some lie at the end of the arrays.
    if _backend._native() is None:
        pytest.skip("a call of the extension")
    sizes = np.tile(np.arange(1, 9, dtype=np.int64), 5)
    offset = np.concatenate(([0], np.cumsum(sizes)), dtype=np.int64)
    n, entries = len(sizes), offset[-1]
    columns = [np.full(n, 0.01), np.arange(n + 1, dtype=np.int64), offset, np.arange(entries, dtype=np.int64) % 60,
               np.ones(entries, dtype=np.int64)]
    call = _backend._native().event_rows_of_model
    shots, limits, stride, nprime = _row_rules(q, 60)
    rest = [shots, *limits, build._rate_words, build._slow_counts, stride, 1, 3, 0, nprime]
    assert call(tuple(columns), q, 60, *rest) is not None
    places = [(0, n - 1, 1.5), (0, n - 1, float("nan"))]
    for at in range(entries - 36, entries):
        places += [(3, at, value) for value in (60, -1, 1 << 31, 1 << 32, -(1 << 63), (1 << 32) + 3)]
    for column, at, value in places:
        bad = [c.copy() for c in columns]
        bad[column][at] = value
        assert call(tuple(bad), q, 60, *rest) is None


@pytest.mark.parametrize("q", [2, 3, 5, 65537, 2147483629])
def test_the_arrays_can_hold_any_integers(q):
    # The plan reads a coefficient modulo q, also one that has 1 or q - 1 in its low 32 bits only.
    rng = random.Random(q)
    values = [0, 1, -1, q - 1, q, q + 1, 1 << 32, (1 << 32) + 1, (1 << 32) + q - 1, -(1 << 32) + 1, (1 << 63) - 1, -(1 << 63)]
    mechanisms, arrays = [], ([], [0], [0], [], [])
    for _ in range(3000):
        generators = [{t: rng.choice(values if rng.random() < 0.2 else (1, q - 1)) for t in rng.sample(range(60), rng.randint(1, 4))}
                      for _ in range(rng.randint(1, 3))]
        mechanisms.append(ErrorMechanism(0.01, generators))
        arrays[0].append(0.01)
        for g in generators:
            arrays[3].extend(g)
            arrays[4].extend(g.values())
            arrays[2].append(len(arrays[3]))
        arrays[1].append(len(arrays[2]) - 1)
    columns = tuple(np.array(a, dtype=float if k == 0 else np.int64) for k, a in enumerate(arrays))
    listed = DetectorErrorModel(q, 57, 3, mechanisms)
    with _without_native():
        want = build_plan(listed)
    if _backend._native() is not None:
        _equal_plans(build._native_plan((*columns, None, []), q, 60, want.shots), want)


def _equal_plans(a, b):
    for name, x, y in zip(a._fields, a, b):
        assert np.array_equal(x, y), name


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3, 4, 65537])
@pytest.mark.parametrize("p, drawn_as", [(7.5, 1.0), (float("inf"), 1.0), (1.0000000000000002, 1.0),
                                         (-0.5, 0.0), (float("-inf"), 0.0), (-5e-324, 0.0)])
def test_probabilities_outside_the_range_keep_the_rows_of_the_default_walk(monkeypatch, p, drawn_as, q, native):
    """The walks draw a probability above 1 as 1 and one below 0 as 0, and so does the switch."""
    if not native:
        monkeypatch.setattr(_backend, "_native", lambda: None)
    for generators in ([{0: 1}], [{0: 1, 2: 1}, {1: 1}], []):
        def rows(probability, events, fast):
            monkeypatch.setattr(_streams, "EVENTS", events)
            dem = DetectorErrorModel(q, 2, 1, [ErrorMechanism(0.2, [{1: 1}]), ErrorMechanism(probability, generators),
                                               ErrorMechanism(0.3, [{1: 1, 2: 1}])])
            sampler = dem.compile_sampler(5, fast=fast)
            return [sampler.sample(300), sampler.sample(300), dem.sample(600, 5, fast=fast)]

        for fast in (False, True):
            want = rows(p, False, fast)
            for other in (rows(drawn_as, False, fast), rows(p, True, fast)):
                for a, b in zip(other, want, strict=True):
                    _equal(a, b)


def _wide(q, detectors, mechanisms, p, seed=1):
    """Mechanisms of one to three targets, many of them shared, so that values cancel, and one observable."""
    rng = random.Random(seed)
    near = min(detectors, 40)
    return DetectorErrorModel(q, detectors, 1, [
        ErrorMechanism(p, [{**{t: rng.randrange(1, q) for t in rng.sample(range(near if i % 2 else detectors), rng.randint(1, 3))},
                            **({detectors: 1} if i % 3 == 0 else {})}]) for i in range(mechanisms)])


SPARSE_MODELS = {
    "mixed": vectors.mixed_model,
    "circuit": lambda q: DetectorErrorModel.from_circuit(_circuit(q)),
    "narrow": lambda q: _wide(q, 7, 30, 0.02),
    # More than 64 * 64 * 8 columns, so that reading a row back skips summaries, and tiles of a few shots.
    "wide": lambda q: _wide(q, 70_000, 60, 0.05),
    "one": lambda q: DetectorErrorModel(q, 40_000, 0, [ErrorMechanism(0.01, [{39_999: q - 1}])]),
    "empty": lambda q: DetectorErrorModel(q, 5, 2, []),
}


def _sparse_equal(sparse, det):
    rows, cols = np.nonzero(det)
    assert sparse.offsets.dtype == sparse.detector_index.dtype == np.int64 and sparse.value.dtype == det.dtype
    assert np.array_equal(np.diff(sparse.offsets), np.bincount(rows, minlength=len(det))) and sparse.offsets[0] == 0
    assert np.array_equal(sparse.detector_index, cols) and np.array_equal(sparse.value, det[rows, cols])


@pytest.mark.parametrize("name", SPARSE_MODELS)
@pytest.mark.parametrize("q", [2, 3, 5, 7, 257, 65537, 2147483629])
def test_native_sparse_rows_are_those_of_sample(q, name):
    if _backend._native() is None:
        pytest.skip("the ways of the extension")
    dem = SPARSE_MODELS[name](q)
    calls = [1, 1, 3, 0, 20, 700, 1, 1024, 5, 300] if dem.num_detectors < 10_000 else [1, 2, 0, 9, 40, 1]
    dtype = np.uint8 if q < 256 else np.uint16 if q < 65536 else np.int64
    want = dem.sample(sum(calls), 11, dtype)
    for isa in _backend.native_supported_isas():
        for way in (0, 1, 2):
            events = dem.compile_sampler(11, dtype)._events
            events._isa = isa
            at = 0
            for n in calls:
                sparse, obs = events.sparse(n, np.dtype(dtype), way)
                _sparse_equal(sparse, want[0][at:at + n])
                assert obs.dtype == dtype and np.array_equal(obs, want[1][at:at + n])
                at += n


@pytest.mark.parametrize("q", [2, 3, 65537])
@pytest.mark.parametrize("name", ["mixed", "wide"])
def test_sparse_and_dense_calls_take_turns(q, name):
    dem = SPARSE_MODELS[name](q)
    total = 5000 if name == "mixed" else 300
    want, rng = dem.sample(total, 3), random.Random(2)
    for native in (True, False):
        with contextlib.nullcontext() if native else _without_native():
            sampler, at = dem.compile_sampler(3), 0
            while at < total:
                n = min(total - at, rng.choice((1, 2, 31, 200, 1500)))
                if rng.random() < 0.6:
                    sparse, obs = sampler.sample_sparse(n)
                    _sparse_equal(sparse, want[0][at:at + n])
                else:
                    det, obs = sampler.sample(n)
                    assert np.array_equal(det, want[0][at:at + n])
                assert np.array_equal(obs, want[1][at:at + n])
                at += n


@pytest.mark.parametrize("q", [2, 3])
def test_threads_do_not_change_sparse_rows(q, monkeypatch):
    from sdim import _dem_event_sampler, _poisson_kernel
    dem = vectors.mixed_model(q)
    want = dem.sample(9000, 6)
    monkeypatch.setattr(_dem_event_sampler, "_SPARSE_THREAD_NS", 1)
    for threads in (1, 2, 5):
        monkeypatch.setattr(_poisson_kernel, "thread_count", lambda threads=threads: threads)
        sampler, at = dem.compile_sampler(6), 0
        for n in (1, 4000, 4999):
            sparse, obs = sampler.sample_sparse(n)
            _sparse_equal(sparse, want[0][at:at + n])
            assert np.array_equal(obs, want[1][at:at + n])
            at += n


def test_sparse_rows_need_no_dense_ones(monkeypatch):
    if _backend._native() is None:
        pytest.skip("without the extension sparse rows come from dense pieces")
    from sdim import _dem_event_sampler
    dem = DetectorErrorModel(3, 1 << 20, 0, [ErrorMechanism(1e-3, [{5: 1, 1 << 19: 2}])])
    for name in ("sample", "fill", "packed", "tiles"):
        monkeypatch.setattr(_dem_event_sampler._EventRows, name, None)
    sparse, _ = dem.compile_sampler(1).sample_sparse(20_000)
    assert 0 < sparse.offsets[-1] < 200 and set(sparse.detector_index.tolist()) == {5, 1 << 19}


def test_a_sparse_call_that_raises_leaves_the_stream():
    if _backend._native() is None:
        pytest.skip("the checks of the extension")
    dem = vectors.mixed_model(3)
    events = dem.compile_sampler(6)._events
    events.sparse(10, np.dtype(np.int64))
    for shots, dtype, way in ((5, np.int64, 3), (MAX_PAIRS * 1024, np.int64, 0), (5, "S3", 0)):
        with pytest.raises(ValueError):
            events.sparse(shots, np.dtype(dtype), way)
        assert events._next == 10


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3, 5, 7, 257, 65537, 2147483629])
def test_a_call_with_lists_has_the_rows_of_the_call_without(q, native):
    """For every kind of output and calls in a row, and the lists always give the rows through `apply_fired`."""
    if native and _backend._native() is None:
        pytest.skip("needs the compiled extension")
    dense = [ErrorMechanism(0.02, [{int(k): 1 + (i * k) % (q - 1) for k in range(40) if (k * 7 + i) % 4}, {i: 1}])
             for i in range(12)]
    models = vectors.mixed_model(q), DetectorErrorModel(q, 38, 2, dense)
    kinds = [lambda s, n, *a: s.sample(n, *a), lambda s, n, *a: s.sample_sparse(n, *a),
             lambda s, n, *a: s.sample(n, *a, postselect=[1]), lambda s, n, *a: s.sample_sparse(n, *a, postselect=[1])]
    if q == 2:
        kinds.append(lambda s, n, *a: s.sample(n, *a, bit_packed=True))
    with contextlib.nullcontext() if native else _without_native():
        for dem in models:
            for kind in kinds:
                for dtype in ("auto", np.int64):
                    plain, listed, mixed = (dem.compile_sampler(3, dtype) for _ in range(3))
                    for i, n in enumerate((1, 5, 300, 1024, 2100, 1)):
                        want = kind(plain, n)
                        got = kind(listed, n, True)
                        _equal(got[:2] + got[3:], want)
                        _equal((kind(mixed, n, True) if i % 2 else kind(mixed, n))[:2], want[:2])
                        if kind is kinds[0]:
                            _equal(plain.apply_fired(got[2]), got[:2])


@pytest.mark.parametrize("q", ["3", "2", 3.0, np.int64(3), Fraction(5)], ids=repr)
def test_a_dimension_that_is_no_int_has_the_rows_of_the_number(q):
    gens = [(0.2, [{0: 1, 1: 1}]), (0.1, [{1: 1}, {2: 1}])]
    made = [DetectorErrorModel(d, 2, 1, [ErrorMechanism(p, [dict(g) for g in gs]) for p, gs in gens]) for d in (q, int(q))]
    _equal(*(dem.sample(700, 3) for dem in made))
    samplers = [dem.compile_sampler(3) for dem in made]
    assert type(samplers[0]) is type(samplers[1]) is EventDemSampler
    _equal(*(s.sample(700) for s in samplers))
    _equal(*(s.sample(70, True) for s in samplers))


@pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")
@pytest.mark.parametrize("q", (2, 3))
def test_the_first_shot_of_a_model_imports_no_kernels(q):
    """The plan in Python and the numba kernels are only for models that the native builder leaves out."""
    code = f"""
import sys
from sdim import Circuit
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim
c = from_stim("X_ERROR(0.1) 0\\nDEPOLARIZE1(0.01) 0 1\\nM 0 1\\nDETECTOR rec[-1]\\nDETECTOR rec[-2]\\n", {q})
import numpy as np
model = DetectorErrorModel.from_circuit(c)
sampler = model.compile_sampler(1)
det, obs = sampler.sample(5)
assert det.shape == (5, 2)
rest = sampler.sample(2050)
found = [m for m in ("_poisson_build", "_poisson_draw", "_poisson_tables", "_poisson_tiles") if "sdim." + m in sys.modules]
assert not found, found

# Every fallback must load before taking the stream lock. Even when
# that import fails, a retry must start on the very same shot.
stream = sampler._events
class Watch:
    def find_spec(self, fullname, path, target=None):
        if fullname == "sdim._poisson_tiles":
            assert not stream._lock._is_owned()
            raise ModuleNotFoundError(fullname, name=fullname)
watch = Watch()
sys.meta_path.insert(0, watch)
other = np.dtype(np.int64).newbyteorder()
try:
    for call in (lambda: stream.rows(3), lambda: stream.sample(3, other), lambda: stream.sample_fired(3, None, other)):
        try:
            call()
        except ModuleNotFoundError as error:
            assert error.name == "sdim._poisson_tiles"
        else:
            raise AssertionError("the tile methods were already loaded")
        assert stream._next == 2055
finally:
    sys.meta_path.remove(watch)
tail = np.concatenate(stream.sample(3, other), axis=1)
assert "sdim._poisson_tiles" in sys.modules
expected = model.sample(2058, seed=1)
for first, more, all_rows in zip((det, obs), rest, expected, strict=True):
    np.testing.assert_array_equal(np.concatenate((first, more)), all_rows[:2055])
np.testing.assert_array_equal(tail, np.concatenate(expected, axis=1)[2055:])
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("q", [3, 6, 257, 65536, 65537, 2147483646, 2147483647])
def test_split_residue_rows_at_copy_boundaries(q):
    if _backend._native() is None:
        pytest.skip("needs the native sampler")
    dtype = np.dtype(np.min_scalar_type(q - 1))
    unit = dtype.itemsize
    isa = _backend.native_isa()
    for width in (1, 2, 4, 8, 16, 32, 128):
        if width < unit:
            continue
        for det in range(width // unit - 1, width // unit + 2):
            obs = width // unit
            dem = DetectorErrorModel(q, det, obs, [ErrorMechanism(.6, [{i: 1 if i % 2 == 0 else q - 1
                                                                        for i in range(det + obs)}])])
            rows = native_rows(dem, *_backend._native().seed_stream_key(53), DEM_STREAM)[3]
            expected = EventStream(dem, 53, plan=build_plan(dem)).sample(37, np.int64)
            guard = np.iinfo(dtype).max
            out = [np.full((39, k), guard, dtype=dtype) for k in (det, obs)]
            rows.sample(0, 0, 37, out[0][1:-1], out[1][1:-1], det, obs, False, _backend.WRITE_ALL, isa)
            for got, want in zip(out, expected):
                assert np.all(got[[0, -1]] == guard)
                np.testing.assert_array_equal(got[1:-1], want)
