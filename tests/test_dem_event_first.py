"""The first rows of a sampler, which `sdim._dem_event_first` draws without the rest of the event sampler."""

import subprocess
import sys
import threading

import numpy as np
import pytest

from sdim import _backend, _dem_event_first
from sdim._dem_event_sampler import EventDemSampler, _EventRows, _Rest
from sdim.dem import DetectorErrorModel, ErrorMechanism

native_only = pytest.mark.skipif(_backend._native() is None, reason="the small module is for the extension")


def _model(q, detectors=20):
    return DetectorErrorModel(q, detectors, 2, [ErrorMechanism(0.02 + i / 1000, [{i: 1, i + 1: q - 1}])
                                                for i in range(detectors + 1)])


def _equal(got, want):
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("dtype", ["auto", np.int64])
@pytest.mark.parametrize("q", [2, 3, 6, 257, 65537])
def test_rows_are_those_of_the_whole_stream(q, dtype):
    dem = _model(q)
    want = _EventRows(dem, 5).sample(9000, dem.compile_sampler(5, dtype=dtype).dtype)
    for calls in ((9000,), (1, 8999), (1000, 1000, 7000), (3000, 1, 5999)):
        sampler = dem.compile_sampler(5, dtype=dtype)
        parts = [sampler.sample(n) for n in calls]
        _equal([np.concatenate(p) for p in zip(*parts)], want)
    if q == 2:
        sampler = dem.compile_sampler(5, dtype=dtype)
        parts = [sampler.sample(n, bit_packed=True) for n in (1500, 7500)]
        packed = [np.packbits(w.astype(np.uint8), axis=1, bitorder="little") for w in want]
        _equal([np.concatenate(p) for p in zip(*parts)], packed)


@native_only
def test_the_stream_changes_its_class_and_not_its_place():
    dem = _model(3)
    want = _EventRows(dem, 5).sample(3000, np.dtype(np.uint8))
    sampler = dem.compile_sampler(5, dtype="auto")
    assert type(sampler) is EventDemSampler and type(sampler._events) is _dem_event_first.FirstRows
    first = sampler.sample(1100)
    assert type(sampler._events) is _dem_event_first.FirstRows
    assert sampler._events.plan.dimension == 3
    assert type(sampler._events) is _EventRows
    rest = sampler.sample(1900, return_fired=True)[:2]
    _equal([np.concatenate(p) for p in zip(first, rest)], want)


@native_only
def test_a_call_worth_threads_goes_to_the_other_module(monkeypatch):
    dem = _model(2)
    want = dem.compile_sampler(5).sample(5000)
    monkeypatch.setattr("sdim._poisson_plan.SERIAL_NS", 0)
    sampler = dem.compile_sampler(5)
    _equal(sampler.sample(5000), want)
    assert type(sampler._events) is _EventRows


def test_every_later_method_is_in_place():
    later = {name for name in vars(_Rest) if not name.startswith("__")}
    assert not any(isinstance(vars(EventDemSampler)[name], _dem_event_first._Later) for name in later)
    assert not any(isinstance(value, _dem_event_first._Later) for value in vars(EventDemSampler).values())


@native_only
@pytest.mark.parametrize("call", ["s.sample(3, return_fired=True)", "s.sample(3, postselect=[0])", "s.sample_sparse(3)",
                                  "s.fault_count_distribution(1)", "s.sample_with_fault_count(1, 3)", "s.sample(0)",
                                  "next(iter(s.iter_sample(9, 3)))"])
def test_a_new_process_loads_the_rest_on_demand(call):
    code = f"""
import sys
from sdim.dem import DetectorErrorModel, ErrorMechanism
s = DetectorErrorModel(2, 2, 1, [ErrorMechanism(0.1, [{{0: 1, 1: 1}}])]).compile_sampler(5)
s.sample(1); s.sample(2000); s.sample(5, bit_packed=True)
assert "sdim._dem_event_sampler" not in sys.modules and "sdim._poisson_kernel" not in sys.modules
{call}
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@pytest.mark.parametrize("name", ["_dem_event_first", "_dem_event_sampler", "_poisson_rows", "_poisson_kernel"])
def test_each_module_can_be_imported_first(name):
    code = f"import sdim.{name}\nfrom sdim.dem import DetectorErrorModel as D\nD(3, 1, 0, []).compile_sampler(5).sample(2)"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_threads_share_a_new_sampler():
    dem = _model(2)
    want = dem.compile_sampler(5).sample(8 * 300)[0]
    for _ in range(10):
        sampler, rows, ready = dem.compile_sampler(5), [], threading.Barrier(8)

        def work(i, sampler=sampler, rows=rows, ready=ready):
            ready.wait()
            rows.append(sampler.sample(300, return_fired=i % 2 == 0)[0])

        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        blocks = {want[i:i + 300].tobytes() for i in range(0, 2400, 300)}
        assert {r.tobytes() for r in rows} == blocks and len(rows) == 8
