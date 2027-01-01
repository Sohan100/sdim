"""The first rows of a sampler, which `FirstRows` in `sdim._dem_event_sampler` draws without a plan."""

import subprocess
import sys
import threading

import numpy as np
import pytest

from sdim import _backend, _dem_event_sampler
from sdim._dem_event_sampler import EventDemSampler, _EventRows
from sdim._model_store import ModelStore
from sdim.dem import DetectorErrorModel, ErrorMechanism

native_only = pytest.mark.skipif(_backend._native() is None, reason="`FirstRows` is for the extension")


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
    assert type(sampler) is EventDemSampler and type(sampler._events) is _dem_event_sampler.FirstRows
    first = sampler.sample(1100)
    assert type(sampler._events) is _dem_event_sampler.FirstRows
    assert sampler._events.plan.dimension == 3
    assert type(sampler._events) is _EventRows
    rest = sampler.sample(1900, return_fired=True)[:2]
    _equal([np.concatenate(p) for p in zip(first, rest)], want)


@native_only
def test_a_call_worth_threads_goes_to_the_whole_stream(monkeypatch):
    dem = _model(2)
    want = dem.compile_sampler(5).sample(5000)
    monkeypatch.setattr("sdim._poisson_plan.SERIAL_NS", 0)
    sampler = dem.compile_sampler(5)
    _equal(sampler.sample(5000), want)
    assert type(sampler._events) is _EventRows


@native_only
def test_a_first_call_imports_nothing():
    # A thread that waits for an import can hang with a signal handler, so `import sdim.dem` brings all that these calls use.
    code = """
import sys
from sdim.dem import DetectorErrorModel, ErrorMechanism
before = set(sys.modules)
for call in (lambda s: s.sample(1), lambda s: s.sample(3_000_000), lambda s: s.sample(5, bit_packed=True), lambda s: s.sample(0),
             lambda s: s.sample_sparse(3), lambda s: next(iter(s.iter_sample(9, 3)))):
    call(DetectorErrorModel(2, 2, 1, [ErrorMechanism(0.1, [{0: 1, 1: 1}])]).compile_sampler(5))
new = {name for name in set(sys.modules) - before if name.startswith("sdim")}
assert not new, new
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@native_only
def test_an_error_model_brings_the_modules_of_the_first_calls():
    """A child that is forked while another thread loads a module can hang, so `import sdim.dem` leaves none of these for later."""
    code = """
import sys
import sdim.dem
for name in ("numpy.random", "sdim._form_shots", "sdim._frame_forward", "sdim._pauli_run", "sdim.tableau.tableau_runner"):
    assert name in sys.modules, name
from sdim import Circuit, Program
before = set(sys.modules)
c = Circuit(2, 3)
c.add_gate("N1", [0, 1], prob=0.2, noise_channel="d")
c.add_gate("M", [0, 1])
c.add_gate("DETECTOR", expr="rec[-1]")
model = sdim.dem.DetectorErrorModel.from_circuit(c)
for seed in (None, 5, 1 << 100, 1 << 300, [1, 2], range(20), sdim.dem.np.random.SeedSequence(3)):
    model.sample(3, seed=seed)
    model.compile_sampler(seed).sample(3)
Program(c)
new = {name for name in set(sys.modules) - before if name.startswith(("sdim", "numpy"))}
assert new <= {"sdim._poisson_build", "sdim._poisson_tables"}, new      # only for the plan of a few models
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@pytest.mark.parametrize("name", ["_dem_event_sampler", "_poisson_rows", "_poisson_kernel"])
def test_each_module_can_be_imported_first(name):
    code = f"import sdim.{name}\nfrom sdim.dem import DetectorErrorModel as D\nD(3, 1, 0, []).compile_sampler(5).sample(2)"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@pytest.mark.parametrize("call", ["s.sample(20000)", "s.sample_into(np.empty((2000, 200), np.int64), np.empty((2000, 2), np.int64))",
                                  "s.sample_sparse(2000)"])
def test_threads_share_a_new_sampler_in_a_new_process(call):
    code = f"""
import threading
import numpy as np
from sdim.dem import DetectorErrorModel, ErrorMechanism
s = DetectorErrorModel(2, 200, 2, [ErrorMechanism(0.05, [{{i: 1}}]) for i in range(200)]).compile_sampler(5)
ready, done = threading.Barrier(4), []

def work(i):
    ready.wait()
    s.sample(2000) if i else {call}
    done.append(i)

threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
[t.start() for t in threads]
[t.join() for t in threads]
assert sorted(done) == [0, 1, 2, 3]
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@pytest.mark.parametrize("change", ["fill", "sample_small"])
def test_a_stream_that_gets_its_other_class_before_its_lock(monkeypatch, change):
    dem = _model(2)
    want = dem.compile_sampler(5).sample(5000)
    sampler = dem.compile_sampler(5)
    draw = sampler._events.sample       # as `EventDemSampler.sample` takes it before it waits for its lock
    assert callable(getattr(sampler._events, change)) and sampler._events.plan is not None
    _equal(draw(5000), want)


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


EDITS = {
    "clear": lambda mechanisms: mechanisms.clear(),
    "reverse": lambda mechanisms: mechanisms.reverse(),
    "replace": lambda mechanisms: mechanisms.__setitem__(0, ErrorMechanism(0.7, [{3: 1}])),
    "inside": lambda mechanisms: mechanisms[0].generators[0].update({5: 1}),
    "merge": None,      # `merge_lines`, which puts another store in the model
}


@native_only
@pytest.mark.parametrize("edit", EDITS)
@pytest.mark.parametrize("q", [2, 3, 4, 6, 9, 257])
def test_a_list_read_and_edited_during_the_call(tmp_path, monkeypatch, q, edit):
    # A signal handler or another thread can read `mechanisms` at any step, which puts a list in place of the store.
    model = _model(q, 9)
    model.mechanisms.append(ErrorMechanism(0.1, [{0: 1, 1: q - 1}]))        # for `merge_lines`
    model.write_to_file(tmp_path / "model.dem")

    def load():
        return DetectorErrorModel.read_from_file(tmp_path / "model.dem", check_dimension_prime=False)

    def drawn(sampler):
        det, obs, fired = sampler.sample(700, return_fired=True)
        _equal(sampler.apply_fired(fired), (det, obs))
        return [a.tobytes() for a in (det, obs, *fired)]

    want = drawn(load().compile_sampler(5))
    steps = [(_dem_event_sampler, name) for name in ("_native_key", "native_rows", "native_stream")] + [(EventDemSampler, "_set")]
    for owner, name in steps:
        for before in (True, False):
            for at_once in (True, False):
                dem, original, seen = load(), getattr(owner, name), []

                def step(*args, dem=dem, original=original, seen=seen, before=before, at_once=at_once):
                    made = None if before else original(*args)
                    if edit == "merge":
                        dem.merge_lines()
                    seen.append(dem.mechanisms)
                    if at_once and edit != "merge":
                        EDITS[edit](seen[0])
                    return original(*args) if before else made

                assert type(vars(dem)["mechanisms"]) is ModelStore
                with monkeypatch.context() as patch:
                    patch.setattr(owner, name, step)
                    sampler = dem.compile_sampler(5)
                if not at_once and edit != "merge":
                    EDITS[edit](seen[0])
                assert len(seen) == 1 and dem.mechanisms is seen[0]
                # The model is read once, before all of these steps.
                assert drawn(sampler) == want, (name, before, at_once)


@native_only
def test_a_stream_that_gets_its_other_class_during_a_call(monkeypatch):
    # Another thread can ask the stream for a later method while this one is in a call that needs all of them.
    dem = _model(2)
    want = dem.compile_sampler(5).sample(5000)
    sampler = dem.compile_sampler(5)
    original, seen = _dem_event_sampler.FirstRows.sample_alone, []

    def alone(stream, *args):
        assert original(stream, *args) is None
        assert callable(stream.fill) and type(stream) is _EventRows
        seen.append(args)

    monkeypatch.setattr("sdim._poisson_plan.SERIAL_NS", 0)
    monkeypatch.setattr(_dem_event_sampler.FirstRows, "sample_alone", alone)
    _equal(sampler.sample(5000), want)
    assert len(seen) == 1
