"""The first rows of a sampler, which `sdim._dem_event_first` draws without the rest of the event sampler."""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from sdim import _backend, _dem_event_first
from sdim._dem_event_sampler import EventDemSampler, _EventRows, _Rest
from sdim._model_store import ModelStore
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
    assert _dem_event_first._rest()._WHOLE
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


@pytest.mark.parametrize("call", ["s.sample(20000)", "s.sample_into(np.empty((2000, 200), int), np.empty((2000, 2), int))",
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


@native_only
@pytest.mark.parametrize("module", ["_dem_event_sampler", "_poisson_kernel"])
def test_a_handler_draws_while_the_other_module_is_loading(module):
    # A signal handler can run in the middle of the import, and other samplers have to work in it.
    code = f"""
import sys
import numpy as np
from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel, ErrorMechanism
circuit = Circuit(1, 2)
circuit.add_gate("N1", 0, prob=0.3)
circuit.add_gate("M", 0)
circuit.add_gate("DETECTOR", [-1])
new = lambda: DetectorErrorModel(2, 200, 2, [ErrorMechanism(0.05, [{{i: 1}}]) for i in range(200)]).compile_sampler(5)
calls = [lambda s: s.sample_sparse(5)[1], lambda s: s.sample(30000)[0], lambda s: s.sample(5, postselect=[0])[0],
         lambda s: DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.3, [{{0: 1}}])]).sample(50, seed=5)[0],
         lambda s: Program(circuit).sample_detectors(50, method="dem")[0].shape,
         lambda s: s.sample(5, return_fired=True)[0]]
main, made, got = new(), [new() for _ in calls], []

class Handler:
    def find_spec(self, name, path=None, target=None):
        if name == "sdim.{module}" and not got:
            got.append(None)
            got.extend(call(s) for call, s in zip(calls, made))

sys.meta_path.insert(0, Handler())
got.append(main.sample(5, return_fired=True)[0])
assert len(got) == 8
for call, a in zip(calls + calls[-1:], got[1:]):
    assert np.array_equal(a, call(new()))
for s in made + [main]:
    s.sample(2000)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


_LOADING_CODE = """
import os, signal, sys, threading, time, warnings
import numpy as np
from sdim import _dem_event_first
from sdim.dem import DetectorErrorModel, ErrorMechanism
warnings.simplefilter("ignore")
dem = DetectorErrorModel(2, 200, 2, [ErrorMechanism(0.05, [{i: 1}]) for i in range(200)])
main, other = dem.compile_sampler(5), dem.compile_sampler(6)
seen = []

class Loading:
    def find_spec(self, name, path=None, target=None):
        if name == "sdim.MODULE" and not seen:
            seen.append(name)
            assert _dem_event_first._whole is None
            during()

sys.meta_path.insert(0, Loading())
"""


@native_only
@pytest.mark.parametrize("module", ["_dem_event_sampler", "_poisson_kernel"])
def test_a_thread_waits_for_a_module_that_another_one_is_loading(module):
    code = _LOADING_CODE.replace("MODULE", module) + """
def during():
    def work():
        got.append(other.sample_sparse(50)[1])
        assert hasattr(_dem_event_first._whole, "_WHOLE")
    threads.append(threading.Thread(target=work))
    threads[0].start()
    time.sleep(0.2)
    assert not got

got, threads = [], []
main.sample_sparse(5)
threads[0].join()
assert np.array_equal(got[0], dem.compile_sampler(6).sample_sparse(50)[1])
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@native_only
@pytest.mark.parametrize("module", ["_dem_event_sampler", "_poisson_kernel"])
def test_a_handler_shares_a_sampler_with_a_thread_that_needs_the_module(module):
    # The thread must not hold the lock of the sampler while it waits for the import.
    code = _LOADING_CODE.replace("MODULE", module) + """
def during():
    threads.append(threading.Thread(target=lambda: got.append(other.sample(20000)[0])))
    threads[0].start()
    time.sleep(0.2)
    got.append(other.sample(5)[0])

got, threads = [], []
main.sample_sparse(5)
threads[0].join()
assert np.array_equal(np.concatenate(got), dem.compile_sampler(6).sample(20005)[0])
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@native_only
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("module", ["_dem_event_sampler", "_poisson_kernel"])
@pytest.mark.parametrize("same_thread", [False, True])
def test_a_child_that_is_forked_while_the_module_is_loading(module, same_thread):
    code = _LOADING_CODE.replace("MODULE", module) + f"""
def fork():
    pid = os.fork()
    if not pid:
        signal.alarm(60)        # ends a child that waits forever
        right = np.array_equal(other.sample_sparse(50)[1], want)
        os._exit(0 if right else 3)
    assert os.waitpid(pid, 0)[1] == 0

def during():
    if {same_thread}:
        fork()
    else:
        begun.set()
        time.sleep(0.3)

want = other.sample(50)[1]
other = dem.compile_sampler(6)
begun = threading.Event()
thread = threading.Thread(target=lambda: main.sample_sparse(5))
if {same_thread}:
    main.sample_sparse(5)
else:
    thread.start()
    assert begun.wait(60)
    fork()
    thread.join()
assert seen
other.sample_sparse(5)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@native_only
def test_a_handler_shares_a_sampler_with_a_thread_while_the_class_is_filled():
    # A thread that finds a method of the other module in the class takes the lock of its sampler, and then needs the module.
    code = """
import sys, threading
import numpy as np
from sdim import _dem_event_first
from sdim.dem import DetectorErrorModel, ErrorMechanism
dem = DetectorErrorModel(2, 200, 2, [ErrorMechanism(0.05, [{i: 1}]) for i in range(200)])
main, others, threads = dem.compile_sampler(5), [dem.compile_sampler(6) for _ in range(300)], []

def trace(frame, event, arg):
    if frame.f_code is not _dem_event_first._load.__code__:
        return None
    if event == "line" and "module" in frame.f_locals and len(threads) < len(others):
        sys.settrace(None)
        other = others[len(threads)]
        threads.append(threading.Thread(target=other.sample_sparse, args=(50,)))
        threads[-1].start()
        threads[-1].join(0.1)
        other.sample(5)
        sys.settrace(trace)
    return trace

sys.settrace(trace)
main.sample_sparse(5)
sys.settrace(None)
for thread in threads:
    thread.join()
assert len(threads) > 20
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@native_only
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("first", ["sdim.dem", "sdim.circuit"])
def test_a_child_whose_fork_waited_for_the_module_can_use_a_program(first):
    # Another thread begins a call of the program while the fork waits.
    code = f"import {first}" + _LOADING_CODE.replace("MODULE", "_poisson_kernel") + """
from sdim import Circuit, Program

def during():
    begun.set()
    time.sleep(0.3)
    threads[1].start()
    assert held.wait(60)

def test():
    # Not a global: the fork has to find the lock in the frame of the call.
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    program = Program(circuit)
    program.simulate(shots=2)

    def trace(frame, event, arg):
        if program._lock._is_owned() and "self" in frame.f_locals and not held.is_set():
            held.set()
            time.sleep(1)
        return trace

    def call():
        sys.settrace(trace)
        program.simulate(shots=2)

    threads.extend([threading.Thread(target=main.sample_sparse, args=(5,)), threading.Thread(target=call)])
    threads[0].start()
    assert begun.wait(60)
    pid = os.fork()
    if not pid:
        signal.alarm(20)        # ends a child that waits forever
        program.simulate(shots=2)
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
    for thread in threads:
        thread.join()

begun, held, threads = threading.Event(), threading.Event(), []
test()
"""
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
    steps = [(_dem_event_first, name) for name in ("_native_key", "native_rows", "native_stream")] + [(EventDemSampler, "_set")]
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
    # Another thread can ask the stream for a later method while this one is in a call that needs the other module.
    dem = _model(2)
    want = dem.compile_sampler(5).sample(5000)
    sampler = dem.compile_sampler(5)
    original, seen = _dem_event_first.FirstRows.sample_alone, []

    def alone(stream, *args):
        assert original(stream, *args) is None
        assert callable(stream.fill) and type(stream) is _EventRows
        seen.append(args)

    monkeypatch.setattr("sdim._poisson_plan.SERIAL_NS", 0)
    monkeypatch.setattr(_dem_event_first.FirstRows, "sample_alone", alone)
    _equal(sampler.sample(5000), want)
    assert len(seen) == 1
