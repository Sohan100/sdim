"""The pause of the garbage collector while sdim builds models: threads that overlap, and forks."""

import ast
import gc
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

import pytest

import sdim._gc
from sdim._gc import _gc_paused, while_paused


# What still uses the old form, which Ctrl+C can leave with the collector off. The numbers only go down.
OLD_FORM = {"sdim/dem.py": 10, "sdim/program.py": 3, "shepherd/src/shepherd/noise_model.py": 1}      # shepherd: for sdim 2.0


def test_no_new_caller_uses_the_old_form():
    root = Path(__file__).resolve().parents[1]
    found = {}
    for package in (root / "sdim", root / "shepherd" / "src"):
        for path in package.rglob("*.py"):
            if path != root / "sdim" / "_gc.py" and (uses := _uses_of_the_old_form(path.read_bytes())) is not None:
                found[path.relative_to(root).as_posix()] = uses
    assert found == OLD_FORM, "use while_paused of sdim/_gc.py, and take what no longer uses _gc_paused off the list"


def _uses_of_the_old_form(source):
    """How often a module calls `_gc_paused`, also under another name. None if it does not name it at all."""
    names, tree = {"_gc_paused"}, list(ast.walk(ast.parse(source)))
    named = False
    for node in tree:
        if isinstance(node, ast.alias) and node.name == "_gc_paused":
            names.add(node.asname or node.name)
            named = True
        named |= "_gc_paused" in (getattr(node, "id", ""), getattr(node, "attr", ""), getattr(node, "value", ""))
    calls = [node.func for node in tree if isinstance(node, ast.Call)]
    return sum(getattr(call, "id", getattr(call, "attr", "")) in names for call in calls) if named else None


def test_the_old_form_is_seen_under_any_name():
    for source, uses in (("from ._gc import while_paused\nwhile_paused(int)", None),
                         ("from ._gc import _gc_paused\nwith _gc_paused():\n    pass", 1),
                         ("from ._gc import _gc_paused as _pause\nwith _pause():\n    pass", 1),
                         ("from . import _gc\nwith _gc._gc_paused():\n    pass", 1),
                         ("from . import _gc\npause = _gc._gc_paused", 0),
                         ("from . import _gc\npause = getattr(_gc, '_gc_paused')", 0)):
        assert _uses_of_the_old_form(source) == uses, source


@pytest.fixture(params=[True, False])
def collector(request):
    """The collector switched on or off for the test, and as it was before afterwards."""
    original = gc.isenabled()
    (gc.enable if request.param else gc.disable)()
    yield request.param
    (gc.enable if original else gc.disable)()


def test_every_module_uses_one_pause():
    import sdim.dem
    import sdim.program
    assert sdim.program._gc_paused is sdim.dem._gc_paused is _gc_paused


def test_a_pause_restores_the_collector_also_nested_and_after_an_error(collector):
    with _gc_paused():
        assert not gc.isenabled()
        with _gc_paused():
            assert not gc.isenabled()
        assert not gc.isenabled()
    assert gc.isenabled() is collector
    with pytest.raises(KeyError):
        with _gc_paused():
            raise KeyError
    assert gc.isenabled() is collector


def test_work_in_a_pause_runs_once_with_the_collector_off(collector):
    def work(*args):
        assert not gc.isenabled()
        return args

    assert while_paused(work, 1, None) == (1, None)
    assert gc.isenabled() is collector
    assert while_paused(while_paused, work) == () and gc.isenabled() is collector
    with pytest.raises(ZeroDivisionError):
        while_paused(divmod, 1, 0)
    with pytest.raises(TypeError):
        while_paused(None)
    assert gc.isenabled() is collector and not sdim._gc._paused


# Ctrl+C before each instruction of a pause in turn. As with a real one, Python runs the handler where it next looks for
# signals, so the tool that sends it has to be written in C. `with` is the old form, for the test of this test.
STOP_AT_EACH_INSTRUCTION = """
import ctypes, gc, operator, signal, sys
import sdim._gc, sdim._locks
form, kind = sys.argv[1:]

def work(deep):
    if deep:
        return paused(deep - 1)
    if kind == "raising":
        raise KeyError
    return 1

if form == "with":
    pause = sdim._gc._gc_paused
    def paused(deep):
        with pause():
            return work(deep)
    used = [pause.__enter__, pause._off, pause._on, pause.__exit__, sdim._locks.under_lock, paused, work]
else:
    def paused(deep):
        return sdim._gc.while_paused(work, deep)
    used = [sdim._gc.while_paused, paused, work]

watch, event = sys.monitoring, sys.monitoring.events.INSTRUCTION
COUNT, STOP = 3, 4
send = ctypes.PYFUNCTYPE(None, ctypes.py_object, ctypes.py_object)(("PyErr_SetInterrupt", ctypes.pythonapi))
nothing = operator.is_          # any function in C, since an event without a callback goes away
for tool in (COUNT, STOP):
    watch.use_tool_id(tool, "stops")
    watch.register_callback(tool, event, nothing)
    for function in used:
        watch.set_local_events(tool, function.__code__, event)

def count(code, offset):
    global seen
    seen += 1
    if seen == at:
        watch.register_callback(STOP, event, send)      # comes next, for the same instruction
        watch.register_callback(COUNT, event, nothing)

def handler(*_):
    watch.register_callback(STOP, event, nothing)
    raise KeyboardInterrupt

signal.signal(signal.SIGINT, handler)
stops, off = 0, []
for at in range(1, 1000):
    seen, came = 0, False
    watch.register_callback(COUNT, event, count)
    watch.restart_events()
    try:
        try:
            paused(1 if kind == "nested" else 0)
        except KeyError:
            pass
        for _ in range(3):
            pass
    except KeyboardInterrupt:
        came = True
    if not came:                # past the last instruction, or at it
        assert seen in (at, at - 1), (seen, at)
        break
    stops += 1
    if not gc.isenabled():
        off.append(at)
    assert not sdim._gc._paused and not sdim._gc._lock._is_owned()
    gc.enable()
    sdim._gc._paused_by = None
print(stops, len(off))
"""


@pytest.mark.skipif(sys.implementation.name != "cpython" or sys.version_info < (3, 12), reason="needs sys.monitoring")
@pytest.mark.parametrize("kind", ["plain", "nested", "raising"])
def test_an_interrupt_at_any_instruction_leaves_the_collector_on(kind):
    pytest.importorskip("ctypes")
    for form in ("call", "with"):
        run = subprocess.run([sys.executable, "-P", "-c", STOP_AT_EACH_INSTRUCTION, form, kind], capture_output=True, text=True,
                             timeout=120)
        assert run.returncode == 0, run.stderr
        stops, off = map(int, run.stdout.split())
        assert stops > 40
        if form == "call":
            assert off == 0
        elif sys.version_info[:2] in ((3, 12), (3, 13), (3, 14)):
            assert off > 0      # so the stops reach the gap of the old form


STORM = """
import gc, random, signal, sys, threading, time
from sdim import _gc
from sdim._gc import while_paused

class Hit(BaseException):
    pass

def handler(*_):
    raise Hit

def busy():
    while not done:
        while_paused(int)
        time.sleep(0)

done = False
others = [threading.Thread(target=busy) for _ in range(int(sys.argv[1]))]
for other in others:
    other.start()
sys.setswitchinterval(1e-6)
signal.signal(signal.SIGALRM, handler)
hits, until = 0, time.monotonic() + 3
while time.monotonic() < until:
    try:
        signal.setitimer(signal.ITIMER_REAL, random.uniform(5e-6, 3e-5))
        for _ in range(1000):       # not for ever: Python drops what a handler raises inside some callbacks
            while_paused(while_paused, int)
    except Hit:
        hits += 1
    if not others:
        assert gc.isenabled() and not _gc._paused, f"off after {hits} interrupts"
done = True
for other in others:
    other.join()
assert gc.isenabled() and not _gc._paused, "off at the end"
assert hits > 100, hits
"""


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
@pytest.mark.parametrize("others", [0, 3])
def test_interrupts_at_random_times_leave_the_collector_on(others):
    run = subprocess.run([sys.executable, "-P", "-c", STORM, str(others)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr


def test_threads_that_pause_at_the_same_time_leave_the_collector_on(collector):
    def pauses():
        start.wait()
        for _ in range(200):
            while_paused(int)
            with _gc_paused():
                pass

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(40):
            start = threading.Barrier(4)
            threads = [threading.Thread(target=pauses) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert gc.isenabled() is collector and not sdim._gc._paused
    finally:
        sys.setswitchinterval(interval)


WITHOUT_MEMORY = """
import gc, _testcapi
from sdim import _gc
from sdim._gc import while_paused

for k in range(1, 80):
    spare = [(k, k, k) for _ in range(5000)]
    _testcapi.set_nomemory(k, k + 1)
    try:
        while_paused(int)
    except MemoryError:
        pass
    _testcapi.remove_mem_hooks()
    assert gc.isenabled() and not _gc._paused, k
"""


def test_a_pause_ends_without_memory():
    pytest.importorskip("_testcapi")
    run = subprocess.run([sys.executable, "-P", "-c", WITHOUT_MEMORY], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr


def test_a_pause_that_begins_while_another_ends_does_not_leave_the_collector_off(collector, monkeypatch):
    """
    The second thread reads the collector's state while the first has it paused, and the first ends
    before the second acts on what it read. The collector then stayed off for good.
    """
    read, ended = threading.Event(), threading.Event()

    class SlowCollector:
        enable, disable = staticmethod(gc.enable), staticmethod(gc.disable)

        @staticmethod
        def isenabled():
            state = gc.isenabled()
            if threading.current_thread() is second:
                read.set()
                ended.wait(0.5)     # with the lock the first pause cannot end here, so this runs out
            return state

    def pause():
        with _gc_paused():
            pass

    second = threading.Thread(target=pause)
    monkeypatch.setattr(sdim._gc, "gc", SlowCollector)
    with _gc_paused():
        second.start()
        assert read.wait(30)
    ended.set()
    second.join(30)
    assert not second.is_alive() and gc.isenabled() is collector


@pytest.mark.parametrize("switch", ["disable", "enable"])
def test_an_interrupt_while_switching_restores_the_collector(collector, monkeypatch, switch):
    class Interrupted:
        isenabled, disable, enable = map(staticmethod, (gc.isenabled, gc.disable, gc.enable))

    calls = []

    def interrupt():
        calls.append(switch)
        if switch == "disable":
            gc.disable()                # a Ctrl-C is raised when the call returns
        if len(calls) == 1:
            raise KeyboardInterrupt
        getattr(gc, switch)()

    setattr(Interrupted, switch, staticmethod(interrupt))
    monkeypatch.setattr(sdim._gc, "gc", Interrupted)
    if collector:       # a pause switches nothing when the collector is off
        with pytest.raises(KeyboardInterrupt):
            with _gc_paused():
                assert switch == "enable"
    assert gc.isenabled() is collector


FORK = """
import gc, os, sys, threading
import sdim._gc
from sdim._gc import _gc_paused
paused, go = threading.Event(), threading.Event()
class Held:
    enable, isenabled = staticmethod(gc.enable), staticmethod(gc.isenabled)
    @staticmethod
    def disable():
        gc.disable(); paused.set(); go.wait(30)      # holds the lock over the fork
def build():
    with _gc_paused():
        pass
sdim._gc.gc = Held
other = threading.Thread(target=build); other.start(); paused.wait(30)
pid = os.fork()
if pid == 0:
    on = gc.isenabled(); sdim._gc.gc = gc
    with _gc_paused():
        pass
    os._exit(0 if on and gc.isenabled() else 3)
go.set(); other.join()
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) or (0 if gc.isenabled() else 4))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_during_the_pause_of_another_thread_works():
    """The child has neither the lock nor the paused collector of a thread that it does not have."""
    run = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", FORK], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


FORK_AT_EACH_LINE = """
import gc, inspect, os, sys, threading
from sdim._gc import _gc_paused
failed = []
for step in (_gc_paused.__enter__, _gc_paused._off, _gc_paused.__exit__, _gc_paused._on):
    source, first = inspect.getsourcelines(step)
    for line in range(first + 1, first + len(source)):
        reached, go = threading.Event(), threading.Event()
        def trace(frame, event, arg):
            if event == "line" and frame.f_code is step.__code__ and frame.f_lineno == line and not go.is_set():
                reached.set(); go.wait(30)
            return trace
        def build():
            sys.settrace(trace)
            with _gc_paused():
                pass
            sys.settrace(None); go.set(); reached.set()
        other = threading.Thread(target=build); other.start(); reached.wait(30)
        pid = os.fork()
        if pid == 0:
            states = [gc.isenabled()]
            with _gc_paused():
                states.append(gc.isenabled())
            os._exit(0 if states + [gc.isenabled()] == [True, False, True] else 3)
        if os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]):
            failed.append(source[line - first].strip())
        go.set(); other.join()
        if not gc.isenabled():
            failed.append("parent, " + source[line - first].strip())
sys.exit(str(failed) if failed else 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_at_any_line_of_a_pause_has_its_collector_on():
    """Another thread stops before each line of the pause's begin and end in turn, and the process forks."""
    run = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", FORK_AT_EACH_LINE], capture_output=True,
                         text=True, timeout=120)
    assert run.returncode == 0, run.stderr


# Another thread stops before each instruction of a pause in turn, and the process forks, from the outside of any pause and
# from the inside of one.
FORK_AT_EACH_INSTRUCTION = """
import gc, os, sys, threading
from sdim import _gc
from sdim._gc import while_paused
watch, event = sys.monitoring, sys.monitoring.events.INSTRUCTION
watch.use_tool_id(3, "forks")
watch.set_local_events(3, while_paused.__code__, event)

def step(code, offset):
    if threading.current_thread() is other:
        seen.append(offset)
        if len(seen) == at:
            reached.set()
            go.wait(30)

def child(inside):
    states = [gc.isenabled(), while_paused(gc.isenabled), gc.isenabled()]
    os._exit(0 if (inside or states == [True, False, True]) and not _gc._paused.keys() - {threading.get_ident()} else 3)

def fork(inside):
    pid = os.fork()
    if pid == 0:
        if not inside:
            child(False)
        return 0
    return pid

def bad(pid):
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])

failed, at = [], 0
while True:
    at += 1
    seen, reached, go = [], threading.Event(), threading.Event()
    other = threading.Thread(target=lambda: (while_paused(int), reached.set()))
    watch.register_callback(3, event, step)
    other.start()
    reached.wait(30)
    pid = fork(False)
    if bad(pid):
        failed.append((at, "outside"))
    pid = while_paused(fork, True)
    if pid == 0:
        os._exit(0 if gc.isenabled() and not _gc._paused else 3)
    if bad(pid):
        failed.append((at, "inside"))
    go.set()
    other.join()
    if not gc.isenabled() or _gc._paused:
        failed.append((at, "parent"))
        gc.enable()
    if len(seen) < at:
        break
assert at > 30, at
sys.exit(str(failed) if failed else 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork") or sys.version_info < (3, 12), reason="needs os.fork and sys.monitoring")
def test_a_child_forked_at_any_instruction_of_a_pause_has_its_collector_on():
    run = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", FORK_AT_EACH_INSTRUCTION], capture_output=True,
                         text=True, timeout=120)
    assert run.returncode == 0, run.stderr


# Ctrl+C in the child before each instruction of what runs there right after the fork. Python drops the exception.
STOP_THE_CHILD = """
import ctypes, gc, operator, os, signal, sys, threading
from sdim import _gc
form = sys.argv[1]
watch, event = sys.monitoring, sys.monitoring.events.INSTRUCTION
send = ctypes.PYFUNCTYPE(None, ctypes.py_object, ctypes.py_object)(("PyErr_SetInterrupt", ctypes.pythonapi))
nothing = operator.is_
for tool in (3, 4):
    watch.use_tool_id(tool, "stops")
    watch.register_callback(tool, event, nothing)
    watch.set_local_events(tool, _gc._after_fork_in_child.__code__, event)
watch.restart_events()
seen = 0

def count(code, offset):
    global seen
    seen += 1
    if seen == at:
        watch.register_callback(4, event, send)
        watch.register_callback(3, event, nothing)

def handler(*_):
    watch.register_callback(4, event, nothing)
    raise KeyboardInterrupt

def hold():
    paused.set()
    go.wait(60)

def pause():
    if form == "with":
        with _gc._gc_paused():
            hold()
    else:
        _gc.while_paused(hold)

signal.signal(signal.SIGINT, handler)
sys.unraisablehook = lambda *_: None
paused, go = threading.Event(), threading.Event()
other = threading.Thread(target=pause)
other.start()
paused.wait(60)
watch.register_callback(3, event, count)
off = []
for at in range(1, 1000):
    try:
        pid = os.fork()
    except KeyboardInterrupt:       # in the child, from a stop at the last instruction
        pid = 0
    if pid == 0:
        on = gc.isenabled() and not _gc._paused and _gc._paused_by is None
        os._exit(2 if seen < at else 0 if on else 3)
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    if code == 2:
        break
    if code:
        off.append(at)
go.set()
other.join()
assert at > 30, at
sys.exit(str(off) if off else 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork") or sys.implementation.name != "cpython" or sys.version_info < (3, 12),
                    reason="needs os.fork and sys.monitoring")
@pytest.mark.parametrize("form", ["call", "with"])
def test_an_interrupt_right_after_the_fork_leaves_the_collector_of_the_child_on(form):
    pytest.importorskip("ctypes")
    run = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", STOP_THE_CHILD, form], capture_output=True, text=True,
                         timeout=120)
    assert run.returncode == 0, run.stderr


FORK_BETWEEN_PAUSES = """
import gc, os, sys, threading, time
from sdim import _gc
from sdim._gc import while_paused

def busy():
    while not done:
        while_paused(sum, range(200))

done, failed = False, 0
others = [threading.Thread(target=busy) for _ in range(3)]
for other in others:
    other.start()
sys.setswitchinterval(1e-6)
for k in range(150):
    pid = while_paused(os.fork) if k % 2 else os.fork()
    if pid == 0:
        os._exit(0 if gc.isenabled() and not _gc._paused else 3)
    failed += os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) != 0
done = True
for other in others:
    other.join()
assert not failed, failed
assert gc.isenabled() and not _gc._paused
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_while_three_threads_pause_has_its_collector_on():
    run = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", FORK_BETWEEN_PAUSES], capture_output=True,
                         text=True, timeout=120)
    assert run.returncode == 0, run.stderr
