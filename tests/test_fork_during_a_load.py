"""Forks while another thread loads a module of sdim, as a first call does. The child must be able to load it too."""
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")

# `during()` runs in the middle of the first load of the module `slow`. Not in `find_spec`, where Python holds a lock that
# os.fork() takes too.
COMMON = """
import importlib, importlib.machinery, os, signal, sys, threading, time
import sdim.dem
from sdim import circuit, program

class Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        if not done.is_set():
            inside.set()
            during()
            done.set()
        super().exec_module(module)

class Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(name, path) if name == slow else None
        if spec is not None:
            spec.loader = Loader(name, spec.origin)
        return spec

inside, done = threading.Event(), threading.Event()
sys.meta_path.insert(0, Finder)

def child_loads(name, seconds=20):
    pid = os.fork()
    if pid == 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(seconds)
        done.set()
        importlib.import_module(name)
        os._exit(0)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])

def start(call, *args):
    other = threading.Thread(target=call, args=args, daemon=True)
    other.start()
    return other
"""


def run(code, *args):
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", COMMON + code, *args], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]


@pytest.mark.parametrize("slow, call", [
    ("sdim.fault_count", "sdim.dem.DetectorErrorModel(3).fault_count_distribution(1)"),
    ("sdim._poisson_build", "importlib.import_module('sdim._poisson_rows')._rate_words(.1, 3)"),
    ("sdim._poisson_tables", "importlib.import_module('sdim._poisson_build')"),
    # A module of someone else that a call of sdim loads.
    ("this", "None"),
])
def test_a_fork_waits_for_the_module_that_another_thread_loads(slow, call):
    run(f"""
slow = {slow!r}
def during():
    time.sleep(.3)
    # The modules of sdim can take locks while they load, and the fork does not keep them from it.
    began = time.monotonic()
    sdim._locks.under_lock(threading.RLock(), int)
    assert time.monotonic() - began < .5
code = compile("def call():\\n    import this", circuit._SDIM_DIRECTORY + "of_a_test.py", "exec")
if slow == "this":
    sys.stdout = open(os.devnull, "w")
    exec(code, names := {{}})
    other = start(names["call"])
else:
    other = start(lambda: {call})
assert inside.wait(60)
assert child_loads(slow) == 0
assert done.is_set()
other.join(60)
assert not other.is_alive() and not circuit._FORKING and not circuit._FORK_FOUND
""")


def test_a_fork_does_not_wait_for_a_thread_that_waits_for_the_fork():
    run("""
slow = "sdim.fault_count"
def during():
    other = start(importlib.import_module, slow)
    until = time.monotonic() + 20
    while not (frame := sys._current_frames().get(other.ident)) or frame.f_code.co_name != "acquire":
        assert time.monotonic() < until
        time.sleep(.001)
    began = time.monotonic()
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    assert time.monotonic() - began < 2
importlib.import_module(slow)
""")


def test_a_fork_waits_for_a_limited_time_and_only_for_modules_of_sdim():
    run("""
slow, go = "sdim.fault_count", threading.Event()
def during():
    go.wait(60)
circuit._LOAD_SECONDS = .4
other = start(importlib.import_module, slow)
assert inside.wait(60)
began = time.monotonic()
assert child_loads("sdim._poisson_build") == 0
assert .4 <= time.monotonic() - began < 10
go.set()
other.join(60)

# A script that another thread loads and that runs a call of sdim.
circuit._LOAD_SECONDS = 60
slow = "this"
inside.clear(), done.clear(), go.clear()
def during():
    program._under_circuit(circuit.Circuit(1, 3), go.wait, 60)
other = start(importlib.import_module, slow)
assert inside.wait(60)
began = time.monotonic()
assert child_loads("sdim._poisson_build") == 0
assert time.monotonic() - began < 20
go.set()
other.join(60)
""")


def test_a_fork_does_not_wait_for_other_packages(tmp_path):
    """
    They can need a lock that another fork handler holds, here that of `logging`. It is imported after sdim, so its handler
    runs before that of sdim.
    """
    (tmp_path / "of_someone_else.py").write_text("")
    run(f"""
slow = "of_someone_else"
sys.path.insert(0, {str(tmp_path)!r})
import logging
def during():
    go.wait(60)
    logging.getLogger("other")
go = threading.Event()
exec(compile("def call():\\n    import of_someone_else", circuit._SDIM_DIRECTORY + "of_a_test.py", "exec"), names := {{}})
other = start(names["call"])
assert inside.wait(60)
circuit._LOAD_SECONDS = 60
os.register_at_fork(before=go.set)
began = time.monotonic()
assert child_loads("sdim._poisson_build") == 0
assert time.monotonic() - began < 20
other.join(60)
assert not other.is_alive()
""")


def test_a_fork_does_not_wait_for_a_thread_that_waits_for_the_load_of_another_package(tmp_path):
    """One thread loads a module of sdim that loads another package, and a second thread waits for that module."""
    (tmp_path / "of_someone_else.py").write_text("")
    run(f"""
sys.path.insert(0, {str(tmp_path)!r})
go = threading.Event()
class First(Finder):
    @staticmethod
    def find_spec(name, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(name, path) if name == "sdim._diagrams" else None
        if spec is not None:
            spec.loader = Other(name, spec.origin)
        return spec
class Other(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        import of_someone_else
        super().exec_module(module)
sys.meta_path.insert(0, First)
slow = "of_someone_else"
def during():
    go.wait(60)
circuit._LOAD_SECONDS = 60
others = [start(importlib.import_module, "sdim._diagrams")]
assert inside.wait(60)
others.append(start(importlib.import_module, "sdim._diagrams"))
until = time.monotonic() + 20
while not (frame := sys._current_frames().get(others[1].ident)) or frame.f_code.co_name != "acquire":
    assert time.monotonic() < until
    time.sleep(.001)
began = time.monotonic()
assert child_loads("sdim._poisson_build") == 0
assert time.monotonic() - began < 20
go.set()
for other in others:
    other.join(60)
    assert not other.is_alive()
""")


def test_a_child_can_use_a_circuit_whose_lock_another_thread_was_getting():
    """
    Up to Python 3.13 a thread that waits for a lock has it before it says so, until it runs again. This fork comes between.
    """
    run("""
slow = None
bad = []
for k in range(30):
    one = circuit.Circuit(1, 3)
    one.add_gate("H", 0)
    program_of_it = program.Program(one)
    for use in (lambda call: program._under_circuit(one, call), lambda call: program._under_program(program_of_it, call)):
        waits = threading.Event()
        def later():
            waits.set()
            use(int)
        def hold():
            other = start(later)
            waits.wait(60)
            time.sleep(.005)        # the other thread is waiting for the lock by now
            return other
        sys.setswitchinterval(5)    # this thread goes on until it forks
        other = use(hold)
        pid = os.fork()
        sys.setswitchinterval(.005)
        if pid == 0:
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(5)
            use(int)
            os._exit(0)
        bad.append(os.waitpid(pid, 0)[1])
        other.join(60)
        assert not other.is_alive()
    if any(bad):
        break
assert not any(bad), bad
""")


def test_two_forks_inside_loads_do_not_wait_for_each_other():
    run("""
circuit._LOAD_SECONDS = 60
both, bad = threading.Barrier(2), []
class Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(name, path) if name in names else None
        if spec is not None:
            spec.loader = Forking(name, spec.origin)
        return spec
class Forking(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        both.wait(60)
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        bad.append(os.waitpid(pid, 0)[1])
        both.wait(60)
        super().exec_module(module)
slow, names = None, ("sdim.fault_count", "sdim._diagrams")
sys.meta_path.insert(0, Finder)
began = time.monotonic()
threads = [start(importlib.import_module, name) for name in names]
for thread in threads:
    thread.join(30)
    assert not thread.is_alive()
assert bad == [0, 0]
""")


# Threads that load modules one after the other, with a fork at any time.
OFTEN = """
slow = None
names = ["sdim._chains", "sdim._regions", "sdim._flows", "sdim._sat", "sdim._explain", "sdim._periods", "sdim.fault_count",
         "sdim._poisson_build", "sdim._diagrams", "sdim._error_search", "sdim.dem_legacy", "sdim._poisson_tables"]
def loads():
    begin.wait()
    for name in names:
        importlib.import_module(name)
bad = []
for k in range(40):
    pid = os.fork()
    if pid == 0:
        begin = threading.Barrier(2)
        start(loads)
        begin.wait()
        time.sleep(k * .0005)
        pid = os.fork()
        if pid == 0:
            signal.alarm(20)
            begin = threading.Barrier(1)
            loads()
            os._exit(0)
        os._exit(1 if os.waitpid(pid, 0)[1] else 0)
    if os.waitpid(pid, 0)[1]:
        bad.append(k)
        break       # one is enough, each takes 20 seconds
assert not bad, bad
"""


def test_a_child_forked_at_any_time_in_the_loads_of_a_thread_loads_them_too():
    run(OFTEN)


def test_a_fork_waits_for_several_modules_longer_than_for_one():
    """A call that loads many modules, as the first one does where Python can't keep compiled files, can need more than the limit."""
    run("""
names, loaded = ["sdim.fault_count", "sdim._diagrams", "sdim._poisson_build", "sdim._explain"], []
class Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(name, path) if name in names else None
        if spec is not None:
            spec.loader = Slow(name, spec.origin)
        return spec
class Slow(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        inside.set()
        time.sleep(.4)
        loaded.append(module.__name__)
        super().exec_module(module)
slow = None
sys.meta_path.insert(0, Finder)
assert not any(name in sys.modules for name in names)
def loads():
    for name in names:
        importlib.import_module(name)
circuit._LOAD_SECONDS = .8
other = start(sdim._locks.load_first, loads)
assert inside.wait(60)
assert child_loads("sdim._diagrams") == 0
assert loaded == names
other.join(60)
""")


def test_a_fork_waits_while_a_module_of_python_tries_another_package(tmp_path):
    """As `pickle` and `copy` of Python 3.11 do with `org.python.core`."""
    (tmp_path / "this.py").write_text("try:\n    import package_of_a_test.core\nexcept ImportError:\n    pass\n")
    (tmp_path / "package_of_a_test").mkdir()
    (tmp_path / "package_of_a_test" / "__init__.py").write_text("")
    (tmp_path / "package_of_a_test" / "core.py").write_text("import json\n")
    run("""
slow = "package_of_a_test.core"
def during():
    time.sleep(.3)
sys.path.insert(0, sys.argv[1])
exec(compile("def call():\\n    import this", circuit._SDIM_DIRECTORY + "of_a_test.py", "exec"))
other = start(call)
assert inside.wait(60)
assert child_loads("this") == 0
assert done.is_set()
other.join(60)
""", str(tmp_path))


@pytest.mark.parametrize("errors", [1, 2, 4])
def test_a_fork_waits_on_after_errors_of_a_signal_handler(errors):
    run("""
errors, seen = int(sys.argv[1]), []
slow = "sdim._diagrams"
def during():
    time.sleep(.6)
def handler(*_):
    if len(raised) < errors:
        raised.append(1)
        raise RuntimeError("from a handler")
    signal.setitimer(signal.ITIMER_REAL, 0)
raised = []
signal.signal(signal.SIGALRM, handler)
sys.unraisablehook = lambda one: seen.append(one.exc_type)
other = start(sdim._locks.load_first, lambda: importlib.import_module(slow))
assert inside.wait(60)
signal.setitimer(signal.ITIMER_REAL, .05, .05)
assert child_loads(slow) == 0
assert done.is_set() and len(raised) == errors
assert set(seen) <= {RuntimeError}      # an error in the look at the frames is dropped, and the look done again
assert not circuit._FORKING and not circuit._FORK_FOUND and not circuit._FORK_UNTIL
other.join(60)
""", str(errors))


# Ctrl+C before each instruction of what runs around a fork, while another thread holds locks of a circuit and a Program.
# Python drops the exception there. `where` is "child", or "parent" for what runs before a fork and in the parent.
STOPS = """
import ctypes, operator
from sdim import Circuit, Program
where = sys.argv[1]
functions = [circuit._after_fork_in_child, circuit._of_another_thread] if where == "child" else [
    circuit._before_fork, circuit._after_fork_in_parent, circuit._let_go_on, circuit._threads_before_a_fork]
watch, event = sys.monitoring, sys.monitoring.events.INSTRUCTION
send = ctypes.PYFUNCTYPE(None, ctypes.py_object, ctypes.py_object)(("PyErr_SetInterrupt", ctypes.pythonapi))
nothing = operator.is_
for tool in (3, 4):
    watch.use_tool_id(tool, "stops")
    watch.register_callback(tool, event, nothing)
    for function in functions:
        watch.set_local_events(tool, function.__code__, event)
watch.restart_events()
seen, slow = 0, None

def count(code, offset):
    global seen
    if threading.current_thread() is not threading.main_thread():
        return
    seen += 1
    if seen == at:
        watch.register_callback(4, event, send)
        watch.register_callback(3, event, nothing)

def handler(*_):
    watch.register_callback(4, event, nothing)
    raise KeyboardInterrupt

def make():
    made = Circuit(1, 3)
    made.add_gate("H", 0)
    made.add_gate("M", 0)
    return made

def hold(*_):
    inside.set()
    go.wait(100)

def use():
    program._under_circuit(one, int)
    program._under_program(two, int)
    circuit._PARAMS_LOCK.acquire()
    circuit._PARAMS_LOCK.release()

def usable():
    # In a second thread, since this one would not notice a lock that it holds itself.
    other = start(use)
    other.join(5)
    return not other.is_alive() and not circuit._FORKING and not circuit._FORK_FOUND and not circuit._FORK_UNTIL

signal.signal(signal.SIGINT, handler)
sys.unraisablehook = lambda *_: None
one, two, go = make(), Program(make()), threading.Event()
use()
others = []
if where == "child":
    for call in (lambda: program._under_circuit(one, hold), lambda: program._under_program(two, hold)):
        inside.clear()
        others.append(start(call))
        assert inside.wait(60)
bad = []
for at in range(1, 3000):
    seen = 0
    watch.register_callback(3, event, count)
    try:
        pid = os.fork()
    except KeyboardInterrupt:       # a stop at the last instruction
        if where == "parent":
            os.wait()
            continue
        pid = 0
    if pid == 0:
        if where == "parent":
            os._exit(0)
        watch.register_callback(3, event, nothing)
        os._exit(2 if seen < at else 0 if usable() else 3)
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    watch.register_callback(3, event, nothing)
    if where == "parent":
        code = 2 if seen < at else 0 if usable() else 3
    if code == 2:
        break
    if code:
        bad.append(at)
        break       # each takes 5 seconds
go.set()
assert at > 60, at
assert not bad, bad
"""


@pytest.mark.skipif(sys.implementation.name != "cpython" or sys.version_info < (3, 12), reason="needs sys.monitoring")
@pytest.mark.parametrize("where", ["child", "parent"])
def test_an_interrupt_around_a_fork_leaves_no_lock_held(where):
    pytest.importorskip("ctypes")
    run(STOPS, where)
