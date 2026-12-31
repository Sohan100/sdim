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


def run(code):
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", COMMON + code], capture_output=True, text=True, timeout=120)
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
