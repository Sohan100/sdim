"""Threads that make their first from_stim call at the same time."""

import os
import subprocess
import sys
import threading

import pytest

import sdim
from sdim import gatedata, stim_io


def test_two_first_calls_leave_one_table_of_gates(monkeypatch):
    both = threading.Barrier(2)

    class Waiting(gatedata.GateData):
        def __init__(self, dimension=2):
            both.wait(timeout=60)      # Both threads have found the cache empty.
            super().__init__(dimension)

    monkeypatch.setattr(stim_io, "_READ_TABLES", [])
    monkeypatch.setattr(gatedata, "GateData", Waiting)
    failed, seen = [], []

    def read():
        try:
            tables, ids = stim_io._read_tables()
            seen.append(tables)
        except BaseException as error:
            failed.append(repr(error))

    threads = [threading.Thread(target=read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failed, failed
    # The native reader keeps the tables of one tuple and frees them when it is given another one.
    assert seen[0] is seen[1] is stim_io._read_tables()[0]
    monkeypatch.setattr(gatedata, "GateData", Waiting.__bases__[0])
    # A cache that both threads had filled with four entries would make every later call fail.
    assert len(stim_io._read_tables()) == 2
    assert stim_io.from_stim("H 0\nM 0").num_qudits == 1


# Each call is given a pair of its own, so the native reader makes new tables while other threads read theirs.
_REPLACED = """
import sys, threading
from sdim import stim_io

tables, ids = stim_io._read_tables()
stim_io._read_tables = lambda: (tuple(list(tables)), ids)
sys.setswitchinterval(1e-6)
threads, calls = int(sys.argv[1]), int(sys.argv[2])
start = threading.Barrier(threads)
text = "\\n".join(["H 0", "CX 0 1", "DEPOLARIZE1(0.1) 0 1", "M 0 1", "DETECTOR rec[-1]"] * 5)
failed = []


def read():
    start.wait()
    try:
        for _ in range(calls):
            assert stim_io.from_stim(text).num_qudits == 2
    except BaseException as error:
        failed.append(repr(error))


workers = [threading.Thread(target=read) for _ in range(threads)]
for worker in workers:
    worker.start()
for worker in workers:
    worker.join()
assert not failed, failed
"""


@pytest.mark.parametrize("run", range(3))
def test_the_native_reader_keeps_the_tables_of_a_read_until_its_end(run):
    root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])))
    out = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _REPLACED, "12", "50"], env=env,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])
