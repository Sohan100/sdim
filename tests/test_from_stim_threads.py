"""Threads that make their first from_stim call at the same time."""

import threading

from sdim import gatedata, stim_io


def test_two_first_calls_leave_one_table_of_gates(monkeypatch):
    both = threading.Barrier(2)

    class Waiting(gatedata.GateData):
        def __init__(self, dimension=2):
            both.wait(timeout=60)      # Both threads have found the cache empty.
            super().__init__(dimension)

    monkeypatch.setattr(stim_io, "_READ_TABLES", [])
    monkeypatch.setattr(gatedata, "GateData", Waiting)
    failed = []

    def read():
        try:
            tables, ids = stim_io._read_tables()
        except BaseException as error:
            failed.append(repr(error))

    threads = [threading.Thread(target=read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failed, failed
    monkeypatch.setattr(gatedata, "GateData", Waiting.__bases__[0])
    # A cache that both threads had filled would hold four entries, and every later call would fail.
    assert len(stim_io._read_tables()) == 2
    assert stim_io.from_stim("H 0\nM 0").num_qudits == 1
