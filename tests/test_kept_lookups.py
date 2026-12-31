"""The extension keeps the lookups of add_gate for the next call of the same kind (keep in native/src/circuit_append.cpp)."""
import gc
import subprocess
import sys

import pytest

from sdim import Circuit, _backend


def add_calls(circuits=20, rounds=50):
    for _ in range(circuits):
        circuit = Circuit(2, 3)
        for _ in range(rounds):
            circuit.add_gate("H", 0)
            circuit.add_gate("CX", 0, 1)
            circuit.add_gate("N1", 0, prob=0.1, noise_channel="d")
            circuit.add_gate("M", [0, 1])


def test_calls_leave_no_memory_behind():
    add_calls()
    grown = []
    for _ in range(4):
        gc.collect()
        before = sys.getallocatedblocks()
        add_calls()
        gc.collect()
        grown.append(sys.getallocatedblocks() - before)
    assert min(grown) < 100, "one block or more for each of 4000 calls"


# In a new process, where no call before has the same gate. A kept lookup holds the name of the call that made it, so of many
# equal names the first stays in use, and few others do. With a new circuit for each call or one for all.
_NAMES = """
import sys
from sdim import Circuit
for gate, qudits, circuits in ("CX", (0, 1), 1), ("RESET", (0,), 300), ("H_INV", (0,), 1), ("M_X", (0,), 300):
    names = ["".join(list(gate)) for _ in range(300)]
    before = [sys.getrefcount(names[k]) for k in range(300)]
    for k, name in enumerate(names):
        if k % (300 // circuits) == 0:
            circuit = Circuit(2, 3)
        circuit.add_gate(name, *qudits)
    del circuit, name
    more = [sys.getrefcount(names[k]) - before[k] for k in range(300)]
    print(gate, more[0] > 0, sum(more) < 10)
"""


@pytest.mark.skipif(not _backend.native_available() or sys.version_info < (3, 12), reason="Python 3.12 brought the watchers of dicts")
def test_the_next_calls_use_the_lookups_of_the_first():
    result = subprocess.run([sys.executable, "-c", _NAMES], capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ["CX True True", "RESET True True", "H_INV True True", "M_X True True"]


# The same for a circuit whose gate table has a gate of its own. The extension keeps its lookups with that table.
_OWN = """
import sys
from sdim import Circuit
circuit = Circuit(2, 3)
circuit.gate_data.add_gate("OWN", 1)
names = ["".join(list("CX")) for _ in range(300)]
before = [sys.getrefcount(names[k]) for k in range(300)]
for name in names:
    circuit.add_gate(name, 0, 1)
del name
print(sum(sys.getrefcount(names[k]) - before[k] for k in range(300)) < 10)
"""


@pytest.mark.skipif(not _backend.native_available() or sys.version_info < (3, 12), reason="Python 3.12 brought the watchers of dicts")
def test_a_gate_table_with_a_gate_of_its_own_keeps_its_lookups():
    result = subprocess.run([sys.executable, "-c", _OWN], capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["True"]
