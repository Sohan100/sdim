"""
The snapshot that the frame samplers' cache keeps of a circuit with loops: the loops stay as they are, and
a change of the circuit is seen as it is for one without loops.
"""
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _streams, program as program_module
from sdim.circuit import operations_of
from sdim.stim_io import from_stim
from sdim.tableau import tableau_runner

pytestmark = pytest.mark.skipif(not tableau_runner.JIT_ENABLED or not hasattr(_backend._native(), "store_sums"),
                                reason="needs the extension and numba's JIT")

TEXT = """R 0 1 2
REPEAT 3000 {
CX 0 1 2 1
DEPOLARIZE1(0.01) 0 1 2
MR 1
DETECTOR rec[-1]
}
M 0 2
DETECTOR rec[-1] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def built(q, form="text"):
    if form == "text":
        return from_stim(TEXT, q)
    body = Circuit(3, q)
    body.add_gate("CNOT", 0, 1)
    body.add_gate("N1", 0, prob=0.01)
    body.add_gate("M", 1)
    body.add_gate("DETECTOR", expr="rec[-1]")
    body.add_gate("RESET", 1)
    return body * 3000


def calls(circuit):
    return [(op.gate_name, op.gate_id, op.name, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


@pytest.fixture(autouse=True)
def no_shared_cache(monkeypatch):
    monkeypatch.setattr(program_module, "_SHARE_FRAME_CACHES", False)


@pytest.mark.usefixtures("both_streams")
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
@pytest.mark.parametrize("form", ["text", "product"])
def test_the_loops_stay_and_the_samples_are_the_same(q, form):
    kept, listed = built(q, form), built(q, form)
    listed.operations                       # a list from the start
    results = []
    for circuit in (kept, listed):
        np.random.seed(4)
        random.seed(5)
        program = Program(circuit)
        results.append([program.sample_detectors(3) for _ in range(4)] + [(program.sample_measurements(2),)])
    # The default samplers write the loops of a circuit of this length out.
    assert _streams.EVENTS or operations_of(kept).folded and operations_of(kept).short is None
    for a, b in zip(*results):
        assert all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.usefixtures("streams_of_2_0")
@pytest.mark.parametrize("form", ["text", "product"])
def test_the_frozen_circuit_is_the_circuit(form):
    circuit, whole = built(3, form), calls(built(3, form))
    program = Program(circuit)
    for _ in range(3):
        program.sample_detectors(1)
    cache = program._frame_cache
    assert type(cache.store_params[0]) is program_module._LoopSnapshot and cache.same_circuits([circuit])
    assert calls(cache.frozen_circuits()[0]) == whole
    noise = next(op for op in circuit.operations if op.gate_id == 17)
    noise.params["prob"] = 0.5
    assert not cache.same_circuits([circuit])
    assert calls(cache.frozen_circuits()[0]) == whole


@pytest.mark.usefixtures("streams_of_2_0")
@pytest.mark.parametrize("change", ["append", "params", "unfold"])
def test_a_change_is_seen(change):
    circuit, other = built(3), built(3)
    program = Program(circuit)
    for _ in range(3):
        program.sample_detectors(1)
    cache = program._frame_cache
    if change == "unfold":
        operations_of(circuit).count()          # written out: the snapshot is made again
    else:
        for c in (circuit, other):
            if change == "append":
                c.add_gate("DETECTOR", expr="rec[0]")
            else:
                next(op for op in c.operations if op.gate_id == 17).params["prob"] = 1.0
    assert not cache.same_circuits([circuit])
    seen = []
    for p in (program, Program(other)):
        np.random.seed(1)
        random.seed(1)
        seen.append(p.sample_detectors(50))
    assert all(np.array_equal(a, b) for a, b in zip(*seen))
