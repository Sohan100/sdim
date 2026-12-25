"""
What a compiled object reads again after the compile is the circuit as it was then: edits of the caller's circuit,
of one of its instructions or of a params dict, at any depth, change nothing in it.
"""
from __future__ import annotations

import copy
import hashlib
import pickle
import sys
import threading

import numpy as np
import pytest

from sdim import Circuit
from sdim._magic_expectations import expectation_model
from sdim.attempts import compile_attempts
from sdim.circuit_io import Snapshot, _circuit_text
from sdim.magic import BranchedCircuit, compile_fidelity, compile_partitioned_sampler
from sdim.port import Consume, compile_segment

DIMENSIONS = (2, 3, 65537)


def _circuit(d, listed) -> Circuit:
    c = Circuit(3, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("X", 1)
    c.add_gate("N1", 1, prob=0.375, noise_channel="f")
    c.add_gate("N1", 0, pauli_probs={(1, 0): 0.25, (0, 1): 0.25})
    c.add_gate("N2", 1, 2, pauli_probs={(1, 0, 0, 0): 0.125})
    c.add_gate("X_INV", 1)
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 1])
    c.add_gate("M", 2)
    c.add_gate("DETECTOR", expr="rec[-1]")
    if listed:
        c.operations                            # makes the instructions
    return c


def _names(c, name):
    return [op for op in c.operations if op.name == name]


def _add(c):
    c.add_gate("X", 1)
    c.add_gate("N1", 0, prob=0.5)
    c.add_gate("M", 2)
    c.add_gate("DETECTOR", expr="rec[-1]")


def _change(c):
    op = _names(c, "X")[0]
    op.gate_name, op.name, op.gate_id = "Z", "Z", c.gate_data.get_gate_id("Z")
    _names(c, "X_INV")[0].qudit_index = 0


def _replace(c):
    c.operations[2] = copy.copy(_names(c, "H")[0])
    del c.operations[-1]


def _params(c):
    _names(c, "N1")[0].params["noise_channel"] = "p"
    _names(c, "X")[0].params["label"] = "new"
    _names(c, "DETECTOR")[0].params["expr"] = "rec[-1] + 1"


def _inner(c):
    _names(c, "N1")[1].params["pauli_probs"][(1, 0)] = 0.5
    _names(c, "N2")[0].params["pauli_probs"].clear()


EDITS = (_add, _change, _replace, _params, _inner)


def _segment(c):
    segment = compile_segment(c, Consume(detectors=True, groups=True, output=True))
    before = segment.run(20, seed=3)

    def read():
        out = []
        for r in (before, segment.run(20, seed=3)):
            for part in (r.signs(["Z0", "Z1", "X0", "X0*Z1"]), r.group_signs(["Z1", "Z0"])):
                out += list(part)
            out += [r.detectors, r.group_prefix]
        plans = [segment.plan_structure(k) for k in before.group_keys]
        return out + [np.asarray(v) for plan in plans for v in (plan.prefix, plan.phases, plan.reads, plan.exponents)]
    return read


def _attempts(c):
    program = compile_attempts(c, [0])
    return lambda: [program.text_sha256, program.harmless]


def _scaled_attempts(c):
    program = compile_attempts(c, [0], p_factor=0.5)
    return lambda: [program.text_sha256, program.harmless]


def _fidelity(c):
    from sdim.magic import RecordFidelity
    fidelity = compile_fidelity(c)
    evaluator = RecordFidelity(fidelity)

    def read():
        shots = fidelity.sample(30, seed=5)
        out = [np.asarray(shots.outputs), fidelity.evaluate(shots), evaluator.evaluate(shots)]
        evaluator.clear()                       # the law of the records is made again
        return out + [evaluator.evaluate(shots), str(evaluator.content_structures())]
    return read


def _fidelity_with_decisions(c):
    c.add_gate("DECISION", index=0, rec=-1)
    return _fidelity(c)


def _partitioned(c):
    branched = BranchedCircuit(3, c.dimension, 1)
    branched.add(c)
    first = Circuit(3, c.dimension)
    first.add_gate("N1", 2, prob=0.5)
    first.add_gate("M", 2)
    first.add_gate("DETECTOR", expr="rec[-1]")
    branched.add_if(0, first)
    sampler = compile_partitioned_sampler(branched, seed=7)

    def read():
        return [*sampler.sample(np.array([[0], [1], [0], [1], [1], [0]] * 5)), str(sampler._report())]
    return read


def _expectations(c):
    model = expectation_model(c, ["Z1"])
    return lambda: [model.to_dem()[0], model.to_dem()[1]]


OBJECTS = (_segment, _attempts, _scaled_attempts, _fidelity, _fidelity_with_decisions, _partitioned, _expectations)


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    return a == b


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("listed", (False, True))
@pytest.mark.parametrize("make", OBJECTS)
def test_edits_after_the_compile_do_not_count(make, listed, d):
    for edit in EDITS:
        c = _circuit(d, listed)
        read = make(c)
        want = make(_circuit(d, listed))()
        edit(c)
        got = read()
        assert len(got) == len(want)
        for a, b in zip(got, want):
            assert _same(a, b), (edit.__name__, a, b)


def _threaded_fidelity(c):
    """`_fidelity` without the list of patterns, which a `clear` of another thread empties."""
    from sdim.magic import RecordFidelity
    fidelity = compile_fidelity(c)
    evaluator = RecordFidelity(fidelity)

    def read():
        shots = fidelity.sample(30, seed=5)
        out = [np.asarray(shots.outputs), fidelity.evaluate(shots), evaluator.evaluate(shots)]
        evaluator.stats()
        evaluator.content_structures()
        evaluator.clear()
        return [*out, evaluator.evaluate(shots)]
    return read


def _threaded_fidelity_with_decisions(c):
    c.add_gate("DECISION", index=0, rec=-1)
    return _threaded_fidelity(c)


def _patterns(c):
    """`_partitioned` without its shots, which are one stream that the threads share out."""
    branched = BranchedCircuit(3, c.dimension, 1)
    branched.add(c)
    first = Circuit(3, c.dimension)
    first.add_gate("M", 2)
    first.add_gate("DETECTOR", expr="rec[-1]")
    branched.add_if(0, first)
    sampler = compile_partitioned_sampler(branched, seed=7)

    def read():
        made = [sampler.sampler_for_pattern([k]) for k in (0, 1)]
        sampler._report()
        assert all(a is sampler.sampler_for_pattern([k]) for k, a in enumerate(made))
        return [list(sampler.model_for_pattern([k]).classes) for k in (0, 1)]
    return read


THREADED = {_partitioned: _patterns, _fidelity: _threaded_fidelity,
            _fidelity_with_decisions: _threaded_fidelity_with_decisions}


def _in_threads(read, count=8) -> list:
    """What `count` threads get that call `read` at the same time."""
    barrier, out = threading.Barrier(count), []

    def call():
        barrier.wait()
        try:
            out.append(read())
        except Exception as error:
            out.append(error)
    threads = [threading.Thread(target=call) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return out


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("make", [THREADED.get(make, make) for make in OBJECTS])
def test_threads_that_read_first_at_once_agree(make, d):
    """Everything that is built at the first read, when eight threads make that read together."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for listed in (False, True) * 10:
            want = make(_circuit(d, listed))()
            for got in _in_threads(make(_circuit(d, listed))):
                assert not isinstance(got, Exception), repr(got)
                assert len(got) == len(want) and all(map(_same, got, want))
    finally:
        sys.setswitchinterval(interval)


def test_the_partitioned_sampler_keeps_its_blocks():
    branched = BranchedCircuit(1, 3, 1)
    c = Circuit(1, 3)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    branched.add(c)
    sampler = compile_partitioned_sampler(branched, seed=7)
    branched.add(c)
    assert sampler.sample(np.zeros((2, 1), dtype=int))[0].shape == (2, 1)
    assert sampler.branched is branched


@pytest.mark.parametrize("listed", (False, True))
def test_snapshots_give_the_circuit_back(listed):
    c = _circuit(3, listed)
    c.add_gate("cnot", 0, 1)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("N1", [0, 1], prob=0.5)
    c.add_gate("N2", 0, -1, prob_dist=np.full(81, 1 / 81))
    if listed:
        c.operations[0].params = None
        c.operations
    text = _circuit_text(copy.deepcopy(c))
    kept = Snapshot(c)
    for edit in (_inner, _params, _change, _add):
        edit(c)
    _names(c, "N2")[-1].params["prob_dist"][:] = 0
    assert _circuit_text(c) != text and _circuit_text(kept.circuit()) == text
    assert kept.circuit() is kept.circuit()
    assert {op.name for op in kept.circuit().operations} == (kept.names or {op.name for op in kept.circuit().operations})
    assert _circuit_text(pickle.loads(pickle.dumps(kept)).circuit()) == text


def test_the_digest_is_that_of_the_circuit_at_the_compile():
    c = _circuit(3, False)
    want = hashlib.sha256(_circuit_text(_circuit(3, False)).encode()).hexdigest()
    program = compile_attempts(c, [0])
    _inner(c)
    assert program.text_sha256 == want
