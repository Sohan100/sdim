"""Replayed object-backed frame draws must preserve both global streams."""
import random

import numpy as np
import pytest

from sdim import Program, _circuit_core as core, _frame_forward as ff, _streams
from sdim.stim_io import from_stim

from .test_frame_forward_program import outcomes, seeded
from .test_frame_small import native_only, needs_generator

TEXT = """R 0 1
H 0
CX 0 1
X_ERROR(0.33) 1
M 0 1
DETECTOR rec[-1] rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def test_single_worker_does_not_query_capacity(monkeypatch):
    seen = []
    monkeypatch.setattr(core, "thread_count", lambda: pytest.fail("thread query for a serial task"))
    monkeypatch.setattr(ff, "_THREAD_NS", 1000000)
    core._share_shots(lambda a, b: seen.append((a, b)), 1024, 512, False, 1, 1, 2., False)
    assert seen == [(0, 1024)]


def test_multiworker_budget_remains_live(monkeypatch):
    seen = []
    asked = []
    monkeypatch.setattr(core, "thread_count", lambda: asked.append("yes") or 1)
    monkeypatch.setattr(ff, "_THREAD_NS", 1)
    core._share_shots(lambda a, b: seen.append((a, b)), 1024, 512, False, 1, 1, 2., False)
    assert asked == ["yes"] and seen == [(0, 1024)]


@native_only
@needs_generator
@pytest.mark.parametrize("q,packed", [(2, True), (2, False), (3, False), (5, False)])
@pytest.mark.parametrize("read", [False, True])
def test_warm_text_consecutive_calls(monkeypatch, q, packed, read):
    monkeypatch.setattr(_streams, "EVENTS", True)

    def run():
        seeded(15042)
        circuit = from_stim(TEXT, dimension=q)
        api = Program(circuit)
        results = []
        for i, n in enumerate((64, 64, 1024, 513, 1, 4096, 7, 61, 4001, 0, 3)):
            if i == 5 and read:
                # Expose, then edit the old object. A later draw must not
                # resurrect the plan that was valid before the edit.
                circuit.operations
                circuit.add_gate("X", 0)
            for arr in api.sample_detectors(n, bit_packed=packed, dtype="auto"):
                results.append((arr.dtype, arr.shape, arr.tobytes()))
            results.append((np.random.bytes(13), random.getrandbits(67)))
        return results, outcomes(api)

    called = []
    original = core.repeat_text

    def observe(*args):
        output = original(*args)
        called.append(output is not None)
        return output

    with monkeypatch.context() as m:
        m.setattr(core, "repeat_text", observe)
        a = run()
    with monkeypatch.context() as m:
        m.setattr(core, "repeat_text", lambda *args: None)
        b = run()
    assert a == b
    assert any(called)


@native_only
@needs_generator
def test_replay_respects_live_seed_and_shot_functions(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    api = Program(from_stim(TEXT, dimension=2))
    seeded(2743)
    api.sample_detectors(64, dtype="auto")
    source = core.frame_shots
    seen = []

    def observe(core, n, seed, *args):
        seen.append((n, seed))
        return source(core, n, seed, *args)

    monkeypatch.setattr(core, "frame_shots", observe)
    monkeypatch.setattr(ff, "_draw_seed", lambda: 711)
    # Include the call that first has enough shots for a table.
    packed_calls = []

    class Packed:
        def __bool__(self):
            packed_calls.append(len(seen))
            return True

    for n in (64, 129, 3, 512):
        det, obs = api.sample_detectors(n, dtype="auto", bit_packed=Packed())
        assert det.shape == obs.shape == (n, 1)
    assert seen == [(64, 711), (129, 711), (3, 711), (512, 711)]
    assert packed_calls == [0, 1, 2, 3]


@native_only
@needs_generator
def test_replay_truthy_edit_and_generator_replacement(monkeypatch):
    """Validate the live circuit and both random streams after a packed argument edits the program."""
    import pickle

    monkeypatch.setattr(_streams, "EVENTS", True)

    def run():
        random.seed(112)
        generators = [np.random.MT19937(37), np.random.PCG64(46)]
        np.random.set_bit_generator(generators[0])
        circuits = [from_stim(TEXT + "DETECTOR rec[-1]\n" * k, dimension=2) for k in (0, 8)]
        api = Program(circuits[0])
        calls = []
        results = []

        class Switch:
            def __bool__(self):
                calls.append(i)
                api.circuits[0] = circuits[i % 2]
                np.random.set_bit_generator(generators[i % 2])
                return True

        for i, n in enumerate((64, 1, 65, 64, 128, 191, 3, 64)):
            det, obs = api.sample_detectors(n, dtype="auto", bit_packed=Switch())
            assert det.shape == (n, 1 + i % 2)
            assert obs.shape == (n, 1)
            states = tuple(pickle.dumps(g.state) for g in generators)
            results.append((det.tobytes(), obs.tobytes(), states, random.getstate()))
        assert calls == list(range(8))
        return results, outcomes(api)

    original = np.random.get_bit_generator()
    saved = random.getstate()
    try:
        actual = run()
        monkeypatch.setattr(core, "repeat_text", lambda *args: None)
        assert actual == run()
    finally:
        np.random.set_bit_generator(original)
        random.setstate(saved)
