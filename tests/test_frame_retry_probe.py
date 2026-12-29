"""The first frame table on a reused text takes one draw seed, including noise that needs a plan."""


import numpy as np
import pytest

from sdim import Program, _circuit_core as core, _frame_forward as ff, _streams
from sdim.stim_io import from_stim

from .test_frame_small import native_only, needs_generator
from .test_frame_forward_program import seeded


@native_only
@needs_generator
@pytest.mark.parametrize("prob,needs_plan", [(0.01, False), (0.33, True)])
def test_text_frame_native_retry_at_table_threshold(prob, needs_plan, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    text = f"""R 0 1
H 0
CX 0 1
X_ERROR({prob}) 1
M 0 1
DETECTOR rec[-1] rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
"""
    # The qubit flip rate for p=0.33 exceeds the plain reader's 127-bit bound.
    assert (ff._plain_rate("f", prob, 2) is False) == needs_plan
    seeded(602)
    api = Program(from_stim(text, dimension=2))
    for _ in range(2):
        api.sample_detectors(64, dtype="auto")
    store = ff.operations_of(api.circuits[0])
    read, (original, objects, known) = store.unread
    ready = core._plan_of(original, objects, True)
    assert ready is not None
    seeds = (317, 318, 319)
    want = [core.frame_shots(core.core_of_text(text, 2), 64, s, "auto", (), True, True) for s in seeds]
    observed = []
    facts, isa = core._facts, core._backend.native_isa

    class Watch:
        def __getattr__(self, name):
            return getattr(original, name)

        def frame_shots(self, shots, seed, dtype, item, params, kernel, plan, expected):
            # Forward every argument unchanged. Only the native reader can decline.
            if plan is not None:
                assert plan is ready.native and expected == ready.expected
            result = original.frame_shots(shots, seed, dtype, item, params, kernel, plan, expected)
            assert result is False or type(result) is tuple
            observed.append((seed, plan is not None, result is False))
            return result

    def draw():
        observed.append("seed")
        monkeypatch.setattr(core, "_facts", lambda *a: observed.append("facts") or facts(*a))
        monkeypatch.setattr(core._backend, "native_isa", lambda: observed.append("isa") or isa())
        return selected

    store.unread = read, (Watch(), objects, known)
    monkeypatch.setattr(ff, "_draw_seed", draw)
    monkeypatch.setattr(core, "_plan_of", lambda *a: observed.append("plan") or ready)
    monkeypatch.setattr(api, "_reference_seed", lambda: observed.append("reference") or 39)
    # The third call ends below the threshold. The fourth reaches it. The fifth reuses its table.
    for i, selected in enumerate(seeds):
        observed.clear()
        got = api.sample_detectors(64, dtype="auto", bit_packed=True)
        assert len(got) == 2
        for actual, reference in zip(got, want[i], strict=True):
            assert actual.dtype == reference.dtype and np.array_equal(actual, reference)
        decline = bool(i == 1 and needs_plan)
        expected = ["seed", "facts", "isa", (selected, False, decline)]
        if decline:
            expected.extend(["plan", "isa", (selected, True, False)])
        assert observed == expected + ["reference"]


@native_only
def test_unavailable_native_shots_do_not_request_a_plan(monkeypatch):
    # An unavailable operation is different from a reader requesting a Python plan.
    attempts = []

    class Unavailable:
        dimension = 2

        def frame_shots(self, shots, seed, dtype, item, params, kernel, plan, expected):
            attempts.append((shots, seed, plan))
            return None

    monkeypatch.setattr(core, "_plan_of", lambda *a: pytest.fail("preparing an unavailable operation"))
    assert core.frame_shots(Unavailable(), 64, 317) is None
    assert attempts == [(64, 317, None)]
