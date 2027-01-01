"""The first draw on an open flat store never needs the folded-object dispatch."""

import random

import numpy as np
import pytest

from sdim import Program, _frame_forward as forward, _streams
from sdim.circuit import operations_of

from .test_frame_forward_program import outcomes, seeded
from .test_frame_small import native_only, needs_generator, plain_circuit, same


def _draw(q, shots, packed, seed):
    seeded(seed)
    circuit = plain_circuit(q, seed)
    store = operations_of(circuit)
    assert not store.closed and store.unread is None and not store.folded
    program = Program(circuit)
    rows = program.sample_detectors(shots, dtype="auto", bit_packed=packed)
    continuation = np.random.bytes(29), random.getrandbits(129)
    return rows, continuation, program


@native_only
@needs_generator
@pytest.mark.parametrize("q,packed", [(2, False), (2, True), (3, False), (257, False), (65537, False)])
@pytest.mark.parametrize("shots", [1, 16, 63])
def test_open_store_does_not_load_block_engine(q, shots, packed, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    seed = 251 + shots

    def unnecessary():
        raise AssertionError("a flat store does not require the folded block engine")

    with monkeypatch.context() as guard:
        guard.setattr(forward, "_circuit_core", unnecessary)
        got, after, program = _draw(q, shots, packed, seed)
    # The stream with chunk_size set bypasses the entire few_detectors path.
    seeded(seed)
    other = Program(plain_circuit(q, seed))
    want = other.sample_detectors(shots, chunk_size=shots, dtype="auto", bit_packed=packed)
    assert after == (np.random.bytes(29), random.getrandbits(129))
    assert same(got, want)
    assert outcomes(program) == outcomes(other)


@pytest.mark.parametrize("method", ["uniform", "randint", "random", "getrandbits"])
def test_replaced_draw_before_first_object_import(method, monkeypatch):
    """A method patched while the object engine was idle is still a replacement."""
    import importlib.util
    from sdim import _circuit_core

    spec = importlib.util.spec_from_file_location("sdim._first_frame_object", _circuit_core.__file__)
    fresh = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setattr(random, method, lambda *args: 0)
        spec.loader.exec_module(fresh)
        assert not fresh._own_generators()
    assert fresh._own_generators() == _circuit_core._own_generators()


@pytest.mark.parametrize("module,method", [
    (random, "random"), (random, "uniform"), (random, "randint"), (random, "getrandbits"),
    (np.random, "uniform"), (np.random, "randint"),
])
def test_stock_draw_rebinding_and_replacement(module, method, monkeypatch):
    import importlib.util
    from types import MethodType
    from sdim import _circuit_core as core

    own = random._inst if module is random else np.random.mtrand._rand
    other = random.Random(31) if module is random else np.random.RandomState(31)
    stock = getattr(own, method)
    assert core._same_draw(getattr(module, method), stock)
    assert core._same_draw(getattr(own, method), stock)
    assert not core._same_draw(getattr(other, method), stock)

    class Hook:
        def __eq__(self, other):
            pytest.fail("a replacement drawing hook must not be compared by value")

        def __call__(self, *args, **kwargs):
            pytest.fail("a stock check must not consume a draw")

    for replacement in (Hook(), MethodType(Hook(), own)):
        assert not core._same_draw(replacement, stock)
        with monkeypatch.context() as patch:
            patch.setattr(module, method, replacement)
            assert not core._own_generators()
            spec = importlib.util.spec_from_file_location("sdim._first_frame_object", core.__file__)
            fresh = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fresh)
            assert not fresh._own_generators()
        assert fresh._own_generators() == core._own_generators()


def test_stock_draw_builtins_check_receiver_and_method():
    from sdim import _circuit_core as core

    # Each attribute read returns a new wrapper. A method of the same receiver can still differ.
    assert core._same_draw(random._inst.random, random._inst.random)
    assert not core._same_draw(random._inst.getrandbits, random._inst.random)
    assert not core._same_draw(random._inst.uniform, random._inst.randint)
    assert not core._same_draw(np.random.uniform, np.random.randint)
