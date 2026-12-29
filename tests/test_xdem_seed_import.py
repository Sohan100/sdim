"""A factory or seed constructor replaced before reader import must remain live."""
import importlib.util
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "XdemShots"), reason="needs native reader and axes")
TEXT = """xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1
axis Q0 img D0 gauge g0
error(1) rot +Q0
"""


def _copy(patch):
    spec = importlib.util.spec_from_file_location("sdim._xdem_before_import", mx.__file__)
    other = importlib.util.module_from_spec(spec)
    patch.setitem(sys.modules, spec.name, other)
    spec.loader.exec_module(other)
    return other


@pytest.mark.parametrize("name", ["default_rng", "SeedSequence"])
def test_preimport_override_reaches_every_draw(monkeypatch, name):
    original = getattr(np.random, name)

    class StopHere(RuntimeError):
        pass

    class Sequence:
        def __new__(cls, *args, **kwargs):
            if kwargs.get("spawn_key") == (1,):
                raise StopHere("coin child")
            return original(*args, **kwargs)

    def factory(seed=None):
        if getattr(seed, "spawn_key", ()) == (0,):
            raise StopHere("hit child")
        return original(seed)

    replacement = Sequence if name == "SeedSequence" else factory
    with monkeypatch.context() as patch:
        patch.setattr(np.random, name, replacement)
        other = _copy(patch)
        for n in (1, 32, 1025):
            for packed in (False, True):
                for opts in ({}, {"threads": 1}):
                    model = other.read_xdem(TEXT)
                    assert "_flat" in vars(model)
                    with pytest.raises(StopHere):
                        model.sample(n, seed=47, bit_packed=packed, **opts)
        assert other._replaced()
    # No replacement is retained by the reader bindings when restored.
    assert not other._replaced()
    model = other.read_xdem(TEXT)
    actual = model.sample(32, seed=47, bit_packed=True)
    expected = mx.read_xdem(TEXT).sample(32, seed=47, bit_packed=True)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    with monkeypatch.context() as patch:
        patch.setattr(np.random, name, replacement)
        with pytest.raises(StopHere):
            model.sample(32, seed=47, bit_packed=True)


def test_only_coin_child_can_change_after_first_import(monkeypatch):
    # The only line always fires. Changing its child-1 seed therefore
    # produces exactly the next seed's output even though child 0 is unchanged.
    original = np.random.SeedSequence
    before = mx.read_xdem(TEXT).sample(1025, seed=47)[0]
    after = mx.read_xdem(TEXT).sample(1025, seed=48)[0]
    assert (before != after).any()

    class Alternate:
        def __new__(cls, entropy=None, **kwargs):
            if kwargs.get("spawn_key") == (1,):
                entropy += 1
            return original(entropy, **kwargs)

    monkeypatch.setattr(np.random, "SeedSequence", Alternate)
    other = _copy(monkeypatch)
    for n in (32, 257, 1024, 1025):
        for packed in (False, True):
            model = other.read_xdem(TEXT)
            rows = model.sample(n, seed=47, bit_packed=packed)[0]
            # There is exactly one readout bit, so its packed byte is identical.
            np.testing.assert_array_equal(rows, after[:n])
