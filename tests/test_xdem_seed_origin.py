"""Constructor aliases must preserve the payload and side effects of a changed parent."""
import importlib.util
import sys

import numpy as np
import pytest

from sdim import _magic_xdem as mx


TEXT = "error(0.4) D0 L0\nerror(0.3) D8\n"


def _reload(patch):
    spec = importlib.util.spec_from_file_location("sdim._guard_before_import", mx.__file__)
    other = importlib.util.module_from_spec(spec)
    patch.setitem(sys.modules, spec.name, other)
    spec.loader.exec_module(other)
    return other


@pytest.mark.parametrize("before", [True, False])
def test_two_seed_aliases_preserve_parent_effect(monkeypatch, before):
    original = np.random.SeedSequence
    expected = mx.read_xdem(TEXT).sample(4097, seed=19, bit_packed=True)
    events = []

    class SeedSequence:
        def __new__(cls, entropy, **kwargs):
            events.append((entropy, kwargs))
            return original(entropy if kwargs else entropy + 2, **kwargs)

    # Even a replacement with the expected names can remap the parent.
    SeedSequence.__module__ = original.__module__
    other = None if before else _reload(monkeypatch)
    monkeypatch.setattr(np.random, "SeedSequence", SeedSequence)
    monkeypatch.setattr(np.random.bit_generator, "SeedSequence", SeedSequence)
    if before:
        other = _reload(monkeypatch)
    else:
        monkeypatch.setattr(other, "_SEED_SEQUENCE", SeedSequence)
    model = other.read_xdem(TEXT)
    for n in (1, 32, 1025, 4097):
        events.clear()
        actual = model.sample(n, seed=17, bit_packed=True)
        assert events == [(17, {}), (19, {"spawn_key": (0,)})]
        if n == 4097:
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)


def test_stock_constructor_keeps_optimized_reader_eligible():
    assert mx._SEED_SEQUENCE is np.random.SeedSequence and not mx._replaced()
