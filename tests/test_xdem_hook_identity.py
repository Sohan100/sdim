"""A replacement can claim equality, raise or have no usable truth value."""

import numpy as np
import pytest

from sdim import _magic_xdem as mx


@pytest.mark.parametrize("owner,name", [
    (mx, "XdemLine"), (mx.XdemLine, "__init__"), (mx, "XdemAxis"), (mx.XdemAxis, "__init__"),
    (mx, "XdemModel"), (mx.XdemModel, "__init__"), (mx, "_LineTable"), (mx, "_Reader"),
    (mx._Reader, "handle"), (mx, "_fired"), (mx, "_half_weight_solution"), (mx.XdemModel, "_law_bits"),
    (mx.XdemModel, "_composite"), (mx.XdemModel, "_bitsets"), (mx.XdemModel, "_arrays"),
    (np.random, "default_rng"), (np.random, "SeedSequence"),
])
@pytest.mark.parametrize("lies", [False, True])
def test_hook_identity(monkeypatch, owner, name, lies):
    class Replacement:
        def __eq__(self, other):
            if lies:
                return True
            raise AssertionError("a hook was compared by value")

        def __call__(self, *args, **kwargs):
            raise AssertionError("a hook was invoked")

    plain = any(getattr(owner, name) is item for item in mx._PLAIN)
    monkeypatch.setattr(owner, name, Replacement())
    if plain:
        assert not mx._unhooked()
    else:
        assert mx._replaced()


@pytest.mark.parametrize("shots", [32, 1024])
def test_compact_draw_respects_new_hook_after_warmup(tmp_path, monkeypatch, shots):
    path = tmp_path / "plain.xdem"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 128\n"
                    + "error(0.001) D0 D72 L0\nerror(0.003) D7 L8\n" * 64)
    model = mx.XdemModel.from_file(path, sampler_only=True)
    want = model.sample(shots, seed=23, bit_packed=True)
    model.sample(shots, seed=43, bit_packed=True)
    calls = []
    original = mx._fired

    class Draw:
        def __eq__(self, other):
            raise AssertionError("a hook was compared by value")

        def __call__(self, rng, n, p, *, ranges=False):
            calls.append(n)
            return original(rng, n, p, ranges=ranges)

    monkeypatch.setattr(mx, "_fired", Draw())
    got = model.sample(shots, seed=23, bit_packed=True)
    assert calls == [shots]
    for actual, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(actual, expected)
