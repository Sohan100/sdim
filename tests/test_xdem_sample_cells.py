"""Short draws skip the general closures while fallback calls stay intact."""
import sys

import numpy as np
import pytest

from sdim import _magic_xdem as mx


@pytest.mark.skipif(sys.implementation.name != "cpython", reason="CPython closure cells")
def test_general_cells_are_absent_from_the_entry_point():
    assert not set(mx.XdemModel.sample.__code__.co_cellvars).intersection(
        {"apply_coins", "block_laws", "coin_bits", "draw_pool", "draw_subsets", "subset_counts"})


def test_fallback_receives_exact_caller_objects(monkeypatch):
    model = mx.read_xdem("error(0.125) D0 D1 L0\n")
    positional = (np.int64(3), np.random.SeedSequence(42), [1], np.int32(1), np.bool_(True))
    marker = object()

    def capture(self, *args):
        assert self is model
        assert len(args) == len(positional)
        assert all(a is b for a, b in zip(args, positional))
        return marker

    monkeypatch.setattr(mx.XdemModel, "_sample_general", capture)
    shots, seed, select, threads, packed = positional
    assert model.sample(shots, seed=seed, postselect=select, threads=threads, bit_packed=packed) is marker


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("select", [None, [0]])
def test_existing_subclass_method_does_not_intercept_sampling(packed, select):
    class Subclass(mx.XdemModel):
        def _sample_general(self, *args, **kwargs):
            pytest.fail("pre-existing subclass method acquired a new meaning")

    def make(cls):
        return cls(2, 1, lines=[mx.XdemLine(0.25, frozenset({0, 2})),
                                mx.XdemLine(0.125, frozenset({1}))])

    left, right = make(mx.XdemModel), make(Subclass)
    options = dict(seed=239, postselect=select, threads=1, bit_packed=packed)
    want = left.sample(17, **options)
    got = right.sample(17, **options)
    assert len(want) == len(got)
    for a, b in zip(want[:2], got[:2]):
        np.testing.assert_array_equal(a, b)
    assert want[2:] == got[2:]


@pytest.mark.parametrize("shots", [1, 32, 1024])
def test_public_short_draws_match_general_route(shots):
    text = "error(0.25) D0 D1 L0\nerror(0.125) D0\n"
    model = mx.read_xdem(text)
    control = mx.read_xdem(text)
    for seed in (0, 47, 2**64 - 1):
        want = control._sample_general(shots, seed, None, 1, True)
        got = model.sample(shots, seed=seed, threads=1, bit_packed=True)
        assert len(want) == len(got) == 2
        for a, b in zip(want, got):
            np.testing.assert_array_equal(a, b)
