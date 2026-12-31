"""The one draw that decides whether batches of at most 1,024 shots may replay NumPy's stream."""
import importlib.util
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "XdemShots"), reason="requires the native sampler")
N = 70


class _Changed:
    """NumPy's generator with one method replaced."""

    def __init__(self, bits, name, change):
        self._rng = np.random.Generator(bits)
        self._name, self._change = name, change

    def __getattr__(self, name):
        method = getattr(self._rng, name)
        if name != self._name:
            return method
        return lambda *args, **options: self._change(self._rng, method, *args, **options)


def _older(rng, method, n, p):
    # A generator that forgets the held half of a word after its binomial draws.
    counts = method(n, p)
    rng.random()
    return counts


def _one_more(rng, method, n, p, line):
    counts = method(n, p)
    counts[line] += 1 if counts[line] < n else -1
    return counts


def _swapped(rng, method, n, size, replace):
    # The same shots, except for the last redraw of all.
    hits = method(n, size=size, replace=replace)
    if size == N:
        return hits
    hits[0] = next(k for k in range(n) if k not in hits)
    return hits


def test_the_installed_numpy_passes_with_both_constructors(monkeypatch):
    make = NATIVE.XdemShots
    assert mx._small_compatible(make)

    class Older:
        XdemShots = make

    monkeypatch.setattr(mx, "_native", lambda: Older)
    assert mx._small_compatible(make)


def test_the_case_reaches_what_its_comment_says():
    p = np.array(mx._SMALL_RATES)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(mx._SMALL_SEED, spawn_key=(0,))))
    counts = rng.binomial(N, p)
    shots = rng.integers(0, N, size=int(counts.sum()), dtype=np.int64)
    again = [np.unique(hits).size < hits.size for hits in np.split(shots, np.cumsum(counts)[:-1])]
    small, large = np.minimum(p, 1 - p) * N < 30, np.minimum(p, 1 - p) * N > 30
    assert mx._SMALL_SEED >= 2 ** 63 and shots.size % 2 == 1
    assert {0., 1.} <= set(p) and (large & (p > .5)).any() and (large & (p <= .5)).any()
    assert (small & (p > .5) & (p < 1) & (counts < N)).any() and (small & (p < .5) & (counts > 1)).any()
    assert any(again) and any(count > 1 and not twice for count, twice in zip(counts, again))


@pytest.mark.parametrize("name,change", [
    ("binomial", _older),
    *[("binomial", lambda *a, line=line, **k: _one_more(*a, line=line, **k)) for line in range(8)],
    ("integers", lambda rng, method, *a, size, dtype: method(*a, size=size, dtype=np.int32)[::-1].astype(dtype)),
    ("integers", lambda rng, method, *a, **k: (method(*a, **k) + 1) % N),
    ("choice", _swapped),
    ("choice", lambda rng, method, *a, **k: (method(*a, **k), rng.random())[0]),
    ("choice", lambda rng, method, n, size, replace: rng.permutation(n)[:size]),
])
def test_a_changed_generator_is_refused(monkeypatch, name, change):
    monkeypatch.setattr(mx, "_GENERATOR", lambda bits: _Changed(bits, name, change))
    assert not mx._small_compatible(NATIVE.XdemShots)


def test_a_changed_seed_is_refused(monkeypatch):
    # The words of the seed without the zeros that stand between them and the spawn key.
    def bits(seq):
        words = [seq.entropy % 2 ** 32, seq.entropy >> 32, *seq.spawn_key]
        return np.random.PCG64(np.random.SeedSequence(words))

    monkeypatch.setattr(mx, "_PCG64", bits)
    assert not mx._small_compatible(NATIVE.XdemShots)


@pytest.mark.parametrize("fill", [None, 0, 255])
def test_a_changed_extension_is_refused(fill):
    class Draw:
        def __init__(self, *args):
            pass

        def _draw_packed(self, seed, p, nd, det, obs, isa):
            det.fill(fill or 0)
            return fill is not None

    assert not mx._small_compatible(Draw)
    assert not mx._short_compatible(Draw, np.__version__)


def test_a_refusal_keeps_the_rows(monkeypatch):
    """A process whose check fails samples the same rows through NumPy."""
    spec = importlib.util.spec_from_file_location("sdim._xdem_small_check", mx.__file__)
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, fresh)
    spec.loader.exec_module(fresh)
    text = "error(0.015) D0 L0\nerror(0.4) D1\nerror(0.7) D0 D2\n"
    model, other = fresh.read_xdem(text), mx.read_xdem(text)
    monkeypatch.setattr(fresh, "_small_compatible", lambda make: False)
    for n in (2, 3, 64, 333, 1024):
        for seed in (0, 7, 2 ** 32, 2 ** 64 - 1):
            for a, b in zip(model.sample(n, seed=seed, bit_packed=True), other.sample(n, seed=seed, bit_packed=True)):
                np.testing.assert_array_equal(a, b)
    assert "_short_plan" not in vars(model)
