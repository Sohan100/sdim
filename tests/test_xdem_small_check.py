"""The one draw that decides whether batches of at most 1,024 shots may replay NumPy's stream."""
import importlib.util
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "XdemShots"), reason="requires the native sampler")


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
    # One shot of each redraw is another.
    hits = method(n, size=size, replace=replace)
    if size == n:
        return hits
    hits[0] = next(k for k in range(n) if k not in hits)
    return hits


def _full_line(how):
    """Another way to draw all shots, which gives the same set and takes another number of words."""
    def change(rng, method, n, size, replace):
        if size < n:
            return method(n, size=size, replace=replace)
        return np.arange(n) if how == "nothing" else rng.permutation(n)
    return change


def _tail_shuffle(rng, method, n, size, replace):
    # What NumPy does above 10,000 shots, from 1,001 on.
    if n <= 1000 or size <= n // 50:
        return method(n, size=size, replace=replace)
    shots = np.arange(n)
    for i in range(n - 1, n - size - 1, -1):
        j = rng.integers(0, i + 1)
        shots[[i, j]] = shots[[j, i]]
    return shots[n - size:]


def test_the_installed_numpy_passes_with_both_constructors(monkeypatch):
    make = NATIVE.XdemShots
    assert mx._small_compatible(make)

    class Older:
        XdemShots = make

    monkeypatch.setattr(mx, "_native", lambda: Older)
    assert mx._small_compatible(make)


def _draws(n, seed, rates):
    """The hits that NumPy gives each line at first, and the lines that it draws again."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(0,))))
    counts = rng.binomial(n, np.array(rates))
    shots = rng.integers(0, n, size=int(counts.sum()), dtype=np.int64)
    return counts, [np.unique(hits).size < hits.size for hits in np.split(shots, np.cumsum(counts)[:-1])]


def test_the_cases_reach_what_their_comment_says():
    (n, seed, rates), (most, word, _) = mx._SMALL_CASES
    counts, again = _draws(n, seed, rates)
    p = np.array(rates)
    small, large = np.minimum(p, 1 - p) * n < 30, np.minimum(p, 1 - p) * n > 30
    assert seed >= 2 ** 63 and counts.sum() % 2 == 1
    assert p[0] == 1 and again[0] and any(again[1:]) and 0 in p
    assert (large & (p > .5)).any() and (large & (p <= .5)).any()
    assert (small & (p > .5) & (p < 1) & (counts < n)).any() and (small & (p < .5) & (counts > 1)).any()
    assert any(count > 1 and not twice for count, twice in zip(counts, again))
    assert most == 1024 and word < 2 ** 32 and all(_draws(*mx._SMALL_CASES[1])[1])


@pytest.mark.parametrize("name,change", [
    ("binomial", _older),
    *[("binomial", lambda *a, line=line, **k: _one_more(*a, line=line, **k)) for line in range(8)],
    ("integers", lambda rng, method, *a, size, dtype: method(*a, size=size, dtype=np.int32)[::-1].astype(dtype)),
    ("integers", lambda rng, method, *a, **k: (method(*a, **k) + 1) % a[1]),
    ("choice", _swapped),
    ("choice", lambda rng, method, *a, **k: (method(*a, **k), rng.random())[0]),
    ("choice", lambda rng, method, n, size, replace: rng.permutation(n)[:size]),
    ("choice", _full_line("nothing")),
    ("choice", _full_line("permutation")),
    ("choice", _tail_shuffle),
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
