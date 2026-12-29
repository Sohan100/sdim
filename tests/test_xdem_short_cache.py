"""Short xDEM inversion reuse under changing rates, shot counts and simultaneous draws."""

from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import weakref

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = getattr(_backend._native(), "XdemShots", None)
pytestmark = pytest.mark.skipif(not hasattr(_NATIVE, "_draw_packed"), reason="needs native short batches")


def _source(lines):
    text = "".join(f"error(0.001) D{i % 8}\n" for i in range(lines))
    return _NATIVE(*mx.read_xdem(text)._kernel_tables(), 8)


def _rates(lines):
    return np.resize([0.00013338669987620713, 0.0002, 0.00040005335705126907, 0.001], lines)


def _reference(p, shots, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    counts = rng.binomial(shots, p)
    ends = np.cumsum(counts)
    hits = rng.integers(shots, size=int(ends[-1]), dtype=np.int64)
    for i in np.flatnonzero(counts > 1):
        row = hits[ends[i] - counts[i]:ends[i]]
        if len(set(row)) < len(row):
            row[:] = rng.choice(shots, size=len(row), replace=False)
    masks = np.repeat((1 << (np.arange(len(p)) % 8)).astype(np.uint8), counts)
    expected = np.zeros((shots, 1), np.uint8)
    np.bitwise_xor.at(expected[:, 0], hits, masks)
    return expected


def _check(draw, p, shots, seed, *, decline=False):
    d = np.full((shots, 1), 0xA5, np.uint8)
    o = np.empty((shots, 0), np.uint8)
    accepted = draw._draw_packed(seed, p, 8, d, o, "scalar")
    if decline:
        assert not accepted and (d == 0xA5).all()
    else:
        assert accepted
        np.testing.assert_array_equal(d, _reference(p, shots, seed))
    return weakref.ref(d), weakref.ref(o)


@pytest.mark.parametrize("lines", [127, 128, 471, 3243, 4096, 4097])
def test_short_inversion_reuse_is_exact_across_the_size_limits(lines):
    draw = _source(lines)
    rates = _rates(lines)
    for shots in (32, 257, 1024, 32):
        for seed in (0, 42, 2**64 - 1):
            _check(draw, rates, shots, seed)
    _check(draw, rates.copy(), 32, 997)


def test_same_readonly_view_after_owner_edits_and_deferred_replay():
    draw = _source(471)
    rates = _rates(471)
    p = rates.view()
    p.flags.writeable = False
    _check(draw, p, 256, 0)
    for index in (0, len(p) // 2, -1):
        for value in (0.078125, 0., 1., .999, .003):
            rates[index] = value
            _check(draw, p, 256, 3)
        for value in (np.nan, -1., 30 / 256):
            rates[index] = value
            _check(draw, p, 256, 3, decline=True)
        rates[index] = 0.002
        _check(draw, p, 256, 3)
    # Only the second seed sits on the first count's CDF boundary.
    u = np.random.default_rng(np.random.SeedSequence(37, spawn_key=(0,))).random()
    rates[0] = 1 - u**(1 / 256)
    _check(draw, p, 256, 3)
    _check(draw, p, 256, 37, decline=True)
    refs = _check(draw, p, 256, 3) + (weakref.ref(rates), weakref.ref(p))
    del p, rates
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_short_inversions_do_not_cross_draws():
    draw = _source(471)
    rates = [_rates(471) * scale for scale in (1., 2., .5)]

    def trial(i):
        _check(draw, rates[i % 3], (32, 257, 256, 1024)[i % 4], i)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(trial, range(24)))


@pytest.mark.parametrize("name", ["code_switching_rate_noobs", "cultivation_d3_rate", "color5_cultivation"])
def test_repeated_file_batches_reach_the_same_short_plan(name, monkeypatch):
    path = Path(__file__).parent / "testdata" / "xtim" / "xdem" / (name + ".xdem")
    model = mx.XdemModel.from_file(path, sampler_only=True)
    plan = mx._packed_plan
    calls = []

    def watch(obj):
        draw, flat = plan(obj)

        class Trace:
            def _draw_packed(self, *args):
                ok = draw._draw_packed(*args)
                calls.append((draw, ok))
                return ok

        return Trace(), flat

    monkeypatch.setattr(mx, "_packed_plan", watch)
    for shots in (32, 1024, 32):
        args = dict(seed=765, threads=1, bit_packed=True)
        before = model.sample(shots, **args)
        after = model.sample(shots, **args)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
    assert len(calls) == 6 and all(ok and draw is calls[0][0] for draw, ok in calls)
