"""Bounded dense batches beyond 1024. Keep the public and private packed limits separate."""
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xdem_draw_dense"),
                                reason="requires the native dense reader")


def _plan(p, columns):
    offsets = np.arange(len(p)+1, dtype=np.int64)
    targets = np.arange(len(p), dtype=np.int64) % columns
    return NATIVE._xdem_short_plan(p, offsets, targets, None, b"", columns, 0, 0)


def _independent(n, p, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    counts = rng.binomial(n, p)
    rows = rng.integers(0, n, size=int(counts.sum()), dtype=np.int64)
    result = np.zeros((n, len(p)), dtype=np.uint8)
    at = 0
    for column, count in enumerate(counts.tolist()):
        selected = rows[at:at+count]
        if len(set(selected)) != count:
            selected = rng.choice(n, size=count, replace=False)
        result[selected, column] = 1
        at += count
    return result


@pytest.mark.parametrize("n", [1025, 1537, 2048, 3073, 4095, 4096])
def test_medium_mixed_counts_collisions_and_legacy_numpy(n):
    p = np.array([0., 1., 0.003, .01, 0.125, 0.25, .5, 0.749, .998])
    plan = _plan(p, len(p))
    accepted = 0
    for seed in (0, 19, 2**32, 2**64-1):
        rows = np.full((n, len(p)), 0xa5, dtype=np.uint8)
        if plan._draw_dense(seed, p, rows, "scalar"):
            accepted += 1
            np.testing.assert_array_equal(rows, _independent(n, p, seed))
        else:
            # An uncertain BTPE comparison must leave the caller's rows intact.
            assert (rows == 0xa5).all()
    assert accepted >= 3
    d = np.full((n, 2), 0x33, dtype=np.uint8)
    o = np.empty((n, 0), dtype=np.uint8)
    assert not plan._draw_packed(765, p, len(p), d, o, "scalar") and (d == 0x33).all()
    if hasattr(plan, "_fresh_packed"):
        assert plan._fresh_packed(765, p, len(p), n, "scalar", np.empty) is None


@pytest.mark.parametrize("count,prob,accept", [
    (256, 1., True), (257, 1., False), (4096, 0., True), (4097, 0., False),
])
def test_hit_and_line_bounds(count, prob, accept):
    # 256 lines times 4096 shots reaches the existing 1 << 20 hit limit exactly.
    p = np.full(count, prob, np.float64)
    plan = _plan(p, 1)
    rows = np.full((4096, 1), 0xa5, dtype=np.uint8)
    assert plan._draw_dense(47, p, rows, "scalar") is accept
    assert (rows == (0 if accept else 0xa5)).all()


def test_late_ambiguity_and_unaligned_rates_refuse_or_replay_cleanly():
    n = 4096
    p = np.ndarray((3,), dtype=np.float64, buffer=bytearray(25), offset=1)
    p[:] = 1., 0., 0.
    plan = _plan(p.copy(), len(p))
    dst = np.full((n, len(p)), 0xa5, dtype=np.uint8)
    for final in (30/n, 1-30/n, np.nan, -1., 1.01):
        p[-1] = final
        assert not plan._draw_dense(765, p, dst, "scalar")
        assert (dst == 0xa5).all()
    p[-1] = .001
    assert plan._draw_dense(765, p, dst, "scalar")
    np.testing.assert_array_equal(dst, _independent(n, p, 765))
    for n in (4097, 8192):
        dst = np.full((n, len(p)), 0x7b, dtype=np.uint8)
        assert not plan._draw_dense(765, p, dst, "scalar") and (dst == 0x7b).all()


def test_medium_requires_separate_probe_and_keeps_fallback(monkeypatch):
    # Simulate an incompatible extension or NumPy collision stream.
    class Incompatible:
        def __init__(self, *args):
            pass

        def _draw_dense(self, seed, p, out, isa):
            out.fill(0)
            return True

    assert not mx._short_compatible(Incompatible, np.__version__, True)
    if not hasattr(NATIVE, "_stock_xdem_same_bindings"):
        return
    model = mx.read_xdem("error(0.015) D0 L0\n")
    n, seed = 4096, 77
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_dense_rows", lambda *args: None)
        expected = model.sample(n, seed=seed)
    actual = model.sample(n, seed=seed)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_larger_marks_on_worker_stack():
    # Run only the bound native call on the worker. No compiler or imports.
    p = np.array([1., .005, .02])
    plan = _plan(p, len(p))
    dst = np.full((4096, len(p)), 0xa5, np.uint8)
    expected = _independent(4096, p, 31)
    prior = threading.stack_size()
    try:
        threading.stack_size(512 << 10)
    except (RuntimeError, ValueError):
        pytest.skip("runtime has no configurable worker stack")
    try:
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(plan._draw_dense, 31, p, dst, "scalar").result()
    finally:
        threading.stack_size(prior)
    np.testing.assert_array_equal(dst, expected)
