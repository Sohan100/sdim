"""Private short xDEM batches against NumPy's draws and the scalar axis law."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = getattr(_backend._native(), "XdemShots", None)
pytestmark = pytest.mark.skipif(not hasattr(_NATIVE, "_draw_packed"), reason="needs native short packed draws")

_PLAIN = """error(0) D2 L0
error(1) D0 D8 L5
error(0.012) D2 D64 L1
error(0.985) D9 D128 L8
error(0.026) D7 D128 L7
"""
_EXT = """xdem 1 detectors 9 observables 2 gauge 2 hidden 0 tc 5
axis Q0 sign - img D0 D8 L0 gauge g0
axis Q1 img D1 L1 gauge g1
error(0) D2 x Q1
error(1) D5 rot +Q0
error(0.013) D4 L1 x Q0 Q1 rot -Q1
error(0.986) D7 x Q0 rot +Q1 late -Q0
error(0.024) D3 L0
"""
_NO_OBS = """xdem 1 detectors 3 observables 0 gauge 1 hidden 0 tc 3
axis Q0 img D0 D2 gauge g0
error(1) rot +Q0
error(0.017) D1 x Q0
error(0.981) D0
"""
_NO_DETS = "error(0.011) L0\nerror(0.979) L8\n"


def _check(got, expected):
    assert len(got) == len(expected)
    for a, b in zip(got[:2], expected[:2]):
        assert a.dtype == b.dtype == np.uint8 and a.shape == b.shape
        np.testing.assert_array_equal(a, b)
    assert got[2:] == expected[2:]


def _reference(model, n, seed):
    """Draw every count, then every initial ID, then redo each colliding line once."""
    def child(*key):
        return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))

    rng = child(0)
    counts = rng.binomial(n, np.asarray([line.p for line in model.lines]))
    ids = rng.integers(0, n, int(counts.sum()), dtype=np.int64)
    fired = [[] for _ in range(n)]
    start = 0
    for i, k in enumerate(counts.tolist()):
        row = ids[start:start + k]
        if len(set(row)) != k:
            row = rng.choice(n, size=k, replace=False)
        for shot in row:
            fired[shot].append(i)
        start += k

    # Scalar laws in shot order, with one contiguous byte draw per 256-shot block.
    nd, no = model.num_detectors, model.num_observables
    outcomes = []
    for start in range(0, n, 256):
        laws = [model._law_bits(row) for row in fired[start:start + 256]]
        count = sum(len(coins) for _, coins in laws)
        bits = iter(child(1, start // 256).integers(0, 2, size=count, dtype=np.uint8))
        for value, coins in laws:
            for mask in coins:
                if next(bits):
                    value ^= mask
            outcomes.append(int(value))

    def packed(offset, width):
        size = (width + 7) // 8
        mask = (1 << width) - 1
        data = b"".join(((v >> offset) & mask).to_bytes(size, "little") for v in outcomes)
        return np.frombuffer(data, np.uint8).reshape(n, size)

    return packed(0, nd), packed(nd, no)


@pytest.mark.parametrize("text", [_PLAIN, _EXT, _NO_OBS, _NO_DETS], ids=["dem", "axes", "no-obs", "no-dets"])
def test_short_rows_match_scalar_axis_law(text, monkeypatch):
    model, reference = mx.read_xdem(text), mx.read_xdem(text)
    nd, no = reference.num_detectors, reference.num_observables
    rates = reference._arrays()[0]
    draw = _NATIVE(*reference._kernel_tables(), nd + no)
    for n, seed in ((2, 0), (31, 734), (32, 1 << 32), (255, 5), (256, 4), (257, 7),
                    (513, 99), (1024, 2**64 - 1)):
        expected = _reference(reference, n, seed)
        direct = tuple(np.full(a.shape, 0xA5, np.uint8) for a in expected)
        assert draw._draw_packed(seed, rates, nd, *direct, "scalar")
        _check(direct, expected)
        _check(model.sample(n, seed=seed, bit_packed=True, threads=1 if n % 2 else None), expected)
        assert "_short_plan" in vars(model)
        assert "lines" not in vars(model)
        if reference.num_axes:
            assert "axes" not in vars(model)
    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemModel, "_as_read", lambda *_: None)
        _check(reference.sample(n, seed=seed, bit_packed=True), expected)


@pytest.mark.parametrize("n, seed", [(1025, 11), (2049, 2**32), (4096, 2**64-1)])
def test_dense_medium_scalar_coins_across_blocks(n, seed):
    model = mx.read_xdem(_EXT)
    expected = _reference(mx.read_xdem(_EXT), n, seed)
    dense = model.sample(n, seed=seed, threads=1 if n % 2 else None)
    assert (dense[0] <= 1).all() and (dense[1] <= 1).all()
    _check(tuple(np.packbits(a, axis=1, bitorder="little") for a in dense), expected)
    # The original packed path still handles the same seed, including
    # the first shot of a partial fifth or ninth coin block.
    _check(model.sample(n, seed=seed, bit_packed=True), expected)


def test_short_mean_limit_and_close_cdf_restart_from_seed():
    n, seed = 1024, 33
    draw = _NATIVE(*mx.read_xdem("error(0) D0 L0\n")._kernel_tables(), 2)
    rows = np.full((n, 1), 0xA5, np.uint8), np.full((n, 1), 0x5A, np.uint8)
    u = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,))).random()
    lo, hi = 0., 29 / n
    for _ in range(64):
        p = (lo + hi) / 2
        if (1 - p)**(n - 1) * (1 + (n - 1) * p) > u:
            lo = p
        else:
            hi = p
    # First and second CDF boundaries, the cutoff on both sides, and BTPE.
    for p in (1 - u**(1 / n), lo, 30 / n, 1 - 30 / n, .08156548110369671, -0.01, 1.01, np.nan):
        assert not draw._draw_packed(seed, np.array([p]), 1, *rows, "scalar")
        assert (rows[0] == 0xA5).all() and (rows[1] == 0x5A).all()
        if 0 <= p <= 1:
            text = f"error({p:.17g}) D0 L0\n"
            got = mx.read_xdem(text).sample(n, seed=seed, bit_packed=True)
            _check(got, _reference(mx.read_xdem(text), n, seed))
    for p in (np.nextafter(30 / n, 0.), np.nextafter(1 - 30 / n, 1.), .05):
        assert draw._draw_packed(seed, np.array([p]), 1, *rows, "scalar")
        _check(rows, _reference(mx.read_xdem(f"error({p:.17g}) D0 L0\n"), n, seed))


def test_short_direct_checks_sizes_and_aliases_before_touching_outputs():
    draw = _NATIVE(*mx.read_xdem("error(0.1) D0 L0\n")._kernel_tables(), 2)
    p = np.array([0.1])
    d, o = np.full((8, 1), 0x55, np.uint8), np.full((8, 1), 0xAA, np.uint8)
    shared = p.view(np.uint8).reshape(8, 1)
    for args in ((p[:0], 1, d, o), (p, -1, d, o), (p, 3, d, o), (p, 1, d, o[:-1]),
                 (p, 1, d, d), (p, 1, shared, o), (p, 1, d, shared)):
        with pytest.raises(ValueError):
            draw._draw_packed(0, *args, "scalar")
        assert p[0] == 0.1 and (d == 0x55).all() and (o == 0xAA).all()
    for n in (0, 1, 1025):
        a, b = np.full((n, 1), 3, np.uint8), np.full((n, 1), 4, np.uint8)
        assert not draw._draw_packed(0, p, 1, a, b, "scalar")
        assert (a == 3).all() and (b == 4).all()


@pytest.mark.parametrize("field", ["axes", "lines"])
def test_edit_after_short_draw_invalidates_plan(field):
    model = mx.read_xdem(_EXT)
    before = model.sample(257, seed=7, bit_packed=True)
    assert "_short_plan" in vars(model)
    if field == "axes":
        model.axes[0].img = frozenset({4})
    else:
        model.lines[1].targets = frozenset({4})
    assert mx._packed_plan(model) is None
    after = model.sample(257, seed=7, bit_packed=True)
    assert not np.array_equal(after[0], before[0])
    _check(after, _reference(model, 257, 7))


def test_short_plan_not_pickled_and_replaced_draw_hook_seen(monkeypatch):
    model = mx.read_xdem(_EXT)
    expected = model.sample(257, seed=7, bit_packed=True)
    assert "_short_plan" in vars(model)
    called = []
    original = mx._fired

    def watch(*args, **kwargs):
        called.append(True)
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(mx, "_fired", watch)
        _check(model.sample(257, seed=7, bit_packed=True), expected)
    assert called
    restored = pickle.loads(pickle.dumps(model))
    assert "_short_plan" not in vars(restored)
    _check(restored.sample(257, seed=7, bit_packed=True), expected)


def test_short_ineligible_calls_match_original_path(monkeypatch):
    # An ordinary batch may share the compiled tables, but must still draw
    # with the original seed, caller options and NumPy generator.
    plan = mx._packed_plan

    def no_short(model):
        ready = plan(model)
        if ready is not None:
            draw, flat = ready
            return SimpleNamespace(draw=draw.draw), flat

    monkeypatch.setattr(mx, "_packed_plan", no_short)
    for options in ({"seed": 2**64}, {"seed": np.uint64(7)}, {"seed": np.random.SeedSequence(7, spawn_key=(5,))},
                    {"threads": 2}, {"threads": np.int64(1)}, {"postselect": [0]}, {"bit_packed": False},
                    {"shots": 1025}, {"shots": np.int64(257)}):
        args = dict(shots=257, seed=7, bit_packed=True)
        args.update(options)
        model, other = mx.read_xdem(_EXT), mx.read_xdem(_EXT)
        got = model.sample(**args)
        with monkeypatch.context() as patch:
            patch.setattr(mx.XdemModel, "_as_read", lambda *_: None)
            _check(got, other.sample(**args))
