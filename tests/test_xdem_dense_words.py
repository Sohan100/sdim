"""Independent XOR oracle for dense xDEM rows and the narrow writer limits."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xdem_draw_dense"), reason="needs native dense draws")


def _i64(values):
    return np.array(values, dtype=np.int64)


def _columns(lines):
    ptr, idx = [0], []
    for row in lines:
        idx.extend(row)
        ptr.append(len(idx))
    return _i64(ptr), _i64(idx)


def _oracle(n, p, seed, width, lines):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    counts = rng.binomial(n, p)
    hits = rng.integers(0, n, size=int(counts.sum()), dtype=np.int64)
    out = np.zeros((n, width), dtype=np.uint8)
    offset = 0
    for columns, count in zip(lines, counts.tolist(), strict=True):
        chosen = hits[offset:offset + count]
        if len(set(chosen)) != count:
            chosen = rng.choice(n, size=count, replace=False)
        for col in columns:
            out[chosen, col] ^= 1
        offset += count
    return out


def _check(plan, n, p, seed, width, lines, isa="scalar"):
    data = np.full(5 + n*width + 17, 0xa5, dtype=np.uint8)
    dst = data[5:-17].reshape(n, width)
    assert plan._draw_dense(seed, p, dst, isa)
    assert (data[:5] == 0xa5).all() and (data[-17:] == 0xa5).all()
    np.testing.assert_array_equal(dst, _oracle(n, p, seed, width, lines))
    return dst


@pytest.mark.parametrize("width", [1, 2, 7, 8, 9, 15, 16, 17, 21, 24, 25, 31, 32, 33])
def test_padding_high_bits_empty_rows_and_repeated_targets(width):
    # The general constructor allows repeated target IDs. Duplicates
    # cancel pairwise, even on the highest visible bit.
    high = width - 1
    lines = [[0, high, high], [high], list(range(width)), [0, 0], [], [high], [high]]
    ptr, idx = _columns(lines)
    zeros, empty = np.zeros(len(lines) + 1, np.int64), _i64([])
    words = np.zeros((0, 1), np.uint64)
    plan = NATIVE.XdemShots(ptr, idx, zeros, empty, empty, zeros, empty, words, words, empty, width)
    p = np.array([.001, .999, 1., .003, 0., .001, 1.])
    for n in (2, 7, 255, 256, 257, 1024, 1025, 3073, 4095, 4096):
        seed = 2**64-1 if n & 1 else n
        out = _check(plan, n, p, seed, width, lines)
        if n == 1024 and width > 1:
            nd = width - 1
            det = np.empty((n, (nd+7)//8), np.uint8)
            obs = np.empty((n, 1), np.uint8)
            assert plan._draw_packed(seed, p, nd, det, obs, "scalar")
            np.testing.assert_array_equal(det, np.packbits(out[:, :nd], axis=1, bitorder="little"))
            np.testing.assert_array_equal(obs, out[:, nd:])
    # A reused destination must be cleared even if there are no fired lines.
    p.fill(0.)
    assert not _check(plan, 4096, p, 7, width, lines).any()


@pytest.mark.parametrize("axes", [1, 64, 65, 128, 129, 256])
def test_folded_half_turns_across_all_axis_storage_widths(axes):
    width = 32
    lines = [[0], [15], [31]]
    ptr, idx = _columns(lines)
    image = np.zeros((axes, 1), np.uint64)
    image[-1, 0] = (1 << 31) | 1
    sign = np.ones(axes, np.int64)
    gauge = np.zeros_like(image)
    plan = NATIVE.XdemShots(ptr, idx, _i64([0, 1, 1, 2]), _i64([axes-1]*2), _i64([2, 2]),
                            _i64([0, 0, 1, 1]), _i64([axes-1]), image, gauge, sign, width)
    # Axis exponents equal to two are constant image shifts. An x field
    # cannot cause coins in the absence of any odd rotation.
    folded = [[31], [15], [0]]
    p = np.array([1., .001, .999])
    for isa in ("scalar", "avx2"):
        if isa == "scalar" or isa in _backend.native_supported_isas():
            _check(plan, 4096, p, 765, width, folded, isa)
            _check(plan, 1025, p, 0, width, folded, isa)


@pytest.mark.parametrize("n", [32, 1025, 4096])
def test_one_odd_axis_still_tosses_the_exact_coins(n):
    text = ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\n"
            "axis Q0 img D0 gauge g0\nerror(1) rot +Q0\n")
    m = mx.read_xdem(text)
    flat, gauge = vars(m)["_flat"]
    plan = NATIVE._xdem_short_plan(*flat, gauge)
    m._as_read = lambda _: None
    expected = m.sample(n, seed=47)[0]
    assert 0 < expected.sum() < n
    out = np.full_like(expected, 0xa5)
    assert plan._draw_dense(47, flat[0], out, "scalar")
    np.testing.assert_array_equal(out, expected)


def test_concurrent_narrow_draws_leave_independent_rows():
    p = np.array([.001, .002, 0., 1.])
    lines = [[0, 30], [], [1], [3, 7, 8, 16, 31]]
    ptr, idx = _columns(lines)
    plan = NATIVE._xdem_short_plan(p, ptr, idx, None, b"", 32, 0, 0)

    def draw(seed):
        return _check(plan, 4096 if seed % 2 else 257, p, seed, 32, lines)

    with ThreadPoolExecutor(max_workers=4) as pool:
        output = list(pool.map(draw, range(12)))
    for seed, rows in enumerate(output):
        np.testing.assert_array_equal(rows, draw(seed))


@pytest.mark.parametrize("width", [31, 32, 33])
@pytest.mark.parametrize("n", [1, 2, 1024, 1025, 4096, 4097, 8192])
def test_mixed_file_width_and_shot_crossovers(width, n):
    text = (f"xdem 1 detectors {width-1} observables 1 gauge 1 hidden 0 tc 3\n"
            "axis Q0 img D1 gauge g0\n"
            f"error(0.001) D0 D{width-2}\nerror(1) rot +Q0\nerror(0.001) L0\n")
    m, old = mx.read_xdem(text), mx.read_xdem(text)
    old._as_read = lambda _: None
    flat, gauge = vars(m)["_flat"]
    plan = NATIVE._xdem_short_plan(*flat, gauge)
    out = np.full((n, width), 0xa5, np.uint8)
    expected = old.sample(n, seed=47)
    accepted = plan._draw_dense(47, flat[0], out, "scalar")
    assert accepted is (2 <= n <= 4096)
    if accepted:
        np.testing.assert_array_equal(out, np.concatenate(expected, axis=1))
    else:
        assert (out == 0xa5).all()
    for rows, oracle in zip(m.sample(n, seed=47), expected, strict=True):
        np.testing.assert_array_equal(rows, oracle)


@pytest.mark.parametrize("width", [1, 8, 21, 32, 33])
def test_plain_declines_unsupported_sizes_without_writing(width):
    p = np.array([1.])
    ptr, idx = _columns([[width-1]])
    plan = NATIVE._xdem_short_plan(p, ptr, idx, None, b"", width, 0, 0)
    for n in (0, 1, 4097, 8192):
        out = np.full((n, width), 0xa5, np.uint8)
        assert not plan._draw_dense(0, p, out, "scalar")
        assert (out == 0xa5).all()
