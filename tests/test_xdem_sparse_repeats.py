"""Duplicate firings in compact xDEM rows must be redrawn once, in file order."""
from __future__ import annotations

import numpy as np
import pytest

from sdim import _backend


@pytest.fixture(scope="module")
def native():
    module = _backend._native()
    if module is None:
        pytest.skip("needs sdim._native")
    return module


def _both(native, hits, offsets, shots, expected):
    for fn in (native.xdem_repeats, native._xdem_sparse_repeats):
        result = fn(hits, offsets, shots)
        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, expected)


def _error(native, hits, offsets, error, message):
    for fn in (native.xdem_repeats, native._xdem_sparse_repeats):
        with pytest.raises(error) as raised:
            fn(hits, offsets, 1024)
        assert str(raised.value) == message


@pytest.mark.parametrize("tail", [0, 1, 31, 63])
@pytest.mark.parametrize("divisor", [2, 4, 8])
def test_collision_order_and_tail(native, tail, divisor):
    lines = 65536 + tail
    n = lines // divisor
    rng = np.random.default_rng(lines + divisor)
    # Force multiple collisions on the same line around vector and block edges.
    forced = np.repeat([0, 1, 3, 4, 31, 32, 63, 64, 127, 65535, lines - 1], 3)
    rows = np.sort(np.r_[forced, rng.integers(0, lines, n - len(forced), dtype=np.int64)])
    offsets = np.r_[np.int64(0), np.cumsum(np.bincount(rows, minlength=lines), dtype=np.int64)]
    hits = rng.integers(0, 37, n, dtype=np.int64)
    hits[np.isin(rows, forced)] = 0
    # Equal adjacent (line, shot) pairs after sorting are an independent oracle.
    order = np.lexsort((hits, rows))
    a, b = order[:-1], order[1:]
    equal = (rows[a] == rows[b]) & (hits[a] == hits[b])
    expected = np.unique(rows[a[equal]])
    hits.flags.writeable = offsets.flags.writeable = False
    _both(native, hits, offsets, 37, expected)


@pytest.mark.parametrize("line", [16384, 16385, 16447, 16448, 65535, 65536, 65542])
def test_skipped_singleton_past_buffer(native, line):
    hits = np.zeros(16384, np.int64)
    offsets = np.minimum(np.arange(65543 + 1, dtype=np.int64), len(hits))
    _both(native, hits, offsets, 1024, [])
    # Every delta is still zero or one. Coverage alone would give the wrong error.
    offsets[line + 1:] += 1
    _error(native, hits, offsets, ValueError, "invalid XDEM range")


def test_malformed_sparse_offsets(native):
    hits = np.zeros(16384, np.int64)
    base = np.minimum(np.arange(65537, dtype=np.int64), len(hits))
    for pos, value in ((4, -1), (32, 30), (63, np.iinfo(np.int64).min),
                       (64, len(hits) + 2), (65536, len(hits) - 1)):
        offsets = base.copy()
        offsets[pos] = value
        _error(native, hits, offsets, ValueError, "invalid XDEM range")
    _error(native, hits, np.minimum(base, len(hits) - 1), ValueError, "XDEM ranges must cover all firings")
    _error(native, hits, base + 1, ValueError, "XDEM offsets must start at zero")
    for source in (hits, base):
        unaligned = np.empty(source.nbytes + 1, np.uint8)[1:].view(np.int64)
        unaligned[:] = source
        args = (unaligned, base) if source is hits else (hits, unaligned)
        _error(native, *args, ValueError, "unaligned XDEM ranges")


@pytest.mark.parametrize("invalid", [-1, 1024])
def test_first_collision_stops_that_row_only(native, invalid):
    hits = np.zeros(16384, np.int64)
    offsets = np.minimum(np.arange(65537, dtype=np.int64) + 2, len(hits))
    offsets[0] = 0
    # Row zero has three hits. After a duplicate, the third ID is never read.
    hits[2] = invalid
    _both(native, hits, offsets, 1024, [0])
    # An invalid singleton must win over a later bad range in the same block.
    hits[3] = invalid
    offsets[3] = -1
    _error(native, hits, offsets, IndexError, "XDEM shot out of bounds")
    offsets[2] = -1
    _error(native, hits, offsets, ValueError, "invalid XDEM range")


@pytest.mark.parametrize("shots, lines, n", [
    (32768, 4096, 65536), (32769, 4096, 65536),
    (65535, 4096, 65535), (65536, 4096, 65535), (65536, 4096, 65536),
    (65537, 4096, 65537), (131071, 4096, 131071),
    (131072, 4096, 131072), (131073, 4096, 131073),
    (65536, 65535, 4 * 65535), (16384, 65536, 4 * 65536),
    (16385, 65536, 4 * 65536), (16385, 65536, 4 * 65536 - 1),
])
def test_large_stamp_boundaries(native, shots, lines, n):
    rng = np.random.default_rng(shots + lines + n)
    first = np.arange(lines + 1, dtype=np.int64) * (n - 128) // lines
    first[1:] += 64
    first[-1] = n
    hits = rng.integers(shots, size=n, dtype=np.int64)
    # Fill entire groups, revisit them from later lines, and discover
    # a collision in the very last group (which may contain one bit).
    hits[:64] = np.arange(64)
    hits[first[1]] = 31
    hits[-3:] = shots - 1
    keys = np.repeat(np.arange(lines, dtype=np.int64) * shots, np.diff(first)) + hits
    keys.sort()
    expected = np.unique(keys[1:][keys[1:] == keys[:-1]] // shots)
    first.flags.writeable = hits.flags.writeable = False
    _both(native, hits, first, shots, expected)


@pytest.mark.parametrize("invalid", [-1, 65535])
def test_large_stamp_error_order(native, invalid):
    shots = 65535
    hits = np.zeros(shots, np.int64)
    first = np.array([0, 4, 5, shots], np.int64)
    hits[:5] = 31, 32, 31, invalid, 31
    _both(native, hits, first, shots, [0, 2])
    # Stop at the first duplicate. Preserve the error of a later
    # singleton before inspecting any subsequent malformed offset.
    hits[4] = invalid
    first[-1] = -1
    with pytest.raises(IndexError, match="XDEM shot out of bounds"):
        native.xdem_repeats(hits, first, shots)
    first[2] = 3
    with pytest.raises(ValueError, match="invalid XDEM range"):
        native.xdem_repeats(hits, first, shots)


def test_sparse_repeats_dispatch_respects_replacement_and_isa(native, tmp_path, monkeypatch):
    from sdim._magic_xdem import XdemModel

    path = tmp_path / "plain.xdem"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 65536\n"
                    + "error(0.0001) D0 D72 L0\nerror(0.0003) D7 L8\n" * 32768, encoding="ascii")
    model = XdemModel.from_file(path, sampler_only=True)
    original, sparse = native.xdem_repeats, native._xdem_sparse_repeats
    assert native._stock_xdem_repeats is original
    seen = []

    def replacement(hits, offsets, shots):
        seen.append("replacement")
        return original(hits, offsets, shots)

    def selected(hits, offsets, shots):
        lines = len(offsets) - 1
        assert lines >= 65536 and 2 <= len(hits) < lines
        seen.append("sparse")
        return sparse(hits, offsets, shots)

    monkeypatch.setattr(native, "_xdem_sparse_repeats", selected)
    monkeypatch.setattr(_backend, "native_isa", lambda: "avx2")
    with monkeypatch.context() as patch:
        patch.setattr(native, "xdem_repeats", replacement)
        expected = model.sample(1024, bit_packed=True, seed=173)
        assert seen == ["replacement"]
    for isa in ("sse2", "scalar", "avx2", "avx512"):
        monkeypatch.setattr(_backend, "native_isa", lambda name=isa: name)
        seen.clear()
        rows = model.sample(1024, bit_packed=True, seed=173)
        assert seen == (["sparse"] if isa in ("avx2", "avx512") else [])
        for actual, reference in zip(rows, expected, strict=True):
            np.testing.assert_array_equal(actual, reference)

    monkeypatch.setattr(_backend, "native_isa", lambda: "avx2")
    seen.clear()
    for shots in (1, 8192):
        model.sample(shots, bit_packed=True, seed=173)
    model.sample(1024, bit_packed=False, seed=173)
    assert not seen


def test_exact_repeat_and_xor_thresholds(native, tmp_path, monkeypatch):
    from sdim import _magic_xdem as mx

    lines = 65536
    path = tmp_path / "density.xdem"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 65536\n"
                    + "error(0.0001) D0 D72 L0\nerror(0.0003) D7 L8\n" * (lines // 2), encoding="ascii")
    model = mx.XdemModel.from_file(path, sampler_only=True)
    seen = []
    # Keep the stock identity checks true while observing both fallback paths.
    for name in ("xdem_repeats", "_xdem_sparse_repeats", "xdem_short_repeats",
                 "xor_xdem_ranges", "_xor_xdem_sparse"):
        def record(*args, fn=getattr(native, name), label=name):
            seen.append(label)
            return fn(*args)

        monkeypatch.setattr(native, name, record)
        if name in ("xdem_repeats", "xor_xdem_ranges"):
            monkeypatch.setattr(native, "_stock_" + name, record)

    # Fix only the counts. Exercise the real shot draws, duplicate redraws and XOR.
    edges = np.arange(lines + 1, dtype=np.int64)
    totals = [0, 1, 2]
    for boundary in (lines // 8, lines // 2, lines, 6 * lines):
        totals.extend((boundary - 1, boundary, boundary + 1))
    for n in totals:
        offsets = edges * n // lines
        monkeypatch.setattr(mx, "_try_count_offsets", lambda *args, first=offsets: first)
        monkeypatch.setattr(_backend, "native_isa", lambda: "avx2")
        seen.clear()
        result = model.sample(1024, seed=71, bit_packed=True)
        expected = []
        if 2 <= n < lines:
            expected.append("_xdem_sparse_repeats")
        elif lines <= n <= 6 * lines:
            expected.append("xdem_short_repeats")
        elif n > 6 * lines:
            expected.append("xdem_repeats")
        if n:
            expected.append("_xor_xdem_sparse" if n <= lines // 2 else "xor_xdem_ranges")
        assert seen == expected, n
        monkeypatch.setattr(_backend, "native_isa", lambda: "sse2")
        reference = model.sample(1024, seed=71, bit_packed=True)
        for actual, wanted in zip(result, reference, strict=True):
            np.testing.assert_array_equal(actual, wanted, err_msg=f"{n} hits")


@pytest.mark.parametrize("width", [2, 3, 4, 5])
@pytest.mark.parametrize("n", [8191, 32769, 65536])
def test_repeat_widths_at_block_and_buffer_edges(native, n, width):
    lines = 65537
    rows = np.array([63, 64, lines - 1])
    counts = np.zeros(lines, np.int64)
    counts[rows] = width
    counts[np.flatnonzero(counts == 0)[:n - width * len(rows)]] = 1
    offsets = np.r_[np.int64(0), np.cumsum(counts)]
    hits = np.zeros(n, np.int64)
    for row in rows:
        hits[offsets[row]:offsets[row + 1]] = np.arange(width)
    # Equal IDs across rows 63 and 64 must not count as a collision.
    hits[offsets[64]:offsets[65]] = np.arange(width)[::-1]
    _both(native, hits, offsets, 1024, [])
    hits[offsets[rows + 1] - 1] = hits[offsets[rows]]
    _both(native, hits, offsets, 1024, rows)
    if width >= 3:
        start = offsets[64]
        hits[start + 1:start + 3] = hits[start], -1
        _both(native, hits, offsets, 1024, rows)
    hits[offsets[64]] = -1
    _error(native, hits, offsets, IndexError, "XDEM shot out of bounds")


@pytest.mark.parametrize("width", [3, 4])
def test_bad_second_shot_leaves_only_first_detector_written(native, width):
    lines = 65536
    hits = np.zeros(lines // 8, np.int64)
    hits[1] = 1
    offsets = np.minimum(np.arange(lines + 1, dtype=np.int64) + 1, len(hits))
    ptr = np.full(lines + 1, width, np.int64)
    offsets[0] = ptr[0] = 0
    targets = np.arange(width, dtype=np.int64)
    for apply in (native.xor_xdem_ranges, native._xor_xdem_sparse):
        det, obs = np.zeros((1, 1), np.uint8), np.zeros((1, 0), np.uint8)
        with pytest.raises(IndexError, match="XDEM shot out of bounds"):
            apply(det, obs, 8, hits, offsets, ptr, targets)
        assert det[0, 0] == 1


@pytest.mark.parametrize("width", [3, 4])
def test_detector_writes_can_change_later_single_hit_targets(native, width):
    lines = 65536
    offsets = np.minimum(np.arange(lines + 1, dtype=np.int64), lines // 8)
    hits = np.zeros(lines // 8, np.int64)
    ptr = np.full(lines + 1, width, np.int64)
    ptr[0] = 0
    for apply in (native.xor_xdem_ranges, native._xor_xdem_sparse):
        targets = np.arange(width, dtype=np.int64)
        # D0 changes the low byte of the next target from one to zero.
        byte = targets[1:2].view(np.uint8)
        det = (byte[:1] if np.little_endian else byte[-1:]).reshape(1, 1)
        apply(det, np.zeros((1, 0), np.uint8), 8, hits, offsets, ptr, targets)
        assert det[0, 0] == (5 if width == 3 else 13)
