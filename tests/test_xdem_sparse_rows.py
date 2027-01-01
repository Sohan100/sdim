"""Sparse packed xDEM rows must observe every changed endpoint in order."""
from __future__ import annotations

import numpy as np
import pytest

from sdim import _backend
from sdim._magic_xdem import XdemModel


@pytest.fixture(scope="module")
def apply():
    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    def selected(*args):
        fn = native._xor_xdem_sparse if _backend.native_isa() in ("avx2", "avx512") else native.xor_xdem_ranges
        return fn(*args)

    return selected


@pytest.mark.parametrize("tail", [0, 1, 31, 63])
@pytest.mark.parametrize("divisor", [2, 4, 8])
def test_sparse_packed_changes(apply, tail, divisor):
    n = 65536 + tail
    rng = np.random.default_rng(n * divisor)
    # A nonzero line at each end, arbitrary empty runs and repeated shots.
    at = np.r_[0, rng.integers(0, n, n // divisor - 3), n - 1, n - 1].astype(np.int64)
    hits = rng.integers(0, 39, len(at), dtype=np.int64)
    hits[-1] = hits[-2]
    offsets = np.r_[np.int64(0), np.cumsum(np.bincount(at, minlength=n), dtype=np.int64)]
    ptr = np.arange(n + 1, dtype=np.int64) * 3
    targets = rng.integers(0, 36, (n, 3), dtype=np.int64)
    targets[:n:5, 1] = targets[:n:5, 0]
    want = np.zeros((39, 36), np.uint8)
    np.bitwise_xor.at(want, (hits[:, None], targets[np.sort(at)]), 1)
    det = np.zeros((39, 3), np.uint8)
    obs = np.zeros((39, 2), np.uint8)
    apply(det, obs, 23, hits, offsets, ptr, targets.ravel())
    np.testing.assert_array_equal(det, np.packbits(want[:, :23], axis=1, bitorder="little"))
    np.testing.assert_array_equal(obs, np.packbits(want[:, 23:], axis=1, bitorder="little"))


@pytest.mark.parametrize("line", [0, 1, 3, 4, 31, 32, 63, 64, 127, 8191, 65535, 65536, 65542])
def test_sparse_packed_invalid_offset_after_valid_writes(apply, line):
    n = 65543
    ptr = np.arange(n + 1, dtype=np.int64)
    idx = np.zeros(n, dtype=np.int64)
    hits = np.zeros(16385, dtype=np.int64)
    for bad in (-1, len(hits) + 1):
        offsets = np.minimum(ptr, len(hits))
        offsets[line + 1] = bad
        det = np.zeros((1, 1), np.uint8)
        obs = np.zeros((1, 0), np.uint8)
        with pytest.raises(ValueError, match="invalid XDEM range"):
            apply(det, obs, 8, hits, offsets, ptr, idx)
        assert det[0, 0] == min(line, len(hits)) % 2
        # An earlier invalid shot in the same group must win over the bad offset.
        if 0 < line < len(hits):
            hits[line - 1] = -1
            with pytest.raises(IndexError, match="shot out of bounds"):
                apply(det, obs, 8, hits, offsets, ptr, idx)
            hits[line - 1] = 0


@pytest.mark.parametrize("detectors", [0, 8])
def test_output_can_change_a_later_empty_range(apply, detectors):
    n = 65536
    ptr = np.arange(n + 1, dtype=np.int64)
    hits = np.zeros(n // 4, dtype=np.int64)
    offsets = np.minimum(ptr, len(hits))
    offsets[2] = 1
    byte = offsets[2:3].view(np.uint8)[:, None][:1]
    empty = np.zeros((1, 0), np.uint8)
    det, obs = (byte, empty) if detectors else (empty, byte)
    with pytest.raises(ValueError, match="invalid XDEM range"):
        apply(det, obs, detectors, hits, offsets, ptr, np.zeros(n, np.int64))
    assert offsets[2] != 1


def test_choose_sparse_walk_only_for_stock_avx2(apply, tmp_path, monkeypatch):
    from sdim._magic_xdem import XdemModel

    path = tmp_path / "plain.xdem"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 65536\n"
                    + "error(0.0001) D0 D72 L0\nerror(0.0003) D7 L8\n" * 32768)
    model = XdemModel.from_file(path, sampler_only=True)
    native = _backend._native()
    original = native.xor_xdem_ranges
    assert native._stock_xor_xdem_ranges is original
    seen = []

    def record(*args):
        seen.append(args[7:])
        return original(*args)

    sparse = native._xor_xdem_sparse

    def selected(*args):
        seen.append((True,))
        return sparse(*args)

    monkeypatch.setattr(native, "_xor_xdem_sparse", selected)
    monkeypatch.setattr(native, "xor_xdem_ranges", record)
    monkeypatch.setattr(_backend, "native_isa", lambda: "avx2")
    want = model.sample(1024, bit_packed=True, seed=173)
    assert seen == [()]
    monkeypatch.setattr(native, "_stock_xor_xdem_ranges", record)
    for isa in ("scalar", "sse2", "avx2", "avx512", "neon"):
        monkeypatch.setattr(_backend, "native_isa", lambda value=isa: value)
        got = model.sample(1024, bit_packed=True, seed=173)
        assert seen[-1] == ((True,) if isa in ("avx2", "avx512") else ())
        for x, y in zip(got, want, strict=True):
            np.testing.assert_array_equal(x, y)
    monkeypatch.setattr(_backend, "native_isa", lambda: "avx2")
    for shots, expected in ((32, (True,)), (4096, ())):
        model.sample(shots, bit_packed=True, seed=173)
        assert seen[-1] == expected

    wide = {shots: model.sample(shots, bit_packed=True, seed=173) for shots in (2, 1024, 4096)}

    def invalid_isa():
        raise ValueError("unsupported ISA")

    monkeypatch.setattr(_backend, "native_isa", invalid_isa)
    # The shots need none, so a wrong one changes nothing.
    for shots in (2, 1024, 4096):
        for threads in (1, None):
            for x, y in zip(model.sample(shots, bit_packed=True, seed=173, threads=threads), wide[shots], strict=True):
                np.testing.assert_array_equal(x, y)
    # The dedicated one-shot kernel never asks for this instruction set.
    # The general one-shot path must not depend on the form of the seed either.
    for seed in (173, 2**64, np.random.SeedSequence(173)):
        for threads in (None, 1):
            model.sample(1, bit_packed=True, seed=seed, threads=threads)


def test_detector_writes_can_change_the_current_hit(apply):
    # The first target changes shot zero to one, an invalid shot for the remaining targets.
    n = 65536
    hits = np.zeros(n // 4, dtype=np.int64)
    offsets = np.minimum(np.arange(n + 1, dtype=np.int64), len(hits))
    det = hits[:1].view(np.uint8)[:1].reshape(1, 1)
    obs = np.zeros((1, 0), np.uint8)
    ptr = np.full(n + 1, 3, np.int64)
    ptr[0] = 0
    targets = np.array([0, 1, 2], np.int64)
    with pytest.raises(IndexError, match="shot out of bounds"):
        apply(det, obs, 8, hits, offsets, ptr, targets)
    assert det[0, 0] == 1


@pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
def test_packed_shots_of_a_large_file_need_no_instruction_set(monkeypatch, tmp_path):
    path = tmp_path / "large.dem"
    path.write_text("".join(f"error(0.001) D{i % 500} D{500 + i % 400}\n" for i in range(70_000)))
    want = XdemModel.from_file(path).sample(256, seed=1, bit_packed=True)
    monkeypatch.setattr(_backend, "_default_isa", None)
    monkeypatch.setenv("SDIM_NATIVE_ISA", "intentionally-invalid")
    got = XdemModel.from_file(path).sample(256, seed=1, bit_packed=True)
    for a, b in zip(want, got, strict=True):
        np.testing.assert_array_equal(a, b)
