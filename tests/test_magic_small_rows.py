"""Exact controls for small qubit lane plans and their ordinary scalar reference."""
import numpy as np
import pytest

from sdim import _backend, magic
from sdim.stim_io import from_stim


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(NATIVE is None, reason="requires native lane plans")
TEXT = """RX 0 1
T 0
X_ERROR(0.125) 0
T_DAG 0
Z_ERROR(0.25) 1
MX 0 1
DETECTOR rec[-2]
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
"""
ONE = TEXT.replace("Z_ERROR(0.25) 1\n", "")
TWO_COINS = TEXT.replace("Z_ERROR(0.25) 1", "T 1\nX_ERROR(0.25) 1\nT_DAG 1")
CANCEL = ONE.replace("T_DAG 0", "X_ERROR(0.25) 0\nT_DAG 0")


def _sampler(text, dtype="auto", seed=73):
    return magic.compile_sampler(from_stim(text, dimension=2), dtype=dtype, seed=seed, merge=False)


def _plan(sampler, mask=()):
    p = sampler._make_kept_plan(np.asarray(mask, np.int64))
    assert p is not None
    return p


@pytest.mark.parametrize("text,allowed", [
    (ONE, True), (TEXT, True), (CANCEL, True), (TWO_COINS, False),
    (ONE.replace("0.125", "0.001"), False),
    (TEXT.replace("0.25", "0.125"), False),
    (TEXT + "DETECTOR rec[-1]\n" * 61, True),
    (TEXT + "DETECTOR rec[-1]\n" * 62, False),
])
def test_small_plan_boundaries_and_masks(text, allowed):
    sampler = _sampler(text)
    assert _plan(sampler)._small_rows is allowed
    assert not _plan(sampler, [0])._small_rows


def _states(sampler):
    # Each raw block state is explicitly supplied to both backends.
    # Force the first geometric variate to both sides of every 8-bit
    # bucket boundary, including words nearest a geometric CDF step.
    mask = (1 << 64) - 1
    words = {0, 1, mask, mask-1}
    for k in range(1, 256):
        words.update((k << 56) + j for j in (-1, 0, 1))
    for p in sampler._arrays.bins[1]:
        v = 1.0
        for _ in range(256):
            v *= 1 - float(p)
            t = int(v * 2**53)
            for j in (-2, -1, 0, 1, 2):
                if 0 <= t+j < 2**53:
                    words.add(((t+j) << 11) | 1)
            if t == 0:
                break
    table = sampler._stream.states(0, len(words)+4).copy()
    # Read states as xoshiro256** words, where next = rotl(s1 * 5, 7) * 9.
    for row, r in enumerate(sorted(words), 2):
        v = (r * pow(9, -1, 1 << 64)) & mask
        table[row, 1] = (((v >> 7) | (v << 57)) * pow(5, -1, 1 << 64)) & mask
    return table


def _raw(s, plan, states, backend, dtype, packed):
    n = 256 * len(states)
    widths = (s.num_detectors, s.num_observables)
    dst = [np.full((n, (w+7)//8 if packed else w), 0x5a, dtype) for w in widths]
    assert NATIVE.magic_lane_rows(plan, states, 2, len(states)-2, *dst, backend,
                                  widths[0] if packed else -1, 1 if backend == "scalar" else 3)
    assert all((a[:512] == 0x5a).all() and (a[-512:] == 0x5a).all() for a in dst)
    return [a[512:-512] for a in dst]


@pytest.mark.parametrize("text", [ONE, TEXT, CANCEL, ONE.replace("0.125", "0.046"),
                                  TEXT.replace("0.25", "0.39"), TEXT + "DETECTOR rec[-1]\n" * 61])
def test_boundary_words_match_scalar_and_split_padding(text):
    s = _sampler(text)
    plan = _plan(s)
    assert plan._small_rows
    states = _states(s)
    if s.num_detectors > 32:
        states = states[::13].copy()
    before = states.copy()
    dense = _raw(s, plan, states, "scalar", np.uint8, False)
    for isa in ("avx2", "avx512"):
        if isa not in _backend.native_supported_isas():
            continue
        for dtype, packed in ((np.uint8, False), (np.uint8, True), (np.int64, False)):
            result = _raw(s, plan, states, isa, dtype, packed)
            for a, ref in zip(result, dense, strict=True):
                expected = np.packbits(ref, axis=1, bitorder="little") if packed else ref
                np.testing.assert_array_equal(a, expected)
    np.testing.assert_array_equal(states, before)


@pytest.mark.parametrize("text", [TEXT, CANCEL, TWO_COINS])
@pytest.mark.parametrize("dtype", ["auto", np.int64])
def test_public_transitions_and_replay(monkeypatch, text, dtype):
    sizes = (0, 1, 63, 64, 255, 256, 257, 1024, 1024, 1025, 4097, 17, 65536, 3)
    ref = _sampler(text, dtype, 0)
    with monkeypatch.context() as patch:
        patch.setattr(_backend, "native_isa", lambda: "scalar")
        expected = ref.sample(sum(sizes)+257, threads=1)
    for threads in (1, 3):
        s = _sampler(text, dtype, 0)
        at = 0
        for i, n in enumerate(sizes):
            packed = bool(i & 1)
            actual = s.sample(n, threads=threads, bit_packed=packed)
            for a, b in zip(actual, expected, strict=True):
                part = b[at:at+n]
                target = np.packbits(part, axis=1, bitorder="little") if packed else part
                assert a.dtype == target.dtype
                np.testing.assert_array_equal(a, target)
            at += n
        for a, b in zip(s.sample(257, threads=threads), expected, strict=True):
            np.testing.assert_array_equal(a, b[at:])
