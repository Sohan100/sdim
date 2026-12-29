"""Rare refusal, empty results and reproducible mixed-output compact xDEM draws."""

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

_native = _backend._native()
pytestmark = pytest.mark.skipif(
    not hasattr(_native, "_xdem_pcg_bytes") or _backend.native_isa() not in ("avx2", "avx512"),
    reason="needs the compact AVX2 draw")


def _rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def _warm(p, shots):
    if not mx._draws_as_binomial(_native.xdem_count_offsets) or mx._native_redraw() is None:
        pytest.skip("unrecognized NumPy draws")
    lines = mx._LineTable(p, np.arange(len(p) + 1, dtype=np.int64), np.arange(len(p), dtype=np.int64) % 9, {})
    assert mx._try_count_offsets(_rng(713), shots, p, lines) is not None
    assert lines._rate_index is not None
    return lines


def _trial(lines, rng, shots):
    det, obs = np.zeros((shots, 2), np.uint8), np.zeros((shots, 0), np.uint8)
    result = mx._sample_byte_counts(rng, shots, lines._p, lines, det, obs, 9, lines._ptr, lines._idx)
    assert not det.any()
    return result


@pytest.mark.parametrize("offset", [0, -1])
def test_first_and_final_uncertain_draws_replay_every_hit(offset):
    shots = 32
    p = np.full(65539, 0.15 / shots)
    u = _rng(43).random(len(p))[offset]
    assert 1e-5 < u < 1 - 1e-5
    p[offset] = 1 - u ** (1 / shots)
    lines = _warm(p, shots)
    a, b = _rng(43), _rng(43)
    assert not _trial(lines, a, shots)
    assert a.bit_generator.state == b.bit_generator.state
    actual = mx._fired(a, shots, p, ranges=True, _compact=True, _table=lines)
    expected = mx._fired(b, shots, p, ranges=True)
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(left, right)
    assert a.bit_generator.state == b.bit_generator.state


@pytest.mark.parametrize("halves", [0, 1, 2])
def test_zero_hits_advance_only_an_eligible_stream(halves):
    shots = 1024
    p = np.full(65539, 1e-15)
    lines = _warm(p, shots)
    a, b = _rng(45), _rng(45)
    for rng in (a, b):
        for _ in range(halves):
            rng.integers(2**32, dtype=np.uint32)
    # advance() would discard even the consumed half's recorded uinteger.
    assert _trial(lines, a, shots) == (halves == 0)
    if not halves:
        assert not b.binomial(shots, p).any()
    assert a.bit_generator.state == b.bit_generator.state
    np.testing.assert_array_equal(a.integers(2**32, size=7, dtype=np.uint32),
                                  b.integers(2**32, size=7, dtype=np.uint32))


@pytest.mark.parametrize("nd,no", [(0, 9), (9, 0)])
def test_empty_detector_or_observable_axis_preserves_postselection(monkeypatch, nd, no):
    shots = 32
    p = np.full(65539, 0.3 / shots)
    lines = _warm(p, shots)
    model = mx.XdemModel(nd, no, lines=lines, extended=True)
    mask = np.zeros(nd, bool)
    if nd:
        mask[-1] = True
    seed = np.random.SeedSequence(732, spawn_key=(1, 2))
    seen = []
    original = mx._sample_byte_counts

    def observe(*args):
        seen.append(original(*args))
        return seen[-1]

    monkeypatch.setattr(mx, "_sample_byte_counts", observe)
    det, obs, counts = model.sample(shots, seed=seed, bit_packed=True, postselect=mask)
    assert seen == [True]

    # Independent scalar redraws, without using any of the sampler's hit routines.
    rng = _rng(np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, 0)))
    hits = rng.binomial(shots, p)
    starts = np.r_[np.int64(0), np.cumsum(hits)]
    shot = rng.integers(0, shots, size=int(starts[-1]), dtype=np.int64)
    assert len(shot) >= 16384
    redrawn = 0
    for j in np.flatnonzero(hits > 1):
        block = shot[starts[j]:starts[j+1]]
        if len(set(block.tolist())) < len(block):
            block[:] = rng.choice(shots, size=len(block), replace=False)
            redrawn += 1
    assert redrawn > 0
    data = np.zeros((shots, nd+no), np.uint8)
    np.bitwise_xor.at(data, (shot, np.repeat(lines._idx, hits)), 1)
    keep = ~data[:, :nd][:, mask].any(axis=1)
    assert counts == dict(attempts=shots, passed=int(keep.sum()), discarded=int((~keep).sum()))
    for actual, want in ((det, data[:, :nd]), (obs, data[:, nd:])):
        np.testing.assert_array_equal(actual, np.packbits(want[keep], axis=1, bitorder="little"))
