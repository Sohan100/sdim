"""Packed, multi-target xDEM rows preserve the checked target order."""

import numpy as np
import pytest

from sdim import _backend


@pytest.fixture(scope="module")
def apply():
    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    return native.xor_xdem_ranges


def _case(targets, count):
    # A dense manifest with a single nonempty target list. The next
    # line consumes the remaining shots without changing any bits.
    n = 65536
    hits = np.zeros(n // 2 + 1, np.int64)
    hits[:count] = np.arange(count) % 7
    offsets = np.full(n + 1, len(hits), np.int64)
    offsets[:2] = 0, count
    ptr = np.full(n + 1, len(targets), np.int64)
    ptr[0] = 0
    return hits, offsets, ptr, np.array(targets, np.int64)


@pytest.mark.parametrize("targets", [[0, 7, 8], [1, 8, 8, 16], [16, 8, 1, 7], [8, 8, 8], [1, 8, 16, 17]])
@pytest.mark.parametrize("count", [1, 2, 7, 31, 32, 33])
def test_dense_rows_match_unpacked_xor(apply, targets, count):
    hits, offsets, ptr, idx = _case(targets, count)
    det = np.zeros((7, 3), np.uint8)
    obs = np.zeros((7, 1), np.uint8)
    want = np.zeros((7, 18), np.uint8)
    np.bitwise_xor.at(want, (hits[:count, None], idx), 1)
    apply(det, obs, 17, hits, offsets, ptr, idx)
    np.testing.assert_array_equal(det, np.packbits(want[:, :17], axis=1, bitorder="little"))
    np.testing.assert_array_equal(obs, want[:, 17:])


@pytest.mark.parametrize("targets", [[0, 7, 8], [0, 7, 8, 16], [0, 7, 25]])
@pytest.mark.parametrize("at", [0, 1, 5, 31])
@pytest.mark.parametrize("bad", [-1, 7])
def test_bad_hit_stops_on_first_target(apply, targets, at, bad):
    hits, offsets, ptr, idx = _case(targets, 32)
    hits[at] = bad
    det = np.full((7, 3), 60, np.uint8)
    obs = np.full((7, 1), 70, np.uint8)
    expected = det.copy()
    np.bitwise_xor.at(expected[:, 0], hits[:at], 1)
    with pytest.raises(IndexError, match="XDEM shot out of bounds"):
        apply(det, obs, 17, hits, offsets, ptr, idx)
    np.testing.assert_array_equal(det, expected)
    assert np.all(obs == 70)


@pytest.mark.parametrize("targets", [[25, 7, 8], [0, 7, 25], [0, 7, 8, -1]])
def test_bad_target_keeps_earlier_targets(apply, targets):
    hits, offsets, ptr, idx = _case(targets, 5)
    det = np.zeros((7, 3), np.uint8)
    obs = np.zeros((7, 1), np.uint8)
    expected = det.copy()
    for bit in targets:
        if not 0 <= bit < 17:
            break
        expected[:5, bit // 8] ^= 1 << (bit % 8)
    if targets[0] == 25:
        hits[0] = -1
    with pytest.raises(IndexError, match="XDEM target out of bounds"):
        apply(det, obs, 17, hits, offsets, ptr, idx)
    np.testing.assert_array_equal(det, expected)
    assert not obs.any()


@pytest.mark.parametrize("overlap", ["hit", "target"])
def test_dense_targets_reobserve_aliased_inputs(apply, overlap):
    hits, offsets, ptr, idx = _case([7, 1, 2, 0], 1)
    shared = hits[:1] if overlap == "hit" else idx[1:2]
    det = shared.view(np.uint8)[:2].reshape(2, 1)
    obs = np.zeros((2, 0), np.uint8)
    expected = det.copy()
    expected[0, 0] ^= 128
    error = "shot" if overlap == "hit" else "target"
    with pytest.raises(IndexError, match=f"XDEM {error} out of bounds"):
        apply(det, obs, 8, hits, offsets, ptr, idx)
    np.testing.assert_array_equal(det, expected)
