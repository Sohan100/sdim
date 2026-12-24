"""Read-only integer inputs can be contiguous without being aligned for a kernel."""
from types import SimpleNamespace

import numpy as np
import pytest

from shepherd.decoder import checked_sparse_rows
from shepherd.decoders import union_find


def _offset(values, dtype, offset=1):
    vals = np.asarray(values, dtype=dtype)
    out = np.ndarray(vals.shape, dtype, buffer=bytearray(vals.nbytes + offset), offset=offset)
    out[...] = vals
    out.flags.writeable = False
    return out


@pytest.mark.parametrize("offset", [0, 1, 7])
def test_sparse_arrays_are_aligned(offset):
    rows = [_offset(values, np.int64, offset) for values in ([0, 1, 1], [0], [1])]
    checked = checked_sparse_rows(*rows, 8, 3)
    for given, used in zip(rows, checked):
        assert used.flags.c_contiguous and used.flags.aligned
        assert np.shares_memory(used, given) == given.flags.aligned
        np.testing.assert_array_equal(used, given)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.uint32, np.int64, np.uint64])
def test_union_find_scanner_gets_aligned_rows(monkeypatch, dtype):
    decoder = union_find.CompiledUnionFind(
        dimension=3, num_detectors=2, num_observables=1, edge_dets=[(0,), (1,)],
        edge_coefs=[(1,), (1,)], edge_obs=np.array([[1], [0]]), edge_prob=np.array([0.02, 0.02]))
    x = _offset([[1, 0]], dtype)
    seen = []

    def scan(rows, q):
        assert rows.flags.aligned and rows.flags.c_contiguous
        seen.append(q)
        return np.array([0, 1]), np.array([0]), np.array([rows[0, 0]], dtype=np.int64)

    monkeypatch.setattr(union_find, "sdim_native", lambda: SimpleNamespace(fired_detectors=scan))
    assert decoder._fired(x)[2].tolist() == [1]
    assert seen == [3]
    assert decoder._as_detections(x).flags.aligned
    np.testing.assert_array_equal(x, [[1, 0]])


def _boundaries(width):
    pytest.importorskip("pymatching")
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    u = np.arange(width, dtype=np.int64)
    ones = np.ones(width, dtype=np.int64)
    decoder = matching.CompiledMatchingDecoder(
        dimension=2, num_detectors=width, num_observables=1, edge_u=u, edge_v=-ones,
        edge_cu=ones, edge_cv=ones, edge_obs=(u == 0).astype(np.int64)[:, None],
        edge_weight=np.ones(width))
    return matching, decoder


@pytest.mark.parametrize("offset", [0, 1, 7])
def test_certified_words_are_aligned(monkeypatch, offset):
    matching, decoder = _boundaries(16)
    x = _offset(np.eye(16), np.uint8, offset)
    decoder._certified = [None, (None,) * 13, 0, None, np.ones(16, dtype=np.uint8).view(np.uint64)]
    decoder._near = object()
    seen = []

    def match(tables, words, keep, packed, out, rest, weights):
        assert words.flags.c_contiguous and words.flags.aligned
        assert np.shares_memory(x, words) == x.view(np.uint64).flags.aligned
        out[:, 0] = words.view(np.uint8)[:, 0] & 1
        seen.append(len(out))
        return 0

    monkeypatch.setattr(matching, "_native_match", lambda: match)
    monkeypatch.setattr(matching.np, "little_endian", True)  # exercise alignment on any host
    got = decoder.decode_shots(x)
    np.testing.assert_array_equal(got, x[:, :1])
    assert seen == [len(x)]
    np.testing.assert_array_equal(x, np.eye(16))


@pytest.mark.parametrize("width", [7, 8, 9, 63, 64, 65])
def test_dense_detection_order_without_little_endian_words(monkeypatch, width):
    matching, decoder = _boundaries(width)
    x = np.eye(width, dtype=np.uint8)

    def refuse(*args):
        raise AssertionError("dense certification assumes little-endian words")

    monkeypatch.setattr(matching.np, "little_endian", False)
    monkeypatch.setattr(decoder, "_certifies", refuse)
    np.testing.assert_array_equal(decoder.decode_shots(x), x[:, :1])


@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_byte_path_keeps_ties_and_refusals(monkeypatch, code):
    pytest.importorskip("pymatching")
    from test_pymatching_batch import per_shot
    from test_pymatching_lift import hand_built, hand_built_faults

    decoder = hand_built(code, 2, seed=5)
    x = hand_built_faults(decoder, 128, seed=9134)
    # Force a refused shot and a nonempty matchable component in the same batch.
    x[0, -3:] = [1, 0, 0]
    x[1, -3:] = [0, 1, 1]
    expected = per_shot(decoder).decode_shots(x)
    monkeypatch.setattr(np, "little_endian", False)
    for rows in (_offset(x, np.uint8), _offset(x, np.int64)):
        np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
