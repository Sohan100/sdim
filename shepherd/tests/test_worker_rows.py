"""Preserve the order of distinct syndromes and the multiplicity of every sparse-path flag."""
import numpy as np
import pytest

from shepherd.worker import _decode_batch_counted


class _Record:
    def __init__(self, narrow):
        self.takes_narrow_detections = narrow
        self.calls = []

    def decode_shots(self, rows):
        self.calls.append(rows.copy())
        i = np.arange(len(rows))
        self.last_sparse_rows = i % 3 == 1
        return np.column_stack((i, rows[:, -1].astype(np.int64)))


def check(rows, narrow):
    before = rows.copy()
    distinct, inverse = np.unique(rows, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    if not narrow:
        distinct = distinct.astype(np.int64, copy=False)
    recorder = _Record(narrow)
    got, count = _decode_batch_counted(recorder, rows, 2)
    seen, = recorder.calls
    assert seen.dtype == distinct.dtype
    np.testing.assert_array_equal(seen, distinct)
    np.testing.assert_array_equal(rows, before)
    np.testing.assert_array_equal(got, np.column_stack((inverse, distinct[inverse, -1].astype(np.int64))))
    assert count == np.count_nonzero(inverse % 3 == 1)


@pytest.mark.parametrize("narrow", (False, True))
@pytest.mark.parametrize("dtype", ("u1", "u2", "u4", "u8", "i2", "i4", "i8", ">u2", ">u4", ">i8"))
@pytest.mark.parametrize("width", (1, 3, 320))
def test_numeric_order_and_duplicates(dtype, width, narrow):
    """Byte order, negative values, embedded zeros, empty columns and noncontiguous views."""
    info = np.iinfo(dtype)
    x = np.zeros((17, width), dtype=dtype)
    low, high = info.min, info.max
    x[:9, -1] = [high, 1, low, min(256, high), 0, 2, high - 1, min(255, high), 1]
    if width > 1:
        x[[2, 5, 7], 0] = [1, high, low]
        x[[4, 6], width // 2] = [high, 1]
    x[10:14] = x[[0, 1, 2, 0]]
    x.setflags(write=False)
    for view in (x, x[::-1, ::-1], x[::2, ::2], x[:1], x[14:]):
        check(view, narrow)


@pytest.mark.parametrize("q", (2, 3, 257, 65537, 2147483647))
@pytest.mark.parametrize("probability", (0.00001, 0.05))
def test_wide_records(q, probability):
    rng = np.random.default_rng(159)
    dtype = np.uint8 if q <= 256 else np.uint16 if q <= 65536 else np.uint32
    records = np.zeros((91, 1025), dtype=dtype)
    check(records, True)
    active = rng.random(records.shape) < probability
    records[active] = rng.integers(1, q, np.count_nonzero(active), dtype=dtype)
    records[1, -1] = q - 1
    records[3:7] = records[1]
    records[-1] = 0
    check(records, False)
    check(records, True)


@pytest.mark.parametrize("dtype", ("u2", "i4", ">u4"))
def test_ties_in_a_long_prefix(dtype):
    """The first two tied groups are separated by a unique prefix and only one group has duplicates."""
    rows = np.zeros((32, 4097), dtype=dtype)
    rows[:, 0] = np.arange(len(rows))
    check(rows, True)
    rows[[1, 30]] = rows[16]
    rows[30, -1] = 256
    rows[27] = rows[7]
    rows[7, -1] = -1 if rows.dtype.kind == "i" else 1
    for narrow in (False, True):
        check(rows, narrow)
        check(rows[::-1], narrow)
        check(rows[:, ::-1], narrow)


def test_matching_in_parts(monkeypatch):
    """Only the built-in matcher takes pieces. A user decoder sees one sorted batch."""
    pytest.importorskip("pymatching")
    from shepherd import worker
    from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder

    monkeypatch.setattr(worker, "_APART_VALUES", 51)
    rows = np.random.default_rng(37).integers(0, 257, (137, 5), dtype=np.uint16)
    rows[4:15] = rows[3]
    args = dict(dimension=257, num_detectors=5, num_observables=1, edge_u=np.arange(5),
                edge_v=np.full(5, -1), edge_cu=np.ones(5, dtype=np.int64), edge_cv=np.zeros(5, dtype=np.int64),
                edge_weight=np.ones(5), edge_obs=np.arange(5).reshape(5, 1))
    decoder = CompiledMatchingDecoder(**args)
    expected = decoder.decode_shots(rows)
    seen = []
    original = CompiledMatchingDecoder.decode_shots

    def decode(self, batch):
        seen.append(batch.copy())
        return original(self, batch)

    monkeypatch.setattr(CompiledMatchingDecoder, "decode_shots", decode)
    got, count = _decode_batch_counted(decoder, rows, 1)
    assert count == 0 and max(map(len, seen)) == 10
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(np.concatenate(seen), np.unique(rows, axis=0))

    class Custom(CompiledMatchingDecoder):
        def decode_shots(self, batch):
            seen.append(batch.copy())
            self.last_sparse_rows = batch[:, 0] > 128
            return batch[:, :1].astype(np.int64)

    monkeypatch.setattr(decoder, "decode_shots", Custom.decode_shots.__get__(decoder))
    for custom in (Custom(**args), decoder):
        seen.clear()
        got, count = _decode_batch_counted(custom, rows, 1)
        assert len(seen) == 1 and count == np.count_nonzero(rows[:, 0] > 128)
        np.testing.assert_array_equal(got, rows[:, :1])
