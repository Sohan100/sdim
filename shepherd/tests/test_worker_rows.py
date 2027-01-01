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
