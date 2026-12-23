"""Row handling before matching. The dense decoder is the oracle."""
from __future__ import annotations

import numpy as np
import pytest

from shepherd import worker


@pytest.mark.parametrize("width", [1, 13, 257, 9240])
@pytest.mark.parametrize("strided", [False, True])
def test_distinct_byte_rows_preserve_order_and_counts(width, strided, monkeypatch):
    rows = np.zeros((12, width * 2), dtype=np.uint8)
    rows = rows[:, ::2] if strided else rows[:, :width].copy()
    rows[[0, 3, 4, 6], -1] = [1, 255, 1, 128]
    rows[[2, 9], 0] = 255
    unique, back = np.unique(rows, axis=0, return_inverse=True)
    back = back.reshape(-1)

    class Recorder:
        takes_narrow_detections = True

        def decode_shots(self, detections):
            np.testing.assert_array_equal(detections, unique)
            ids = np.arange(len(detections))
            self.last_sparse_rows = ids % 2 == 0
            return ids[:, None]

    original = np.unique

    def no_column_sort(a, *args, **kwargs):
        assert a.ndim == 1
        return original(a, *args, **kwargs)

    monkeypatch.setattr(np, "unique", no_column_sort)
    predictions, count = worker._decode_batch_counted(Recorder(), rows, 1)
    np.testing.assert_array_equal(predictions[:, 0], back)
    assert count == np.count_nonzero(back % 2 == 0)
