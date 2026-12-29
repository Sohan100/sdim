"""The frame sampler and the event sampler must map every word to the same choice."""

import sys

import numpy as np
import pytest

from sdim import _frame_forward as frame
from sdim import _poisson_tables as tables


@pytest.mark.parametrize("weights", [
    (1,), (0, 1, 0, 0), (1, 0, 1), (1, 1, 1), ((1 << 63) - 1, (1 << 63) + 1),
    (1 << 1074, 1, 0, (1 << 1169) - 19, 1 << 1297),
    tuple((i * 23) % 13 for i in range(1025)),
])
def test_frame_and_event_choices(weights):
    entries = list(weights)
    table = tables.choice_table(entries)
    assert entries == list(weights)
    bits, cells = frame._choice_cells(weights)
    assert bits == table.bits == max(1, (len(weights) - 1).bit_length())
    assert table.threshold.dtype == np.uint64 and table.alias.dtype == np.uint32
    assert cells.dtype == np.uint64 and cells.shape == (2 << bits,) and cells.flags.c_contiguous
    assert cells[::2].tobytes() == table.threshold.tobytes()
    assert cells[1::2].tobytes() == table.alias.astype(np.uint64).tobytes()

    # Count how many of the 2**64 words decode to each choice, including padded cells.
    room = 1 << (64 - bits)
    count = [0] * (1 << bits)
    for index, (cut, other) in enumerate(cells.reshape(-1, 2).tolist()):
        assert 0 <= cut < room and 0 <= other < len(weights)
        count[index] += cut
        count[other] += room - cut
    total = sum(weights)
    assigned = partial = 0
    for i, w in enumerate(weights):
        assigned += count[i]
        partial += w
        assert assigned == (partial << 64) // total
    assert not any(count[len(weights):])


@pytest.mark.parametrize("weights", [(), (0,), (0, 0), (-1, 2), (1 << 1024, -1, 1)])
def test_bad_weights_refused_by_both_readers(weights):
    for make in tables.choice_weights, tables.choice_table, frame._choice_cells:
        with pytest.raises(ValueError, match="a choice needs weights"):
            make(weights)


def test_frame_choices_need_no_count_tables(monkeypatch):
    # Bypass the cache. The count tables are loaded separately if the run needs them.
    monkeypatch.setitem(sys.modules, tables.__name__, None)
    bits, cells = frame._choice_cells.__wrapped__((1 << 1024, 0, 1 << 1024))
    assert bits == 2
    assert cells.tolist() == [0, 0, 0, 2, 0, 0, 0, 2]
