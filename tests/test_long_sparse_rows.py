"""Long rows of an error model at q = 2 with few ones: every way to write them gives the same values (native/src/poisson_out.cpp)."""

import random

import numpy as np
import pytest

from sdim import _backend
from sdim._dem_event_sampler import _EventRows
from sdim.dem import DetectorErrorModel, ErrorMechanism

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="these are the writers of the extension")


@pytest.mark.parametrize("isa", _backend.native_supported_isas())
def test_stream_byte_rows_across_cache_lines(isa):
    """Five rows starting 8 bytes into a line give partial ends and all three AVX2 splits between rows."""
    shots, widths = 5, (1320, 2056)
    bits = np.random.default_rng(5).integers(256, size=(shots, sum(widths) // 8), dtype=np.uint8)
    wanted = np.unpackbits(bits, axis=1, bitorder="little")
    rooms = [np.full(shots * w + 192, 77, np.uint8) for w in widths]
    starts = [64 + (8 - room.ctypes.data) % 64 for room in rooms]
    out = [room[i:i + shots * w].reshape(shots, w) for room, i, w in zip(rooms, starts, widths)]
    _backend._native().write_event_rows(bits, 0, *out, *widths, False, True, isa)
    np.testing.assert_array_equal(np.concatenate(out, axis=1), wanted)
    for room, i, rows in zip(rooms, starts, out):
        assert (room[:i] == 77).all() and (room[i + rows.size:] == 77).all()


@pytest.mark.parametrize("isa", _backend.native_supported_isas())
def test_short_byte_rows_keep_the_last_store_inside_the_array(isa):
    rng = np.random.default_rng(1039)
    for widths in ((2, 1), (8, 2), (24, 1), (24, 31), (31, 32), (32, 32), (33, 3)):
        for shots in (1, 2, 15, 16, 17, 65, 1024):
            bits = rng.integers(256, size=(shots, (sum(widths) + 7) // 8), dtype=np.uint8)
            wanted = np.unpackbits(bits, axis=1, count=sum(widths), bitorder="little")
            for stream in (False, True):
                rooms = [np.full(shots * w + 35, 77, np.uint8) for w in widths]
                out = [room[3:-32].reshape(shots, w) for room, w in zip(rooms, widths)]
                _backend._native().write_event_rows(bits, 0, *out, *widths, False, stream, isa)
                np.testing.assert_array_equal(np.concatenate(out, axis=1), wanted)
                for room in rooms:
                    assert (room[:3] == 77).all() and (room[-32:] == 77).all()


# Around the 4,096 bytes from which on a row can be cleared first, for values of 1, 2, 4 and 8 bytes.
@pytest.mark.parametrize("detectors", (511, 512, 513, 1024, 1027, 2050, 4095, 4096, 4097, 6560))
@pytest.mark.parametrize("dense", (False, True))
def test_every_way_to_write(detectors, dense):
    rng = random.Random(detectors)
    errors = [ErrorMechanism(0.8 if dense else 0.008, [dict.fromkeys((*rng.sample(range(detectors), 3), detectors), 1)]) for _ in range(600)]
    errors.append(ErrorMechanism(0.02, [{detectors - 1: 1}]))
    stream = _EventRows(DetectorErrorModel(2, detectors, 1, errors), 5)
    rows, columns = stream._rows, stream._columns
    assert columns == (detectors, 1)
    for shots in (3, 700):
        for isa in _backend.native_supported_isas():
            bits = np.empty((shots, (detectors + 7) // 8), np.uint8), np.empty((shots, 1), np.uint8)
            rows.sample(0, 0, shots, *bits, *columns, True, _backend.WRITE_ALL, isa)
            wanted = np.unpackbits(bits[0], axis=1, count=detectors, bitorder="little")
            assert wanted.any()
            for dtype in (np.uint8, np.int16, np.int32, np.int64):
                for write in (_backend.WRITE_ALL, _backend.WRITE_STREAM, _backend.WRITE_ONES, _backend.WRITE_CLEAR):
                    room = np.full(shots * detectors + 9, 0 if write == _backend.WRITE_ONES else 77, dtype)
                    before = room.copy()
                    out = room[1:1 + shots * detectors].reshape(shots, detectors)      # not at the start of a cache line
                    rows.sample(0, 0, shots, out, np.zeros((shots, 1), dtype), *columns, False, write, isa)
                    np.testing.assert_array_equal(out, wanted)
                    assert room[0] == before[0] and (room[1 + shots * detectors:] == before[1 + shots * detectors:]).all()


@pytest.mark.parametrize("detectors, observables", [(513, 1320), (720, 2047), (1320, 513), (2047, 720)])
@pytest.mark.parametrize("isa", [name for name in _backend.native_supported_isas() if name != "scalar"])
def test_partial_byte_rows(detectors, observables, isa):
    """The last vector may overlap the next row, including when the observables start partway through a byte."""
    write = _backend._native().write_event_rows
    widths = detectors, observables
    rng = np.random.default_rng(5)
    for shots in (1, 2, 37):      # single row, one overlap, then streaming blocks with a short last block
        bits = rng.integers(256, size=(shots, (sum(widths) + 7) // 8), dtype=np.uint8)
        expected = tuple(np.empty((shots, w), np.uint8) for w in widths)
        write(bits, 0, *expected, *widths, False, False, "scalar")
        for around in (False, True):
            rooms = tuple(np.full(shots * w + 33, 77, np.uint8) for w in widths)
            out = tuple(room[1:-32].reshape(shots, w) for room, w in zip(rooms, widths))
            write(bits, 0, *out, *widths, False, around, isa)
            for room, got, wanted in zip(rooms, out, expected):
                np.testing.assert_array_equal(got, wanted)
                assert room[0] == 77 and (room[-32:] == 77).all()
