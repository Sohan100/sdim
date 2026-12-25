"""
`convert` of a small file without NumPy, which takes longer to import than such a file takes to convert.

This route only ever succeeds or gives up.  Whatever it does not cover, and whatever goes wrong on the way, a
broken input included, returns False with nothing written, and the caller converts with sdim._shots from the
start.  So every refusal and every error message has one home, and the bytes written are the same.
"""

from __future__ import annotations

import contextlib
import os
import sys

from ._signals import raised_by_signal_handler
from . import _extension
from ._shots import _NATIVE_FORMATS, _SHOT_BYTES, ShotReader, ShotWriter, _default_chunk, _output

# Larger work goes through NumPy, whose import then matters less than its speed: an input of more bytes than
# _LIMIT, more than _VALUES values in all its shots, shots of more than _ROW bytes, or more than _SPLIT_ROWS
# shots to take apart into two files, which is done shot by shot. A sparse file of few
# bytes can hold very many values.
_LIMIT = 1 << 22
_VALUES = 1 << 20
_ROW = 1 << 16
_SPLIT_ROWS = 1 << 16
_CODES = {1: "B", 2: "H", 4: "I"}
_BIT = [bytes((byte >> bit) & 1 for byte in range(256)) for bit in range(8)]


class _GiveUp(Exception):
    pass


def _table(data, rows: int, columns: int, width: int):
    """`data` as the (rows, columns) array that the functions of the extension take."""
    return memoryview(data).cast("B").cast(_CODES[width], (rows, columns))


def _check_residues(data, layout) -> None:
    if layout.width == 1:
        if layout.q < 256 and bytes(data).translate(None, bytes(range(layout.q))):
            raise _GiveUp
    elif data and max(memoryview(data).cast(_CODES[layout.width])) >= layout.q:
        raise _GiveUp


def _unpack_bits(data: bytes, columns: int) -> bytes:
    """The rows of a b8 file at q = 2 as one byte per column."""
    out = bytearray(8 * len(data))
    for bit in range(8):
        out[bit::8] = data.translate(_BIT[bit])
    width = 8 * ((columns + 7) // 8)
    for unused in range(width, columns, -1):        # the bits past the last column, one column at a time
        del out[unused - 1::unused]
    return bytes(out)


def _pack_bits(values: bytes, rows: int, columns: int) -> bytes:
    """One byte per column, each 0 or 1, as the rows of a b8 file at q = 2."""
    width = 8 * ((columns + 7) // 8)
    padded = bytearray(rows * width)
    if rows < columns:
        for row in range(rows):
            padded[row * width:row * width + columns] = values[row * columns:(row + 1) * columns]
    else:
        for column in range(columns):
            padded[column::width] = values[column::columns]
    packed = 0
    for bit in range(8):                            # a byte holds 0 or 1, so no shift leaves it
        packed |= int.from_bytes(padded[bit::8], "little") << bit
    return packed.to_bytes(rows * width // 8, "little")


def _blocks(reader: ShotReader, native):
    """(values as bytes, rows) of the file of `reader`, in pieces."""
    layout = reader._layout
    format, n, width = layout.format, layout.columns, layout.width
    if format in ("b8", "ptb64"):
        parts = [reader._body.read(_LIMIT)]
        while parts[-1]:
            parts.append(reader._body.read(_LIMIT))
        data = b"".join(parts)
        record = 8 * n * layout.planes if format == "ptb64" else (n + 7) // 8 if layout.q == 2 else n * width
        if len(data) % record:
            raise _GiveUp
        rows = len(data) // record * (64 if format == "ptb64" else 1)
        if rows * n > _VALUES:
            raise _GiveUp
        if format == "ptb64":
            values = bytearray(rows * n * width)
            if rows:
                native.shots_unpack_planes(layout.planes, data, 0, _table(values, rows, n, width))
            values = bytes(values)
        else:
            values = _unpack_bits(data, n) if layout.q == 2 else data
        _check_residues(values, layout)
        reader._decoded = rows
        yield values, rows
        reader._finish()
        return
    while True:
        cap = min(len(reader._data) - reader._at + 1, _default_chunk(layout), _VALUES // n + 1)
        out = bytearray(cap * n * width)
        done, at, code, _, _ = native.shots_decode(_NATIVE_FORMATS[format], layout.q, layout.counts, width,
                                                   reader._data, reader._at, reader._final,
                                                   _table(out, cap, n, width))
        if code:
            raise _GiveUp
        moved, reader._at = at != reader._at, at
        if done:
            reader._decoded += done
            if reader._decoded * n > _VALUES:
                raise _GiveUp
            yield bytes(memoryview(out)[:done * n * width]), done
        elif reader._final and not moved:
            reader._finish()
            return
        elif not moved:
            if len(reader._data) - reader._at > _SHOT_BYTES + 64 * n:
                raise _GiveUp
            reader._more()


class _Encoder:
    """Writes pieces of values through a ShotWriter, which has made the header and makes the end marker."""

    def __init__(self, writer: ShotWriter, native):
        self.writer, self.native, self.rest = writer, native, b""

    def write(self, values: bytes, rows: int) -> None:
        layout = self.writer._layout
        n, width = layout.columns, layout.width
        self.writer.shots += rows
        if layout.format == "ptb64":
            values = self.rest + values
            whole = len(values) // (64 * n * width) * 64
            self.rest = values[whole * n * width:]
            if whole:
                self.writer._file.write(self.native.shots_pack_planes(layout.planes, _table(
                    values[:whole * n * width], whole, n, width)))
        elif not rows:
            return
        elif layout.format == "b8":
            self.writer._file.write(_pack_bits(values, rows, n) if layout.q == 2 else values)
        else:
            self.writer._file.write(self.native.shots_encode(
                _NATIVE_FORMATS[layout.format], layout.q, layout.counts, width, _table(values, rows, n, width)))

    def check_whole(self) -> None:
        if self.rest:
            raise _GiveUp


def _columns_from(values: bytes, rows: int, row: int, start: int, stop: int) -> bytes:
    return b"".join(values[at + start:at + stop] for at in range(0, rows * row, row))


def _plain_file(path) -> bool:
    return path is not None and (os.path.isfile(path) or not os.path.exists(path))


def convert(args, source, counts: tuple, q: int) -> bool:
    """Whether the files of `convert` have been written."""
    native = _extension.load()
    split = args.obs_out is not None
    if (not native or sys.byteorder != "little" or not isinstance(source, str) or not _plain_file(args.out)
            or (split and not _plain_file(args.obs_out))):
        return False
    nm, nd, no = counts
    main = nm + nd if split else nm + nd + no
    if not main or (split and not no) or (nm + nd + no) * (1 if q <= 256 else 2 if q <= 65536 else 4) > _ROW:
        return False
    try:
        if not os.path.isfile(source) or os.path.getsize(source) > _LIMIT:
            return False
        with ShotReader(source, args.in_format, num_measurements=nm, num_detectors=nd, num_observables=no,
                        dimension=q) as reader:
            with _output(args.out) as target, (_output(args.obs_out) if split else contextlib.nullcontext()) as also:
                with (ShotWriter(also, args.obs_out_format, num_observables=no, dimension=q) if split
                      else contextlib.nullcontext()) as observables, \
                        ShotWriter(target, args.out_format, num_measurements=nm, num_detectors=nd,
                                   num_observables=0 if split else no, dimension=q) as writer:
                    first = _Encoder(writer, native)
                    second = _Encoder(observables, native) if split else None
                    size = reader._layout.width
                    for values, rows in _blocks(reader, native):
                        if split:
                            if reader._decoded > _SPLIT_ROWS:
                                raise _GiveUp
                            row = reader._layout.columns * size
                            second.write(_columns_from(values, rows, row, main * size, row), rows)
                            values = _columns_from(values, rows, row, 0, main * size)
                        first.write(values, rows)
                    first.check_whole()
                    if split:
                        second.check_whole()
    except Exception as caught:       # whatever it was, the other route meets it again and says it
        if raised_by_signal_handler(caught):
            raise
        return False
    return True
