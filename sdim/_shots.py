"""
Files of shots in Stim's formats 01, b8, r8, hits, dets and ptb64.

At q = 2 the files are byte for byte what Stim writes, with no header, and the readers accept what
Stim's accept.

At q > 2 a file starts with one line that names the version of the format, q, the format and the
number of columns, ends with a line that counts its shots (docs/shot-files.md), and between them
holds, per shot:

    01     the residues, separated by commas
    b8     each residue in the fewest whole bytes that hold q - 1 (1, 2 or 4), little-endian
    r8     Stim's runs of zeros, with each nonzero's value after its run in those bytes
    hits   index=value of each nonzero, separated by commas
    dets   "shot D0=2 L1=6" (M, D and L as in Stim)
    ptb64  per 64 shots and per column, one uint64 per bit of q - 1, low bit first

Every reader refuses a value of q or more.  A row holds num_measurements, then num_detectors, then
num_observables columns; only dets tells them apart.  Readers and writers work in pieces, so a file
can be larger than memory.

sdim._native parses the text formats and r8 (native/src/shot_text.cpp).  The functions _py_encode
and _py_decode are its Python route, with the same bytes and the same errors.
"""

from __future__ import annotations

import contextlib
import errno
import importlib
import operator
import os
import re
import stat
import uuid
from typing import TYPE_CHECKING

from ._signals import raised_by_signal_handler

if TYPE_CHECKING:
    import numpy as np

    from . import _backend
else:

    class _Later:
        """A module under `name`, imported at its first use: `convert` of a small file needs neither."""

        def __init__(self, name: str, module: str):
            self._name, self._module = name, module

        def __getattr__(self, attribute):
            module = importlib.import_module(self._module, __package__)
            importlib.import_module("._tls", __package__)      # right after NumPy loads; see sdim/_tls.py
            globals()[self._name] = module
            return getattr(module, attribute)

    np = _Later("np", "numpy")
    _backend = _Later("_backend", "._backend")

__all__ = ["FORMATS", "ShotFileError", "ShotReader", "ShotWriter", "convert_shots", "iter_shots", "read_shots",
           "sample_to_file", "write_shots"]

FORMATS = ("01", "b8", "r8", "hits", "dets", "ptb64")
_TEXT = ("01", "hits", "dets")
_NATIVE_FORMATS = {"01": 0, "hits": 1, "dets": 2, "r8": 3}
# The error codes of shots_decode.
_CUT, _CHARACTER, _SHORT, _LONG, _INDEX, _VALUE, _TWICE, _PAST, _HUGE = range(1, 10)
_MAGIC = b"sdim-shots "
_VERSION = 1
_HEADER = re.compile(rb"sdim-shots ([0-9]{1,9}) q=([0-9]{1,10}) format=([a-z0-9]{1,8}) columns=([0-9]{1,18})\n")
_END = re.compile(rb"sdim-end rows=([0-9]{20})\n")
_END_BYTES = len(b"sdim-end rows=%020d\n" % 0)     # one width, so a reader can hold it back
_BLOCK = 1 << 20              # bytes read at a time
_CHUNK_BYTES = 1 << 24        # decoded values of a default chunk
# One shot of text or r8 may take this many bytes and 64 more per column; only repeated indices,
# leading zeros or blank lines make one longer.
_SHOT_BYTES = 1 << 24
_MAX_EMPTY_SHOTS = 1 << 32     # shots of no columns in b8 or ptb64, which the end marker alone counts


class ShotFileError(ValueError):
    """A shot file that does not hold what its format says.  The message names the line or byte."""


class _Layout:
    """The columns of a shot and the dimension q."""

    def __init__(self, format: str, counts: tuple, q: int):
        if format not in FORMATS:
            raise ValueError(f"format must be one of {', '.join(FORMATS)}, not {format!r}.")
        self.format = format
        self.counts = counts
        self.columns = sum(counts)
        self.q = q
        self.width = 1 if q <= 256 else 2 if q <= 65536 else 4
        self.planes = (q - 1).bit_length()
        self.header = b"" if q == 2 else b"%s%d q=%d format=%s columns=%d\n" % (
            _MAGIC, _VERSION, q, format.encode(), self.columns)

    @property
    def values(self) -> np.dtype:
        return np.dtype(f"u{self.width}")


def _check_counts(num_measurements, num_detectors, num_observables) -> tuple:
    counts = tuple(operator.index(c) for c in (num_measurements, num_detectors, num_observables))
    if min(counts) < 0:
        raise ValueError("The numbers of columns cannot be negative.")
    return counts


def _check_dimension(dimension) -> int:
    dimension = operator.index(dimension)
    if not 2 <= dimension < 2 ** 31:
        raise ValueError(f"dimension must be from 2 to 2**31 - 1, not {dimension}.")
    return dimension


# ---------------------------------------------------------------------------
# Encoding: (shots, columns) values of layout.values -> bytes.

def _encode(layout: _Layout, values: np.ndarray):
    """The bytes of the shots, as bytes or, for b8 at q > 2, as the array that holds them."""
    format, q = layout.format, layout.q
    shots, n = values.shape
    if format == "b8":
        if q == 2:
            return np.packbits(values, axis=1, bitorder="little").tobytes()
        return np.ascontiguousarray(values, dtype=f"<u{layout.width}")
    if format == "01" and q == 2:
        native = _backend._native()
        if native is not None and values.dtype == np.uint8:
            return native.shots_lines(values)
        lines = np.full((shots, n + 1), ord("\n"), dtype=np.uint8)
        lines[:, :n] = values + ord("0")
        return lines.tobytes()
    if format == "ptb64":
        if not n or not shots:
            return b""
        native = _backend._native()
        if native is not None:
            return native.shots_pack_planes(layout.planes, values)
        groups = values.reshape(shots // 64, 64, n)
        # (groups, columns, planes, 64 shots), then 8 bytes of the 64 bits.
        bits = np.stack([(groups >> p) & 1 for p in range(layout.planes)], axis=1).transpose(0, 3, 1, 2)
        return np.packbits(bits.astype(np.uint8), axis=3, bitorder="little").tobytes()
    native = _backend._native()
    if native is None:
        return _py_encode(layout, values)
    return native.shots_encode(_NATIVE_FORMATS[format], q, layout.counts, layout.width, values)


def _py_encode(layout: _Layout, values: np.ndarray) -> bytes:
    """sdim._native.shots_encode in Python."""
    format, qudits, n = layout.format, layout.q > 2, layout.columns
    names = [f"{kind}{i}" for kind, count in zip("MDL", layout.counts) for i in range(count)] if format == "dets" else []
    out = bytearray()

    def run(zeros):
        while zeros >= 255:
            out.append(255)
            zeros -= 255
        out.append(zeros)

    for row in values.tolist():
        if format == "01":
            out += ("," if qudits else "").join(map(str, row)).encode() + b"\n"
        elif format == "hits":
            out += ",".join(f"{c}={v}" if qudits else str(c) for c, v in enumerate(row) if v).encode() + b"\n"
        elif format == "dets":
            out += "".join([" " + (f"{name}={v}" if qudits else name) for name, v in zip(names, row) if v]
                           ).join(("shot", "\n")).encode()
        else:
            following = 0
            for c, v in enumerate(row):
                if not v:
                    continue
                run(c - following)
                following = c + 1
                if qudits:
                    out += v.to_bytes(layout.width, "little")
            run(n - following)
    return bytes(out)


# ---------------------------------------------------------------------------
# Decoding: up to `rows` whole shots of data[start:], as (values, position after them, error).
# An error is (code, position, detail); `final` says that no bytes follow data.

def _decode(layout: _Layout, data: bytes, start: int, final: bool, rows: int) -> tuple:
    format, n, q = layout.format, layout.columns, layout.q
    left = len(data) - start
    if format == "ptb64":
        record = 8 * n * layout.planes
        if not record:
            return _fixed_end(layout, start, left, final)
        groups = min((rows + 63) // 64, left // record)
        native = _backend._native()
        if native is None:
            raw = np.frombuffer(data, np.uint8, groups * record, start).reshape(groups, n, layout.planes, 8)
            bits = np.unpackbits(raw, axis=3, bitorder="little")
            values = np.zeros((groups, n, 64), dtype=layout.values)
            for p in range(layout.planes):
                values |= bits[:, :, p].astype(layout.values) << layout.values.type(p)
            values = values.transpose(0, 2, 1).reshape(64 * groups, n)
        else:
            values = np.empty((64 * groups, n), dtype=layout.values)
            native.shots_unpack_planes(layout.planes, data, start, values)
        bad = values >= q
        if bad.any():
            shot, column = divmod(int(np.argmax(bad)), n)
            position = start + (shot // 64) * record + column * layout.planes * 8
            return values[:shot // 64 * 64], start, (_VALUE, position, int(values[shot, column]))
        error = None
        if final and 64 * groups < rows and left - groups * record:
            error = (_CUT, start + groups * record, record)
        return values, start + groups * record, error
    if format == "01" and q == 2 and left >= n + 1:
        # The layout as written: rows of n characters 0 or 1 and a newline.
        shots = min(rows, left // (n + 1))
        lines = np.frombuffer(data, np.uint8, shots * (n + 1), start).reshape(shots, n + 1)
        values = lines[:, :n] - ord("0")
        good = (lines[:, n] == ord("\n")) & (values <= 1).all(axis=1)
        shots = shots if good.all() else int(np.argmin(good))
        if shots:
            return values[:shots], start + shots * (n + 1), None
    # Room for the shots the bytes can hold: every shot of these formats takes at least one byte.
    out = np.empty((min(rows, left + 1, _default_chunk(layout)), n), dtype=layout.values)
    native = _backend._native()
    if native is None:
        done, consumed, code, position, detail = _py_decode(layout, data, start, final, out)
    else:
        done, consumed, code, position, detail = native.shots_decode(
            _NATIVE_FORMATS[format], q, layout.counts, layout.width, data, start, final, out)
    return out[:done], consumed, (code, position, detail) if code else None


def _fixed_end(layout, start, left, final) -> tuple:
    """ptb64 with no columns: a file holds no bytes, and so no shots."""
    values = np.empty((0, layout.columns), dtype=layout.values)
    return values, start, (_CHARACTER, start, -1) if left and final else None


class _Stop(Exception):
    def __init__(self, code=None, position=0, detail=0):
        self.error = None if code is None else (code, position, detail)


def _py_decode(layout: _Layout, data: bytes, start: int, final: bool, out: np.ndarray) -> tuple:
    """sdim._native.shots_decode in Python."""
    format, n, q = layout.format, layout.columns, layout.q
    qudits, size = q > 2, len(data)
    at = start

    def starved():
        # Running out of bytes is a cut shot at the end of the file, and a wait for more otherwise.
        raise _Stop(_CUT, size) if final else _Stop()

    def peek():
        if at >= size:
            starved()
        return data[at]

    def number():
        nonlocal at
        if not 48 <= peek() <= 57:
            raise _Stop(_CHARACTER, at, data[at])
        first = at
        while at < size and 48 <= data[at] <= 57:
            at += 1
        if at >= size and not final:
            raise _Stop()
        digits = data[first:at].lstrip(b"0")
        return min(int(digits or b"0"), 1 << 60) if len(digits) <= 19 else 1 << 60

    def newline():
        nonlocal at
        if peek() == 13:
            at += 1
        if peek() != 10:
            raise _Stop(_CHARACTER, at, data[at])
        at += 1

    def put(row, seen, column, position):
        nonlocal at
        value = 1
        if qudits:
            if peek() != ord("="):
                raise _Stop(_CHARACTER, at, data[at])
            at += 1
            first = at
            value = number()
            if value >= q:
                raise _Stop(_VALUE, first, value)
            if column in seen:
                raise _Stop(_TWICE, position, column)
            seen.add(column)
        row[column] = row.get(column, 0) ^ 1 if not qudits and format == "hits" else value

    def shot():
        """The {column: value} of one shot, or None at the end of the data."""
        nonlocal at
        row, seen = {}, set()
        if format == "dets":
            while at < size and data[at] in (32, 9, 10, 13):
                at += 1
        if at >= size:
            if final:
                return None
            raise _Stop()
        if format == "01":
            for c in range(n):
                if peek() in (10, 13):
                    raise _Stop(_SHORT, at, c)
                if not qudits:
                    if data[at] not in (48, 49):
                        raise _Stop(_CHARACTER, at, data[at])
                    row[c] = data[at] - 48
                    at += 1
                    continue
                if c:
                    if data[at] != ord(","):
                        raise _Stop(_CHARACTER, at, data[at])
                    at += 1
                first = at
                value = number()
                if value >= q:
                    raise _Stop(_VALUE, first, value)
                row[c] = value
            if at < size and data[at] not in (10, 13):
                raise _Stop(_LONG, at, n)
            newline()
        elif format == "hits":
            if data[at] in (10, 13):
                newline()
                return row
            while True:
                first = at
                column = number()
                if column >= n:
                    raise _Stop(_INDEX, first, column)
                put(row, seen, column, first)
                # As Stim reads it: one "\r" may stand before the comma as before the newline.
                if at < size and data[at] == 13:
                    at += 1
                if peek() != ord(","):
                    if data[at] != 10:
                        raise _Stop(_CHARACTER, at, data[at])
                    at += 1
                    return row
                at += 1
        elif format == "dets":
            for letter in b"shot":
                if peek() != letter:
                    raise _Stop(_CHARACTER, at, data[at])
                at += 1
            while True:
                # One "\r" may stand before the space, the newline or the end of the file.
                if at < size and data[at] == 13:
                    at += 1
                if at >= size:
                    if final:
                        return row
                    raise _Stop()
                if data[at] == 10:
                    at += 1
                    return row
                if data[at] != 32:
                    raise _Stop(_CHARACTER, at, data[at])
                at += 1
                first = at
                kind = b"MDL".find(peek())
                if kind < 0:
                    raise _Stop(_CHARACTER, at, data[at])
                at += 1
                index = number()
                if index >= layout.counts[kind]:
                    raise _Stop(_INDEX, first, index)
                put(row, seen, index + sum(layout.counts[:kind]), first)
        else:
            position = 0
            while True:
                peek()
                first = at
                byte = data[at]
                at += 1
                position += byte
                if position > n:
                    raise _Stop(_PAST, first, position)
                if byte == 255:
                    continue
                if position == n:
                    break
                value = 1
                if qudits:
                    if size - at < layout.width:
                        at = size
                        starved()
                    value = int.from_bytes(data[at:at + layout.width], "little")
                    if value >= q or value == 0:
                        raise _Stop(_VALUE, at, value)
                    at += layout.width
                row[position] = value
                position += 1
        return row

    done, consumed = 0, start
    while done < out.shape[0]:
        try:
            row = shot()
        except _Stop as stop:
            code, position, detail = stop.error or (0, 0, 0)
            # A cut r8 shot is named by the byte it starts at, as a cut b8 record is.
            if code == _CUT and format == "r8":
                position = consumed
            return done, consumed, code, position, detail
        if row is None:
            return done, at, 0, 0, 0
        out[done] = 0
        for column, value in row.items():
            out[done, column] = value
        done, consumed = done + 1, at
    return done, consumed, 0, 0, 0


# ---------------------------------------------------------------------------
# Readers and writers.

class _Body:
    """
    A file without its end marker: `left` bytes from here, or, with left None (a pipe), everything but
    the last _END_BYTES bytes, which are `kept` once the file has ended.
    """

    def __init__(self, file, left: int | None):
        self.file, self.left, self.kept = file, left, b""

    def read(self, size: int) -> bytes:
        if self.left is not None:
            data = self.file.read(min(size, self.left))
            self.left -= len(data)
            return data
        while len(self.kept) < size + _END_BYTES:
            more = self.file.read(size + _END_BYTES - len(self.kept))
            if not more:
                break
            self.kept += more
        take = max(0, min(size, len(self.kept) - _END_BYTES))
        data, self.kept = self.kept[:take], self.kept[take:]
        return data

    def readinto(self, view) -> int:
        data = self.read(len(view))
        view[:len(data)] = data
        return len(data)


class ShotReader:
    """
    Reads a shot file in pieces.

    Args:
        path: The file, or a binary file object to read from, which close() leaves open.
        format (str): One of FORMATS.
        num_measurements, num_detectors, num_observables (int): The columns of a shot.
        dimension (int, optional): 2 by default.  A file with q > 2 names q in its header, which this
            must agree with; None takes it from there.

    Attributes:
        dimension (int), columns (int), dtype (np.dtype): The narrowest unsigned dtype that holds q - 1.
    """

    def __init__(self, path, format: str, *, num_measurements: int = 0, num_detectors: int = 0,
                 num_observables: int = 0, dimension=2):
        counts = _check_counts(num_measurements, num_detectors, num_observables)
        q = None if dimension is None else _check_dimension(dimension)
        if format not in FORMATS:
            raise ValueError(f"format must be one of {', '.join(FORMATS)}, not {format!r}.")
        self._owned = not hasattr(path, "read")
        self.path = os.fspath(path) if self._owned else str(getattr(path, "name", "<stream>"))
        self._file = open(self.path, "rb") if self._owned else path
        self._data, self._at = b"", 0
        self._offset, self._lines = 0, 0          # of _data[0] in the file (b8: of the next record)
        self._pending = None
        self._final = False
        self._format, self._columns = format, sum(counts)
        try:
            self._body = self._file            # the file up to its end marker
            self._expected, self._decoded = None, 0
            if q != 2:
                q = self._read_header(q, format, sum(counts))
                self._body = self._open_body()
            self._layout = _Layout(format, counts, q)
        except BaseException:
            self.close()
            raise
        self.dimension, self.columns = q, self._layout.columns

    @property
    def dtype(self) -> np.dtype:
        return self._layout.values

    def _read_header(self, dimension, format, columns):
        def broken(what):
            return ShotFileError(f"{self.path}: line 1: {what}.")

        line = self._file.readline(128)
        found = _HEADER.fullmatch(line)
        if not line.startswith(_MAGIC) or not found:
            raise broken(f"a file with q > 2 starts with a line \"sdim-shots 1 q=... format=... columns=...\", "
                         f"not {line[:60]!r}")
        version, q, named, count = int(found[1]), int(found[2]), found[3].decode(), int(found[4])
        if version != _VERSION:
            raise broken(f"the file is version {version} of the format, and this reader knows {_VERSION}")
        if not 3 <= q < 2 ** 31:
            raise broken(f"q={q} is not a dimension a file has a header for")
        if dimension is not None and q != dimension:
            raise broken(f"the file has q={q}, and dimension={dimension} was asked for")
        if named != format:
            raise broken(f"the file has format={named}, and {format} was asked for")
        if count != columns:
            raise broken(f"the file has columns={count}, and {columns} were asked for")
        self._offset, self._lines = len(line), 1
        return q

    def _open_body(self):
        status = _status(self._file)
        if status is None or not stat.S_ISREG(status.st_mode):
            return _Body(self._file, None)      # the marker is read when the file ends
        start = self._file.tell()
        end = max(start, status.st_size - _END_BYTES)
        self._file.seek(end)
        self._read_marker(self._file.read(), end)
        self._file.seek(start)
        return _Body(self._file, end - start)

    def _read_marker(self, marker: bytes, position: int):
        found = _END.fullmatch(marker)
        if not found:
            raise ShotFileError(f"{self.path}: byte {position}: the file does not end with its end marker "
                                "\"sdim-end rows=...\"; it was cut off or is not whole.")
        self._expected = int(found[1])
        layout = getattr(self, "_layout", None)
        columns = self._columns
        if (layout.format if layout else self._format) in ("b8", "ptb64") and not columns \
                and self._expected > _MAX_EMPTY_SHOTS:
            raise ShotFileError(f"{self.path}: byte {position}: the end marker says {self._expected} shots of no "
                                f"columns, and this reader takes at most {_MAX_EMPTY_SHOTS}.")

    def _finish(self):
        """At the end of the shots: there are as many as the marker says."""
        if self._layout.q == 2:
            return
        if self._expected is None:
            self._read_marker(self._body.kept, self._offset)
        if self._decoded != self._expected:
            raise ShotFileError(f"{self.path}: the file holds {self._decoded} shots and its end marker says "
                                f"{self._expected}.")

    def close(self):
        if self._owned:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _more(self):
        """Drops the bytes already decoded and reads a block more."""
        used = self._data[:self._at]
        self._offset += len(used)
        self._lines += used.count(b"\n")
        rest = self._data[self._at:]
        block = self._body.read(max(_BLOCK, len(rest)))        # doubles for a shot longer than a block
        self._data, self._at = rest + block, 0
        self._final = not block

    def _read_b8(self, shots: int) -> np.ndarray:
        """
        The next records of a b8 file, read straight into the array returned: at q > 2 the
        (rows, columns) values, at q = 2 the (rows, bytes) packed rows.
        """
        layout = self._layout
        q, n = layout.q, layout.columns
        record = (n + 7) // 8 if q == 2 else n * layout.width
        if not record:
            return self._empty_rows(shots)
        status = _status(self._file)
        if status is not None and stat.S_ISREG(status.st_mode):
            left = self._body.left if q != 2 else max(0, status.st_size - self._file.tell())
            rows = min(shots, -(-left // record))
        else:
            rows = min(shots, max(1, _CHUNK_BYTES // record))
        raw = np.empty((rows, record), dtype=np.uint8)
        view, have = memoryview(raw).cast("B") if raw.size else memoryview(b""), 0
        while have < raw.size:
            got = self._body.readinto(view[have:])
            if not got:
                break
            have += got
        rows = have // record
        raw = raw[:rows]
        if q == 2:
            if n % 8:
                raw[:, -1] &= (1 << n % 8) - 1      # the bits past the last column, as Stim drops them
            values = raw
        else:
            values = raw.view(f"<u{layout.width}").reshape(rows, n)
            if values.size and int(values.max()) >= q:
                k = int(np.argmax(values >= q))
                raise self._error(_VALUE, k * layout.width, int(values.flat[k]))
        if have % record:
            raise self._error(_CUT, rows * record, record)
        self._offset += have
        self._decoded += rows
        if shots and not rows:
            self._finish()
        return values

    def _empty_rows(self, shots: int) -> np.ndarray:
        """b8 and ptb64 with no columns hold no bytes: at q > 2 the end marker says how many shots."""
        layout = self._layout
        if shots and self._body.read(1):
            raise self._error(_CHARACTER, 0, -1)
        if layout.q != 2 and self._expected is None:
            self._read_marker(self._body.kept, self._offset)
        rows = 0 if layout.q == 2 else max(0, min(shots, self._expected - self._decoded))
        self._decoded += rows
        return np.empty((rows, 0), dtype=layout.values)

    def read(self, shots: int) -> np.ndarray:
        """The next `shots` shots, (rows, columns) of self.dtype; fewer rows only at the end of the file."""
        if self._layout.format == "b8":
            values = self._read_b8(shots)
            if self.dimension != 2:
                return values.astype(self.dtype, copy=False)
            if not values.shape[1]:
                return np.empty((values.shape[0], self.columns), dtype=self.dtype)
            return np.unpackbits(values, axis=1, count=self.columns, bitorder="little")
        if self._layout.format == "ptb64" and not self.columns:
            return self._empty_rows(shots).astype(self.dtype)
        parts, have = [], 0
        while have < shots:
            if self._pending is None:
                values, at, error = _decode(self._layout, self._data, self._at, self._final, shots - have)
                if error is not None:
                    raise self._error(*error)
                moved, self._at = at != self._at, at
                if not values.shape[0]:
                    if self._final and not moved:
                        self._finish()
                        break
                    if not moved:
                        if len(self._data) - self._at > _SHOT_BYTES + 64 * self.columns:
                            raise self._error(_HUGE, self._at, _SHOT_BYTES + 64 * self.columns)
                        self._more()
                    continue
                self._pending = values
                self._decoded += values.shape[0]
            take = self._pending[:shots - have]
            self._pending = self._pending[take.shape[0]:] if take.shape[0] < self._pending.shape[0] else None
            parts.append(take)
            have += take.shape[0]
        if not parts:
            return np.empty((0, self.columns), dtype=self.dtype)
        if len(parts) == 1:
            return np.require(parts[0], dtype=self.dtype, requirements=("C", "W"))
        return np.concatenate(parts).astype(self.dtype, copy=False)

    def _error(self, code, position, detail) -> ShotFileError:
        format = self._layout.format
        if format in _TEXT:
            newlines = self._data.count(b"\n", 0, position)
            where = f"line {self._lines + newlines + 1}"
        else:
            where = f"byte {self._offset + position}"
        if code == _CUT:
            what = "the file ends inside a shot" + (f" of {detail} bytes" if format == "b8" else "")
            if format == "ptb64":
                what = f"the file ends inside a group of 64 shots, {detail} bytes"
        elif code == _CHARACTER:
            what = ("a file of shots with no columns holds no bytes" if detail < 0 else
                    f"unexpected character {bytes([detail])!r}")
        elif code == _SHORT:
            what = f"the line has {detail} of {self.columns} values"
        elif code == _LONG:
            what = f"the line has more than {detail} values"
        elif code == _INDEX:
            what = f"index {detail} is past the last column"
        elif code == _VALUE:
            what = f"{detail} is not a value here, with q = {self.dimension}"
        elif code == _HUGE:
            what = f"a shot of more than {detail} bytes"
        elif code == _TWICE:
            what = f"column {detail} is named twice"
        else:
            what = f"a run of zeros ends at column {detail}, past the {self.columns} columns"
        if format in _TEXT and self.dimension == 2 and not self._offset and self._data.startswith(_MAGIC):
            where, what = "line 1", ("the file starts with sdim-shots, the header of a file with q > 2; "
                                     "pass dimension")
        return ShotFileError(f"{self.path}: {where}: {what}.")


def _status(file):
    """os.fstat of a file object, or None for one without a file descriptor, such as io.BytesIO."""
    try:
        return os.fstat(file.fileno())
    except (AttributeError, OSError) as caught:
        if raised_by_signal_handler(caught):
            raise
        return None


def _default_chunk(layout: _Layout) -> int:
    return max(64, _CHUNK_BYTES // max(1, layout.columns * layout.width) // 64 * 64)


def iter_shots(path, format: str, *, num_measurements: int = 0, num_detectors: int = 0, num_observables: int = 0,
               dimension=2, chunk_shots: int | None = None, dtype="auto", bit_packed: bool = False):
    """
    The shots of a file, as arrays of chunk_shots rows (the last may have fewer).

    dtype and bit_packed are as for read_shots.
    """
    if chunk_shots is not None:
        chunk_shots = operator.index(chunk_shots)
        if chunk_shots < 1:
            raise ValueError(f"chunk_shots must be at least 1, not {chunk_shots}.")
    reader = ShotReader(path, format, num_measurements=num_measurements, num_detectors=num_detectors,
                        num_observables=num_observables, dimension=dimension)
    try:
        convert = _converter(reader.dimension, dtype, bit_packed)
    except BaseException:
        reader.close()
        raise

    def chunks():
        with reader:
            size = chunk_shots or _default_chunk(reader._layout)
            while True:
                if bit_packed and format == "b8" and reader.columns:
                    packed = reader._read_b8(size)
                    if not packed.shape[0]:
                        return
                    yield packed
                    continue
                values = reader.read(size)
                if not values.shape[0]:
                    return
                yield convert(values)
    return chunks()


def _converter(q: int, dtype, bit_packed: bool):
    """values of ShotReader.read -> the arrays asked for."""
    if bit_packed:
        if q != 2:
            raise ValueError(f"bit_packed=True needs qubits (dimension 2), not dimension {q}.")
        return lambda values: np.packbits(values, axis=1, bitorder="little")
    from ._sampling import _sample_dtype

    out = np.dtype(bool) if q == 2 and dtype in (bool, np.bool_) else _sample_dtype(dtype, q)
    return lambda values: values.astype(out, copy=False)


def read_shots(path, format: str, *, num_measurements: int = 0, num_detectors: int = 0, num_observables: int = 0,
               dimension=2, dtype="auto", bit_packed: bool = False, separate_observables: bool = False):
    """
    All the shots of a file.

    Args:
        path, format, num_measurements, num_detectors, num_observables, q: As for ShotReader.
        dtype: "auto" (the narrowest unsigned dtype that holds q - 1), an integer dtype, or bool at q = 2.
        bit_packed (bool): At q = 2, uint8 rows with column c in bit c % 8 of byte c // 8.
        separate_observables (bool): Return (the other columns, the observables).

    Returns:
        np.ndarray: (shots, columns), or a pair of arrays with separate_observables.

    Raises:
        ShotFileError: If the file is broken, naming the line or byte.
    """
    with ShotReader(path, format, num_measurements=num_measurements, num_detectors=num_detectors,
                    num_observables=num_observables, dimension=dimension) as reader:
        convert = _converter(reader.dimension, dtype, bit_packed)
        split = reader.columns - _check_counts(0, 0, num_observables)[2]
        if format in ("b8", "ptb64") and not reader.columns:
            read, size = reader.read, 1 << 62          # the shots hold nothing, so one array takes all
        elif format == "b8":
            # A regular file comes in one read, so there is nothing to join.
            packed = bit_packed and not separate_observables
            read, size = reader._read_b8 if packed else reader.read, 1 << 62
            if packed:
                convert = lambda values: values            # noqa: E731
        else:
            read, size = reader.read, _default_chunk(reader._layout)
        parts = _read_parts(read, size)
    values = np.concatenate(parts[:-1]) if len(parts) > 2 else parts[0]
    if separate_observables:
        return convert(values[:, :split]), convert(values[:, split:])
    return convert(values)


def _read_parts(read, size):
    # A loop ending the with block can jump outside the cleanup on Python 3.13 and 3.14.
    parts = [read(size)]
    while parts[-1].shape[0]:
        parts.append(read(size))
    return parts


class ShotWriter:
    """
    Writes a shot file in pieces.  Use it in a with block, or call close().

    Args:
        path: The file, which is replaced, or a binary file object to write to, which close() flushes and
            leaves open.
        format (str): One of FORMATS.
        num_measurements, num_detectors, num_observables (int): The columns of a shot.  Except for
            dets, all three may stay 0, and the first write then fixes the number of columns.
        dimension (int): q, 2 by default.

    ptb64 holds groups of 64 shots, so close() raises unless the total is a multiple of 64.
    """

    def __init__(self, path, format: str, *, num_measurements: int = 0, num_detectors: int = 0,
                 num_observables: int = 0, dimension: int = 2):
        counts = _check_counts(num_measurements, num_detectors, num_observables)
        self._layout = _Layout(format, counts, _check_dimension(dimension))
        self._known = bool(self._layout.columns)
        self.shots = 0
        self._rest = None              # ptb64: shots that do not fill a group yet
        self._owned = not hasattr(path, "write")
        self.path = os.fspath(path) if self._owned else str(getattr(path, "name", "<stream>"))
        self._file = open(self.path, "wb") if self._owned else path
        self._closed = False
        self._headed = False               # the header waits for the number of columns
        if self._known:
            self._head()

    def _head(self):
        if not self._headed:
            self._file.write(self._layout.header)
            self._headed = True

    def write(self, data, *, bit_packed: bool = False):
        """
        Appends the shots of `data`, (shots, columns) of an integer or bool dtype with values in
        [0, q), or at q = 2 bit-packed uint8 rows.  Bit-packed rows need the column counts.
        """
        layout = self._layout
        data = np.asarray(data)
        if data.dtype.kind not in "biu" or data.ndim != 2:
            raise ValueError(f"data must be a 2-d integer or bool array, not {data.ndim}-d {data.dtype}.")
        if bit_packed:
            if layout.q != 2 or data.dtype != np.uint8:
                raise ValueError("Bit-packed data needs q = 2 and dtype uint8.")
            if not self._known or data.shape[1] != (layout.columns + 7) // 8:
                raise ValueError("Bit-packed data needs the column counts, and ceil(columns / 8) bytes per shot.")
            if layout.format == "b8" and layout.columns:
                if layout.columns % 8 and data.shape[0]:
                    data = data.copy()
                    data[:, -1] &= (1 << layout.columns % 8) - 1
                self._file.write(data.tobytes())
                self.shots += data.shape[0]
                return
            data = np.unpackbits(data, axis=1, count=layout.columns, bitorder="little")
        if not self._known:
            if layout.format == "dets" and data.shape[1]:
                raise ValueError("dets needs num_measurements, num_detectors or num_observables.")
            self._layout = layout = _Layout(layout.format, (data.shape[1], 0, 0), layout.q)
            self._known = True
        self._head()
        if data.shape[1] != layout.columns:
            raise ValueError(f"data must have {layout.columns} columns, not {data.shape[1]}.")
        # A scan only where the dtype can hold something that is not a residue.
        limits = None if data.dtype == bool or not data.size else np.iinfo(data.dtype)
        if limits and ((limits.min < 0 and int(data.min()) < 0)
                       or (limits.max >= layout.q and int(data.max()) >= layout.q)):
            shot, column = np.argwhere((data < 0) | (data >= layout.q))[0]
            raise ValueError(f"data[{shot}, {column}] is {data[shot, column]}, which is not a residue mod {layout.q}.")
        values = np.ascontiguousarray(data, dtype=layout.values)
        self.shots += values.shape[0]
        if layout.format == "ptb64":
            if self._rest is not None:
                values = np.concatenate((self._rest, values))
            whole = values.shape[0] // 64 * 64
            self._rest = values[whole:].copy() if whole < values.shape[0] else None
            values = values[:whole]
        if layout.format == "b8" and layout.q > 2 and self._owned and self._file.seekable():
            # The file holds the array as it is, so its buffer is written without a copy. Not with
            # tofile, which can turn an exception raised during it into a TypeError.
            self._file.write(values.astype(f"<u{layout.width}", copy=False).data)
            return
        piece = _default_chunk(layout)
        for start in range(0, values.shape[0], piece):
            self._file.write(_encode(layout, values[start:start + piece]))

    def _release(self):
        self._closed = True
        if self._owned:
            self._file.close()
        else:
            self._file.flush()

    def close(self):
        if self._closed:
            return
        self._head()
        whole = self._rest is None or not self._layout.columns
        if whole and self._layout.q != 2:
            # Only a file that is complete gets its marker.
            self._file.write(b"sdim-end rows=%020d\n" % self.shots)
        self._release()
        if not whole:
            raise ValueError(f"ptb64 holds groups of 64 shots, and {self.shots} shots are not a multiple of 64.")

    def __enter__(self):
        return self

    def __exit__(self, kind, *args):
        if kind is None:
            self.close()
        else:
            self._release()


def write_shots(path, data, format: str, *, num_measurements: int = 0, num_detectors: int = 0,
                num_observables: int = 0, dimension: int = 2, bit_packed: bool = False):
    """
    Writes all of `data` to a shot file (see ShotWriter and its write).  With no counts, every column
    of `data` is a measurement; dets needs the counts.
    """
    data = np.asarray(data)
    if format == "ptb64" and data.ndim == 2 and data.shape[0] % 64:
        raise ValueError(f"ptb64 holds groups of 64 shots, and {data.shape[0]} shots are not a multiple of 64.")
    with ShotWriter(path, format, num_measurements=num_measurements, num_detectors=num_detectors,
                    num_observables=num_observables, dimension=dimension) as writer:
        writer.write(data, bit_packed=bit_packed)


def convert_shots(in_path, in_format: str, out_path, out_format: str, *, num_measurements: int = 0,
                  num_detectors: int = 0, num_observables: int = 0, dimension=2,
                  chunk_shots: int | None = None) -> int:
    """
    Rewrites a shot file in another format, in pieces, and returns the number of shots.

    A regular file or a new one is written beside out_path and renamed to it at the end, so a failure
    leaves out_path as it was.  A pipe or a device is written directly and never removed.  The folder
    of out_path has to be writable.  A process ended by SIGTERM can leave the temporary file there, and
    a second hard link to out_path keeps the old content.

    Raises:
        PermissionError: If out_path is a file that may not be written.
    """
    if os.path.exists(out_path) and os.path.samefile(in_path, out_path):
        raise ValueError("convert_shots cannot write over its input.")
    if out_format not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}, not {out_format!r}.")
    counts = dict(num_measurements=num_measurements, num_detectors=num_detectors, num_observables=num_observables)
    with ShotReader(in_path, in_format, dimension=dimension, **counts) as reader:
        size = operator.index(chunk_shots) if chunk_shots is not None else _default_chunk(reader._layout)
        if size < 1:
            raise ValueError(f"chunk_shots must be at least 1, not {size}.")
        with _output(out_path) as target:
            writer = ShotWriter(target, out_format, dimension=reader.dimension, **counts)
            with writer:
                while True:
                    values = reader.read(size)
                    if not values.shape[0]:
                        break
                    writer.write(values)
    return writer.shots


@contextlib.contextmanager
def _output(out_path):
    """
    Where to write what is to be at out_path: a temporary file beside it that replaces it when the block
    ends without an error, or out_path itself for a pipe, a device or a file object.
    """
    if hasattr(out_path, "write"):
        yield out_path
        return
    target, temporary, mode = _replacement(out_path)
    try:
        if temporary:
            # Private while it is written if it replaces a file, whose mode it gets at the end.
            os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else 0o600))
        yield temporary or target
        if temporary:
            if mode is not None:
                os.chmod(temporary, mode)
            os.replace(temporary, target)
    except FileExistsError:
        raise                  # another file has the temporary name: it is not ours to remove
    except BaseException:
        if temporary and os.path.exists(temporary):
            os.remove(temporary)
        raise


def _is_empty_record_file(source, format: str, q: int, columns: int) -> bool:
    """
    Whether source is a b8 or ptb64 file of no columns at q = 2. Such a file holds no bytes, so it cannot say
    how many shots it has, and it stands for as many as the other files of a run have. It is read here.

    Raises:
        ShotFileError: If the file holds bytes.
    """
    if columns or q != 2 or format not in ("b8", "ptb64"):
        return False
    if hasattr(source, "read"):
        data = source.read(1)
    else:
        with open(source, "rb") as file:
            data = file.read(1)
    if data:
        raise ShotFileError(f"{getattr(source, 'name', source)}: a {format} file of no columns holds no bytes.")
    return True


def _same_file(a, b) -> bool:
    """Whether two paths name one regular file, or one that is to be made.  File objects are never the same."""
    if a is None or b is None or hasattr(a, "read") or hasattr(a, "write") or hasattr(b, "write"):
        return False
    if any(os.path.exists(path) and not os.path.isfile(path) for path in (a, b)):
        return False               # a device or a pipe holds nothing that a second use could spoil
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)


def _replacement(out_path) -> tuple:
    """
    (the path to write, a temporary file beside it or None to write it directly, the permissions to
    keep or None): a temporary file for a regular file and for one that does not exist.
    """
    path = os.fspath(out_path)
    try:
        status = os.stat(path)
    except FileNotFoundError:
        status = None
    if status is not None and not (stat.S_ISREG(status.st_mode) and os.path.isfile(os.path.realpath(path))):
        return path, None, None
    if status is not None and not os.access(path, os.W_OK):
        # A rename would replace it all the same.
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
    target = os.path.realpath(path)                   # through a link, to the file it names
    # A name of its own length, so that a long target name stays within the limit of the folder.
    temporary = os.path.join(os.path.dirname(target), f".sdim-{uuid.uuid4().hex[:12]}.tmp")
    return target, temporary, None if status is None else stat.S_IMODE(status.st_mode)


def sample_to_file(circuit, shots: int, path, format: str = "01", *, measurements: bool = False,
                   append_observables: bool = False, obs_path=None, obs_format: str = "01",
                   chunk_size: int | None = None):
    """
    Samples a circuit or program and writes the shots as they come, without holding them all.

    With measurements=False the file holds detectors, and the observables only where asked for, as
    Stim's sample_write: after the detectors with append_observables, or in the file obs_path.  The
    values are those of sample_detectors under the same seeds.  With measurements=True the file holds
    the records, a column per M and M_X (no columns for RESET, which sample_measurements has).

    Args:
        circuit (Circuit | Program): What to sample.
        shots (int): Number of shots.
        path, format: The file of detectors or records.
        chunk_size (int, optional): Passed to iter_detectors or iter_measurements.

    Raises:
        ValueError: As the samplers and ShotWriter do.  ptb64 needs a multiple of 64 shots.
    """
    from .circuit import Circuit
    from .program import Program
    from ._observable_sums import added_up

    program = Program(circuit) if isinstance(circuit, Circuit) else circuit
    if not isinstance(program, Program):
        raise TypeError(f"circuit must be a Circuit or a Program, not {type(circuit).__name__}.")
    shots = operator.index(shots)
    for name in (format, obs_format if obs_path is not None else format):
        if name not in FORMATS:
            raise ValueError(f"format must be one of {', '.join(FORMATS)}, not {name!r}.")
        if name == "ptb64" and shots % 64:
            raise ValueError(f"ptb64 holds groups of 64 shots, and {shots} shots are not a multiple of 64.")
    if measurements and (append_observables or obs_path is not None):
        raise ValueError("Observables belong to detector samples, not measurements.")
    if append_observables and obs_path is not None:
        raise ValueError("Give append_observables or obs_path, not both.")
    if obs_path is not None and (os.path.realpath(obs_path) == os.path.realpath(path) or (
            os.path.exists(obs_path) and os.path.exists(path) and os.path.samefile(obs_path, path))):
        raise ValueError("path and obs_path are the same file.")
    q = int(program.circuits[0].dimension)
    gates = [op.gate_id for part in added_up(program.circuits) for op in part.operations]
    if measurements:
        columns = [gate for gate in gates if gate in (14, 15, 16)]
        records = [i for i, gate in enumerate(columns) if gate != 16]
        # The sampler leaves the columns of RESET out itself, but a subclass can have an iter_measurements of its own.
        own = type(program).iter_measurements is not Program.iter_measurements
        chunks = program.iter_measurements(shots, chunk_size=chunk_size, dtype="auto", **({} if own else {"_reset_columns": False}))
        with ShotWriter(path, format, num_measurements=len(records), dimension=q) as writer:
            for values in chunks:
                writer.write(values[:, records] if own else values)
        return
    nd, no = gates.count(19), gates.count(20)
    # At q = 2 a b8 file is the sampler's own packed layout, unless the observables have to be
    # appended or written in another format, or there is nothing to pack.
    packed = (q == 2 and format == "b8" and nd > 0 and not append_observables
              and (obs_path is None or (obs_format == "b8" and no > 0)))
    chunks = program.iter_detectors(shots, chunk_size=chunk_size, dtype="auto", bit_packed=packed)
    # The observables are the outer block, so an error leaves neither file with an end marker that
    # it did not earn: ShotWriter writes one only when its block ends without an error.
    observables_block = (contextlib.nullcontext() if obs_path is None else
                         ShotWriter(obs_path, obs_format, num_observables=no, dimension=q))
    with observables_block as observables, \
            ShotWriter(path, format, num_detectors=nd, num_observables=no if append_observables else 0,
                       dimension=q) as writer:
        for detectors, logicals in chunks:
            if observables is not None:
                observables.write(logicals, bit_packed=packed)
            if append_observables:
                detectors = np.concatenate((detectors, logicals), axis=1)
            writer.write(detectors, bit_packed=packed)
