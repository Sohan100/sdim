"""Read and write DEM and xDEM models at any supported dimension.

A DEM describes standard errors. An xDEM also describes extended faults,
such as a rotation or an axis coupled to a gauge. Dimension 2 is the
qubit case of both. The model retains the original sampler and seed stream.

```python
from sdim import shift

model = shift.loads("error(0.4) D0 D1 L0")
assert (model.format, model.dimension) == ("dem", 2)
detectors, observables = model.sample(1000, seed=7)
assert detectors.shape == (1000, 2)
assert observables.shape == (1000, 1)
```
"""
from __future__ import annotations

import os
import re
from io import BytesIO, StringIO, TextIOWrapper
from typing import TYPE_CHECKING

from . import _magic_xdem as _xdem

__all__ = ["dump", "dumps", "load", "loads"]

if TYPE_CHECKING:
    from ._magic_xdem import XdemModel
    from .dem import DetectorErrorModel
    from .magic import MagicDetectorErrorModel

# SDIM splits lines as str.splitlines does. A Stim comment runs to the next LF.
_LINES = re.compile(r"[^\n\r\v\f\x1c-\x1e\x85\u2028\u2029]+")
_VISIBLE = re.compile(r"(?m)^[ \t]*[^ \t\n#]")
_CHUNK = 1 << 16


def _layout(lines) -> tuple[str, bool]:
    """Read only the declarations. Flag a DIMENSION inside a possible Stim comment."""
    # Both binary spellings use the same fast reader. The xdem header,
    # not this choice of reader, determines the returned model's format.
    kind, ambiguous = "binary", False
    for line in lines:
        for match in _LINES.finditer(line):
            body = match[0].lstrip()
            if not body or body.startswith("#"):
                continue
            field = body.split(None, 1)[0]
            if kind == "binary":
                if field != "DIMENSION":
                    return kind, False
                start = match.start()
                ambiguous = line.rfind("#", 0, start) > line.rfind("\n", 0, start)
                kind = "dem"
            elif field in ("AXES", "GAUGE"):
                return "xdem", ambiguous
            elif field not in ("DETECTORS", "OBSERVABLES"):
                return kind, ambiguous
    return kind, ambiguous


def _check_hint(sampler_only):
    if not isinstance(sampler_only, bool):
        raise TypeError(f"sampler_only must be a bool, got {type(sampler_only).__name__}")


def _qubit(text, sampler_only):
    if not sampler_only:
        return _xdem.read_xdem(text)
    if type(text) is str and len(text) <= _xdem._WHOLE_FILE and text.isascii():
        read = _xdem._native_read()
        if read is not None:
            model = _xdem._from_bytes(read, text.encode(), True)
            if model is not None:
                return model
    return _xdem._read_stream(StringIO(text))


def loads(text: str, *, sampler_only: bool = False) -> XdemModel | DetectorErrorModel | MagicDetectorErrorModel:
    """Read Unicode text. Use load for a path. See load for sampler_only."""
    _check_hint(sampler_only)
    if not isinstance(text, str):
        raise TypeError(f"expected model text (str), got {type(text).__name__}")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith(("xdem ", "error(")):
        return _qubit(text, sampler_only)
    kind, ambiguous = _layout((text,))
    if kind == "binary":
        return _qubit(text, sampler_only)
    try:
        if kind == "xdem":
            from .magic import MagicDetectorErrorModel
            return MagicDetectorErrorModel.from_text(text)
        from .dem import DetectorErrorModel
        return DetectorErrorModel._read_text(text, True, DetectorErrorModel)
    except ValueError:
        # A tagged DEM can come from analyze_errors --keep_tags. Process
        # its metadata only on the fallback path, just as for tagged Stim text.
        if kind == "dem" and "\nTAG " in text:
            from ._tags import _read_tagged_text

            return _read_tagged_text(text)[0]
        # Only a DIMENSION hidden by a Stim comment can belong to both grammars.
        # Prefer valid SDIM, so an entire fault cannot disappear into a comment.
        if ambiguous and _VISIBLE.search(text):
            try:
                return _qubit(text, sampler_only)
            except ValueError:
                pass
        raise


def _large(source, size, sampler_only):
    """Keep the block readers for large DEM and compact xDEM files."""
    try:
        kind, ambiguous = _layout(source)
    except UnicodeDecodeError:
        if sampler_only:
            raise
        source.seek(0)
        source.read()  # Report the byte offset in the whole input, as a full read does.
        raise
    source.seek(0)
    if ambiguous:
        return loads(source.read(), sampler_only=sampler_only)
    if kind == "dem":
        from .dem import DetectorErrorModel, _read_dem_file
        model = _read_dem_file(DetectorErrorModel, source, True)
        if model is not None:
            return model
        return loads(source.read(), sampler_only=sampler_only)
    if kind == "xdem":
        from .magic import MagicDetectorErrorModel
        return MagicDetectorErrorModel.from_text(source.read())
    if sampler_only and size > _xdem._WHOLE_FILE:
        return _xdem._read_stream(source)
    if (read := _xdem._native_read()) is not None:
        model = _xdem._from_bytes(read, source.buffer.read(), sampler_only)
        if model is not None:
            return model
        source.seek(0)
    return _xdem._read_stream(source) if sampler_only else _xdem.read_xdem(source.read())


def load(
    path: str | bytes | os.PathLike, *, sampler_only: bool = False,
) -> XdemModel | DetectorErrorModel | MagicDetectorErrorModel:
    """Open one UTF-8 file. The declarations decide the format, regardless of its name.

    The result exposes format ("dem" or "xdem"), dimension and sample().
    Binary files keep the fast Stim/xtim reader. Explicit DIMENSION files
    keep their residue arithmetic, even at dimension 2. AXES or GAUGE
    identifies an extended model even if the declared count is zero.
    sampler_only requests compact read-only lines where available.
    This reader extracts the faults for sampling. Tags are annotations and
    are not retained. Keep the source for tag-preserving edits.
    """
    _check_hint(sampler_only)
    path = os.fspath(path)
    fd = os.open(path, _xdem._OPEN_FLAGS)
    try:
        try:
            first = os.read(fd, _CHUNK)
        except IsADirectoryError as exc:
            raise IsADirectoryError(exc.errno, exc.strerror, path) from None
        qubit = first.startswith((b"xdem ", b"error("))
        if len(first) == _CHUNK and (not qubit or sampler_only):
            if qubit:
                limit = _xdem._WHOLE_FILE
            else:
                from .dem import _LARGE_FILE
                limit = _LARGE_FILE - 1
            size = os.fstat(fd).st_size
            if size > limit:
                os.lseek(fd, 0, os.SEEK_SET)
                with open(fd, encoding="utf-8", closefd=False) as source:
                    return _large(source, size, sampler_only)
        data = _xdem._read_rest(fd, path, [first] if first else [])
        if qubit and (read := _xdem._native_read()) is not None:
            model = _xdem._from_bytes(read, data, sampler_only)
            if model is not None:
                return model
        try:
            text = _xdem._decode(data)
        except UnicodeDecodeError:
            if sampler_only:
                # A compact reader reports positions in the decoder's current buffer.
                with TextIOWrapper(BytesIO(data), encoding="utf-8") as stream:
                    return _xdem._read_stream(stream)
            raise
        return loads(text, sampler_only=sampler_only)
    finally:
        os.close(fd)


def dumps(model: XdemModel | DetectorErrorModel | MagicDetectorErrorModel) -> str:
    """Serialize a DEM or xDEM without converting its fault probabilities.

    This writes the canonical model body. The native text writers retain
    the dimension, extended declarations and sampling rules. As with
    to_text() and str(), comments and the original whitespace can change.
    """
    if isinstance(model, _xdem.XdemModel):
        return model.to_text()
    from .dem import DetectorErrorModel
    if isinstance(model, DetectorErrorModel):
        return str(model)
    from .magic import MagicDetectorErrorModel
    if isinstance(model, MagicDetectorErrorModel):
        return str(model)
    raise TypeError(f"expected a DEM or xDEM model, got {type(model).__name__}")


def dump(model: XdemModel | DetectorErrorModel | MagicDetectorErrorModel, path: str | bytes | os.PathLike) -> None:
    """Write a UTF-8 model to a path. Use .dem for DEM and .xdem for xDEM.

    The model determines the contents. The path never selects a conversion.
    """
    data = dumps(model).encode("utf-8")  # Finish serialization before opening an existing file.
    with open(os.fspath(path), "wb") as target:
        target.write(data)
