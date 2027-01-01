"""
`python -m sdim sample` with one shot of a small Stim text without noise. NumPy and argparse take longer to import than such a file
takes to read and run, and this way needs neither.

It only ever succeeds or gives up, like sdim._convert. For options, files and circuits that it does not cover, and whatever goes wrong
before the first byte is written, `sample` returns None and `sdim.__main__.main` starts again, so every message has one home.
"""
from __future__ import annotations

import atexit
import os
import sys

from . import _extension
from ._signals import raised_by_signal_handler

_LIMIT = 1 << 26            # bytes of a text. The import of NumPy is nothing next to the time that a larger one takes.
_MOST = 10 ** 8             # MAX_INSTRUCTIONS of sdim.stim_io
_waiting = 1                # the exit handlers from before the extension loads, which adds one that only frees memory
_VALUED = ("--in", "--shots", "--out", "--out_format", "--dimension")


def _options(argv: list) -> dict | None:
    """The options of `sample` by their full names, None for anything that argparse has to look at."""
    if argv[:1] != ["sample"]:
        return None
    found, at = {}, 1
    while at < len(argv):
        name, joined, value = argv[at].partition("=")
        at += 1
        if name == "--stim" and not joined:
            found[name] = "yes"
            continue
        if name not in _VALUED or name in found:
            return None
        if not joined:
            if at == len(argv):
                return None
            value = argv[at]
            at += 1
        if not value or value[0] == "-":
            return None
        found[name] = value
    return found if "--in" in found and found.get("--shots", "1") == "1" else None


def _prime(text: str) -> int:
    """The prime below 128 that the text is, or 0. Records of these take a byte each."""
    q = int(text) if text.isascii() and text.isdecimal() and len(text) < 4 else 0
    return q if 1 < q < 128 and all(q % k for k in range(2, q) if k * k <= q) else 0


def _values(options: dict, q: int, native) -> bytes | None:
    """The records of the shot."""
    path = options["--in"]
    if not (path.lower().endswith(".stim") or "--stim" in options) or not os.path.isfile(path) or os.path.getsize(path) > _LIMIT:
        return None
    with open(path, encoding="utf-8") as file:
        text = file.read()
    # Sweep values and tags are for the other reader, which this command asks for them.
    if "sweep" in text or text.count("[") != text.count("rec["):
        return None
    core = native._CircuitCore.from_text(text, q, _MOST)
    return None if core is None else native.text_bytes(core, int.from_bytes(os.urandom(8), "little"))


def sample(argv: list) -> int | None:
    """The exit code of the command, or None if nothing has been written and `main` has to run it."""
    global _waiting
    try:
        _waiting = getattr(atexit, "_ncallbacks", lambda: 1)()
        options = _options(argv)
        if options is None or "SDIM_NATIVE_ISA" in os.environ:
            return None
        q, native = _prime(options.get("--dimension", "2")), _extension.load()
        if not q or not native:
            return None
        values = _values(options, q, native)
        if not values:
            return None
        out, form, path = sys.stdout, options.get("--out_format", "01"), options.get("--out")
        if q == 2 and form == "01" and path is None:
            data = values.translate(b"01" + bytes(254)) + b"\n"
        elif (data := _shot_file(values, form, path, q, native)) is None:
            return None
        out = out.buffer
    except Exception as caught:       # whatever it was, main meets it again and says it
        if raised_by_signal_handler(caught):
            raise
        return None
    try:
        if path is None:
            out.write(data)
            out.flush()
    except OSError as error:            # as main
        if isinstance(error, BrokenPipeError):
            return 0
        print(str(error), file=sys.stderr)
        return 1
    return 0


def leave(depth: int = 1) -> None:
    """
    Ends the process of a command that has written its shot, without the clean-up of Python's modules, which takes 3 ms. It returns
    where anything else can wait for the end: a caller of the module, such as a profiler, an exit handler or a thread.
    """
    frame = sys._getframe(depth)            # of sdim.__main__, which runpy starts with two frames of its own
    for name in "_run_code", "_run_module_as_main":
        frame = frame.f_back
        if frame is None or frame.f_code.co_name != name:
            return
    if frame.f_back is not None or _waiting or "threading" in sys.modules or sys.gettrace() or sys.getprofile() or sys.flags.inspect:
        return
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:                       # Python's own exit says it
        return
    os._exit(0)


def _shot_file(values: bytes, form: str, path: str | None, q: int, native) -> bytes | None:
    """The shot in another format, or b"" once it is in the file `path`. None if this way doesn't cover it."""
    from io import BytesIO

    from ._convert import _Encoder, _plain_file
    from ._shots import FORMATS, ShotWriter, _output

    if form not in FORMATS or form == "ptb64" or not (path is None or _plain_file(path)):
        return None
    out = BytesIO()
    with _output(out if path is None else path) as target, \
            ShotWriter(target, form, num_measurements=len(values), dimension=q) as writer:
        _Encoder(writer, native).write(values, 1)
    return out.getvalue()
