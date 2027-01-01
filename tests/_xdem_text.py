"""Reads the text of a detector error model the way `XdemModel.from_file` reads a file."""
import os
import tempfile

from sdim._magic_xdem import XdemModel


def read(text: str, *, sampler_only: bool = False) -> XdemModel:
    fd, path = tempfile.mkstemp(suffix=".dem")
    try:
        with open(fd, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
        return XdemModel.from_file(path, sampler_only=sampler_only)
    finally:
        os.remove(path)
