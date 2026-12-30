"""
Large error model files are read in blocks by sdim._native.read_dem_file. The model and every error are
those of the reader in Python, wherever a block ends.
"""
import random
import subprocess
import sys

import pytest

from sdim import _backend, dem
from sdim.dem import DetectorErrorModel

from .test_native_dem_read import _describe, _read, _same
from .test_native_text import _random_circuit

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")


@pytest.fixture(autouse=True)
def every_file_is_large(monkeypatch):
    monkeypatch.setattr(dem, "_LARGE_FILE", 0)


def _in_blocks(path):
    """Whether the file is read in blocks, rather than left to the reader of whole texts."""
    with path.open(encoding="utf-8") as file:
        return dem._read_dem_file(DetectorErrorModel, file, True) is not None


@pytest.mark.parametrize("q", (2, 3, 7))
def test_changed_texts_give_the_same_model_or_error(tmp_path, q):
    rng = random.Random(q)
    results = {"ok": 0, "raised": 0}
    for seed in range(4):
        text = str(DetectorErrorModel.from_circuit(_random_circuit(q, seed)))
        for _ in range(40):
            lines = text.split("\n")
            for _ in range(rng.choice([0, 1, 1, 2])):
                i = rng.randrange(len(lines))
                line = lines[i]
                k = rng.randrange(len(line) + 1)
                lines[i] = rng.choice([
                    line[:k] + rng.choice([" ", "\t", "-", "0", "7", "=", "|", "(", ")", "#", "e", ".", "é", "D", "\r",
                                           "99999999999999999999"]) + line[k:],
                    line[:k] + line[k + 1:], "", line + " # note", line + "\n" + line])
            results[_same(tmp_path, rng.choice(["\n", "\n", "\r\n"]).join(lines))[0]] += 1
    assert min(results.values()) > 20


def test_lines_across_blocks(tmp_path):
    lines = [f"ERROR({p}) D{i % 90000}={1 + i % 2} L0=1" for i, p in enumerate(["0.001", "0.25", "1e-05"] * 30000)]
    text = "DIMENSION 3\nDETECTORS 90000\nOBSERVABLES 1\n" + "\n".join(lines)
    path = tmp_path / "model.qdem"
    path.write_text(text, encoding="utf-8", newline="\n")
    assert path.stat().st_size > 2 << 20 and _in_blocks(path)
    assert _same(tmp_path, text)[0] == "ok"
    # A line longer than a block, and one that is wrong after it.
    text = text.replace(lines[5], lines[5] + " #" + "x" * (3 << 20), 1)
    assert _same(tmp_path, text)[0] == "ok"
    wrong = _same(tmp_path, text + "\nERROR(0.1) D90000=1\n")
    assert wrong[0] == "raised" and "90004" in wrong[2]


def test_files_that_are_not_text_of_a_model(tmp_path):
    for text in ("", "\n", "DIMENSION 3", "DIMENSION 4\nDETECTORS 1\nOBSERVABLES 0\n",
                 "\ufeffDIMENSION 3\nDETECTORS 1\nOBSERVABLES 0\n", "DIMENSION 3\nDETECTORS 1\nOBSERVABLES 0\n\0"):
        _same(tmp_path, text)
    path = tmp_path / "bytes"
    path.write_bytes(b"DIMENSION 3\nDETECTORS 1\nOBSERVABLES 0\nERROR(0.1) D0=1 # \xff\n")
    got = _read(path)
    with _backend._without_native():
        assert got == _read(path) and got[0] == "raised"
    with pytest.raises(FileNotFoundError):
        DetectorErrorModel.read_from_file(tmp_path / "none")


class _Blocks:
    """A file whose third block raises."""

    def __init__(self, text, error):
        self.text, self.error, self.calls = text, error, 0

    def readinto(self, view):
        self.calls += 1
        if self.calls == 3:
            raise self.error
        part, self.text = self.text[:500], self.text[500:]
        view[:len(part)] = part
        return len(part)


@pytest.mark.parametrize("error", (KeyboardInterrupt(), MemoryError(), OSError("gone")))
def test_an_exception_between_blocks_reaches_the_caller(tmp_path, error):
    text = str(DetectorErrorModel.from_circuit(_random_circuit(3, 1))) * 4
    file = _Blocks(text.encode(), error)
    with pytest.raises(type(error)):
        _backend._native().read_dem_file(file, lambda number, value: None)
    assert file.calls == 3


_LITTLE_MEMORY = """
import resource, sys
import numpy as np
from sdim import dem
from sdim.dem import DetectorErrorModel

def used():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmSize:")) * 1024

path = sys.argv[1]
# Keep the reference alive. If the allocator can reuse its buffers, even
# a zero-growth limit can admit every read and never exercise MemoryError.
reference = DetectorErrorModel.read_from_file(path)
limits = resource.getrlimit(resource.RLIMIT_AS)
want = None
failed = 0
for room in range(0, 40 << 20, 1 << 20):
    # The free heap can hold several models. Keep successful copies under
    # one fixed limit. Formatting them between reads would let the heap grow.
    held = [None] * (8 if room == 0 else 1)
    retry = False
    resource.setrlimit(resource.RLIMIT_AS, (used() + room, limits[1]))
    try:
        for index in range(len(held)):
            try:
                held[index] = DetectorErrorModel.read_from_file(path)
            except MemoryError:
                retry = True
                break
    finally:
        resource.setrlimit(resource.RLIMIT_AS, limits)
    if retry:
        failed += 1
        held[index] = DetectorErrorModel.read_from_file(path)
    if want is None:
        want = str(reference)
    for i in range(index + 1):
        assert str(held[i]) == want
    del held
print("failed" if failed else "none")
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and sets RLIMIT_AS")
def test_too_little_memory_is_a_memory_error(tmp_path):
    path = tmp_path / "model.qdem"
    path.write_text("DIMENSION 3\nDETECTORS 60000\nOBSERVABLES 0\n"
                    + "".join(f"ERROR(0.001) D{i}=1 D{i + 1}=2\n" for i in range(59999)), encoding="utf-8")
    done = subprocess.run([sys.executable, "-P", "-c", _LITTLE_MEMORY, str(path)], capture_output=True, text=True,
                          timeout=120)
    assert (done.returncode, done.stdout.strip()) == (0, "failed"), done.stderr


def test_a_model_read_in_blocks_equals_the_model_of_its_text(tmp_path):
    path = tmp_path / "model.qdem"
    model = DetectorErrorModel.from_circuit(_random_circuit(5, 2))
    model.write_to_file(path)
    assert _in_blocks(path)
    assert _describe(DetectorErrorModel.read_from_file(path)) == _describe(model)
