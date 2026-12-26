"""
The native reader of Stim's error model text gives what the Python reader gives, for random and damaged texts:
the same arrays byte for byte, tags and counts, or the same error.

Run as a program, it compares more texts: python tests/test_native_dem_text.py [texts] [first seed]
"""
import ast
import random
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from sdim import _backend, _dem_files
from sdim._dem_files import read_model
from sdim._model_store import ModelStore

needs_native = pytest.mark.skipif(not hasattr(_backend._native(), "read_stim_model"), reason="needs sdim._native")

_PROBABILITIES = ["0.1", "1e-3", ".5", "1.", "0", "1", "0.75", "0.0019984013321331627", "5e-324", " 0.25 ", "+0.5",
                  "0.49999999999999994", "0.50000000000000011", "", "1E-2", "-0", "-0.0", "0_0.1", "00.1"]
_WRONG = ["inf", "nan", "-0.1", "1.5", "1e999", "a", "0.1,", ",", "0.1, 0.2", "0x1", "1e", ".", "+-1", "1 2",
          "0." + "1234567890" * 12, "(", "\u0661", "1e-400", "infinity"]
_SPACES = [" ", "  ", "\t", " \r", "\x0b", "\u00a0", "\x1c"]
_PIECES = ["{", "}", "#", "^", "(", ")", "[", "]", " ", "\n", "\r\n", "D", "L", "0", "9", ",", ".", "-", "\\", "e", "\x00",
           "\u00e9", "repeat 2 {", "repeat 0 {", "\n}\n", "error(0.1) ", " D1", " L1", "[a]", "\x85", "99999999",
           "\ud800", "DIMENSION 2\n"]


def random_text(rng, wrong=0.0):
    """A model's text. Each choice is a wrong or rare one with probability `wrong`."""
    lines, opened = [], 0

    def odd():
        return rng.random() < wrong

    def spacing():
        return rng.choice(_SPACES) if odd() else " " if rng.random() < 0.9 else rng.choice(_SPACES[:4])

    def cased(word):
        return word if rng.random() < 0.9 else rng.choice([word.upper(), word.title()])

    def tag():
        if rng.random() < 0.75:
            return ""
        return "[" + rng.choice(["a", "b", "", "x y", "\\n\\B\\C\\r", "\u00e9\u4e2d", "#{}()", "\\q" if odd() else "c"]) + "]"

    def index(letter):
        largest = rng.choice([3, 30, 999, 1000]) if odd() else rng.choice([3, 30])
        return cased(letter) + ("0" if rng.random() < 0.05 else "") + str(rng.randint(0, largest))

    for _ in range(rng.randint(0, 14)):
        kind = rng.choices(["error", "detector", "logical_observable", "shift_detectors", "repeat", "}", "#", ""],
                           [10, 3, 2, 2, 3, 3, 1, 1])[0]
        end = "" if rng.random() < 0.85 else rng.choice([" # words", "#", "\r", "  "])
        if kind == "}":
            if opened or odd():
                opened -= 1
                lines.append("}" + rng.choice(["", " ", "error(0.1) D0" if odd() else ""]) + end)
            continue
        if kind in ("#", ""):
            lines.append(kind + (" D0 { } [\u00e9" if kind else "") + end)
            continue
        line = " " * rng.choice([0, 0, 4]) + cased(kind) + tag()
        if kind == "repeat":
            opened += 1
            count = rng.choice([0, 1, 2, 2, 3, 7, 10 ** 30 if odd() else 2])
            lines.append(f"{line}{spacing()}{count}{rng.choice(['', ' '])}{{{end}")
            continue
        if line.endswith("]") and rng.random() < 0.1:
            line += " "
        if kind == "error":
            line += f"({rng.choice(_WRONG if odd() else _PROBABILITIES)})"
            targets = []
            for _ in range(rng.choice([0, 1, 2, 2, 3, 5, 9])):
                if targets and rng.random() < 0.2:
                    targets.append("^")
                targets.append(index("L" if rng.random() < 0.2 else "D"))
        else:
            if kind != "logical_observable" and rng.random() < 0.4:
                line += f"({', '.join(rng.choice(['1', '-2.5', '0.5', '1e3']) for _ in range(rng.randint(0, 3)))})"
            targets = [str(rng.randint(0, 9)) if kind == "shift_detectors"
                       else index("L" if kind == "logical_observable" else "D")]
        if odd():
            targets.append(rng.choice(["^", "X0", "D", "L", "D-1", "5", "D1^D2", "D" + "9" * 25]))
        lines.append(line + "".join(spacing() + target for target in targets) + end)
    lines += ["}"] * max(0, opened)
    return rng.choice(["\n", "\n", "\r\n"]).join(lines) + rng.choice(["", "\n"])


def damaged(rng, text):
    """The text with a few pieces cut, doubled, moved or put in."""
    for _ in range(rng.choice([1, 1, 2, 4])):
        at = rng.randint(0, len(text))
        size = rng.choice([1, 1, 2, 5, 20])
        kind = rng.randrange(4)
        if kind == 0:
            text = text[:at] + text[at + size:]
        elif kind == 1:
            text = text[:at] + rng.choice(_PIECES) + text[at:]
        elif kind == 2:
            text = text[:at] + text[at:at + size] + text[at:]
        else:
            text = text[:at]
    return text


def text_of(seed):
    rng = random.Random(seed)
    kind = seed % 4
    text = random_text(rng, wrong=0.0 if kind < 2 else 0.03)
    return text if kind % 2 == 0 else damaged(rng, text)


def _columns(model):
    """The bytes of the arrays of a model's store, or those that hold its list of mechanisms."""
    held = model.__dict__["mechanisms"]
    if type(held) is ModelStore:
        arrays = [*held.columns(), held.sources.first, held.sources.rows]
    else:
        entries = [m.generators[0] for m in held]
        assert all(len(m.generators) == 1 and m.source == "" for m in held)
        arrays = [np.array([m.probability for m in held], dtype=float), np.arange(len(held) + 1, dtype=np.int64),
                  np.cumsum([0] + [len(g) for g in entries], dtype=np.int64),
                  np.array([t for g in entries for t in g], dtype=np.int64),
                  np.array([v for g in entries for v in g.values()], dtype=np.int64),
                  np.zeros(len(held) + 1, dtype=np.int64), np.zeros(0, dtype=np.uint8)]
    return [(a.dtype.str, a.shape, a.tobytes()) for a in arrays]


def outcome(read, text):
    try:
        found = read(text)
    except Exception as error:
        return type(error), str(error)
    model = found.model
    return (model.dimension, model.num_detectors, model.num_observables, model.detector_labels,
            model.observable_labels, model.approximate, _columns(model), found.invert.dtype.str, found.invert.tobytes(),
            found.tags, list(found.detector_tags.items()), list(found.observable_tags.items()))


def compare(texts, limit=1000):
    """
    How many of the texts are taken at all, and how many of these by the native reader. `limit` stands for
    _MAX_INSTRUCTIONS, so that no text writes out millions of instructions in Python.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_dem_files, "_MAX_INSTRUCTIONS", limit)
        return _compare(texts)


def _compare(texts):
    taken = native = 0
    for text in texts:
        with _backend._without_native():
            python = outcome(read_model, text)
        assert outcome(read_model, text) == python, repr(text)
        if len(python) > 2:
            taken += 1
            native += _dem_files._read_native(text) is not None
        else:
            assert _dem_files._read_native(text) is None, repr(text)
    return taken, native


@needs_native
def test_random_and_damaged_texts():
    texts = [text_of(seed) for seed in range(3000)]
    taken, native = compare(texts)
    assert taken > 1200 and native > 0.8 * taken
    compare(texts[:1000], limit=25)       # a limit that many of the texts pass


# Texts that the two readers take differently on purpose: float() takes 0_1 and digits of other scripts, str.strip
# takes more characters as spacing, a space may follow a tag, and a DIMENSION line starts sdim's own text. Stim takes
# an empty number between two commas.
_OTHER = re.compile("0_0|,[ \\t\\r]*,|[\x00\x0b\x1c\x85\u00a0\u0661\ud800]|\\][ \t\r]+\\(|DIMENSION")


def stim_differs(stim, text, limit=1000):
    """How Stim reads the text otherwise than read_model, or None. Known differences are passed over."""
    # Stim 1.16 crashes at a tag that is open where the text ends.
    if _OTHER.search(text) or text.rfind("[") > text.rfind("]"):
        return None
    try:
        theirs = stim.DetectorErrorModel(text)
    except (ValueError, IndexError):           # IndexError for unbalanced braces
        theirs = None
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_dem_files, "_MAX_INSTRUCTIONS", limit)
        try:
            mine = read_model(text)
        except ValueError as error:
            return None if theirs is None or str(limit) in str(error) else f"Stim takes it: {error}"
    if theirs is None:
        # Targets in a block that never runs are not looked at, and Stim's counts end at 64 bits.
        known = re.search(r"repeat(\[.*?\])?\s+0", text, re.IGNORECASE) or re.search("[0-9]{19}", text)
        return None if known else "Stim refuses it"
    counts = mine.model.num_detectors, mine.model.num_observables, len(mine.tags)
    expected = theirs.num_detectors, theirs.num_observables, theirs.num_errors
    return None if counts == expected else f"{counts} detectors, observables and errors, and {expected} in Stim"


def test_stim_takes_the_same_texts():
    stim = pytest.importorskip("stim")
    for seed in range(1500):
        text = text_of(seed)
        assert stim_differs(stim, text) is None, repr(text)


@needs_native
def test_a_large_model_and_its_blocks():
    """Rows in the tens of thousands, where the arrays are no longer copied, and blocks in blocks."""
    rng = random.Random(5)
    body = "".join(f"error({rng.random():.17g}) D{rng.randrange(50)} D{rng.randrange(50)} ^ L{rng.randrange(3)}\n"
                   for _ in range(300))
    text = f"repeat 9 {{\n{body}repeat 11 {{\n{body}detector[a] D7\nshift_detectors 3\n}}\nshift_detectors 50\n}}\n{body}"
    assert compare([text], limit=1 << 24) == (1, 1)


@needs_native
def test_threads_read_at_the_same_time():
    texts = [text_of(4 * k) * 20 for k in range(8)]
    expected = [outcome(read_model, text) for text in texts]
    got = [None] * 8

    def run(k):
        got[k] = [outcome(read_model, texts[k]) for _ in range(20)]

    threads = [threading.Thread(target=run, args=(k,)) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert got == [[one] * 20 for one in expected]


def _stops(text):
    """Seconds from a Ctrl+C in the middle of a native read until it raises KeyboardInterrupt."""
    native = _backend._native()
    start = time.perf_counter()
    assert native.read_stim_model(text, 1 << 24) is not None
    took, sent = time.perf_counter() - start, []

    def send():
        sent.append(time.perf_counter())
        signal.raise_signal(signal.SIGINT)

    timer = threading.Timer(took / 4, send)
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            native.read_stim_model(text, 1 << 24)
            timer.join()
            time.sleep(1)                      # a read that had ended first is interrupted here, and is too late
        return time.perf_counter() - sent[0]
    finally:
        timer.join()


@needs_native
@pytest.mark.skipif(sys.platform == "win32", reason="signals to the main thread")
@pytest.mark.parametrize("text", [
    "error(0.0123456789) D1 D2 D3 L0\n" * 1_500_000,
    "repeat 4000000 {\nerror(0.1) D1 D2 D3 D4 D5 D6 D7 D8\nshift_detectors 1\n}\n",
], ids=["lines", "block"])
def test_a_long_read_can_be_interrupted(text):
    assert min(_stops(text) for _ in range(3)) < 0.25


@needs_native
@pytest.mark.skipif(sys.platform != "linux", reason="limits the memory of a process")
def test_too_little_memory_raises_memory_error():
    code = """
import resource
from sdim import _backend
native = _backend._native()
native.read_stim_model("error(0.1) D0", 1 << 24)
row = "error(0.1) " + " ".join(f"D{k}" for k in range(1000))
texts = ["repeat 4000000 {\\n" + row + "\\n}", "repeat 16000000 {\\nerror(0.1) D0 D1\\n}"]
size = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
resource.setrlimit(resource.RLIMIT_AS, (size + (200 << 20), -1))
for text in texts:
    try:
        native.read_stim_model(text, 1 << 24)
    except MemoryError:
        print("MemoryError")
print(native.read_stim_model("error(0.1) D0", 1 << 24)[:2])
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.split("\n")[:3] == ["MemoryError", "MemoryError", "(1, 0)"], done.stderr


def test_the_listed_differences_from_stim():
    """Each row of the table in docs/dem.md: only one of the two takes the text."""
    stim = pytest.importorskip("stim", minversion="1.16")
    page = (Path(__file__).parents[1] / "docs" / "dem.md").read_text(encoding="utf-8")
    section = page.split("## Texts that sdim and Stim read differently")[1].split("\n## ")[0]
    rows = re.findall(r"^\| `(.+?)` \| (takes|refuses).* \| (takes|refuses).* \|$", section, re.MULTILINE)
    assert len(rows) == section.count("\n| `")
    for cell, *expected in rows:
        text, found = ast.literal_eval(f'"{cell}"'), []
        for read in read_model, stim.DetectorErrorModel:
            try:
                read(text)
                found.append("takes")
            except (ValueError, IndexError):
                found.append("refuses")
        assert found == expected, cell


@needs_native
def test_a_block_that_never_runs_is_not_written_out():
    """1,000,000 copies of 1,000 targets need 8 GB, and a block with count 0 around them needs none of it.

    The store holds twice the probability at q = 2.
    """
    pytest.importorskip("resource")
    if not Path("/proc/self/statm").exists():
        pytest.skip("reads the size of the process from /proc")
    row = "error(0.1) " + " ".join(f"D{d}" for d in range(1000))
    text = "error(0.2) D1\nrepeat 0 {\nrepeat 1000000 {\n" + row + "\n}\n}\nrepeat 2 {\nerror(0.3) D0\nshift_detectors 3\n}"
    code = f"""if True:
        import resource
        from sdim import _backend
        native = _backend._native()
        size = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (size + (200 << 20), -1))
        found = native.read_stim_model({text!r}, 1 << 24)
        print(found[0], found[1], found[2].tolist(), found[5].tolist())"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "4 0 [0.4, 0.6, 0.6] [1, 0, 3]", done.stderr
    compare([text], limit=1 << 24)


@needs_native
def test_the_extension_is_not_needed():
    with _backend._without_native():
        assert _dem_files._read_native("error(0.1) D0") is None
    assert type(read_model("error(0.1) D0").model.__dict__["mechanisms"]) is ModelStore


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    print("texts, taken, taken natively:", count, *compare(text_of(seed) for seed in range(start, start + count)))
