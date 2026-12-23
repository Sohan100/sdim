"""Tests of xdem files whose gauge and hidden numbers are large. The work follows the numbers in use."""
from __future__ import annotations

import os
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sdim
from sdim import _backend
from sdim.magic import XdemModel

FILES = Path(__file__).parent / "testdata" / "xtim" / "xdem"
WIDE = 2_000_000_000


def spread(text: str, seed: int, most: int) -> str:
    """The file with its gauges and hidden qubits renamed, in order, to numbers below `most`."""
    rng = random.Random(seed)
    for letter, name in (("g", "gauge"), ("h", "hidden")):
        n = int(re.search(rf" {name} (\d+)", text)[1])
        new = sorted(rng.sample(range(most - 10 * n - 1, most), n))
        text = re.sub(rf"\b{letter}(\d+)\b", lambda m: f"{letter}{new[int(m[1])]}", text)
        text = re.sub(rf" {name} \d+", f" {name} {most}", text, count=1)
    return text


def results(model, shots: int) -> list:
    out = [np.asarray(x) for x in model.sample(shots, seed=5)]
    out += [np.asarray(x) for seed in range(40) for x in model.sample(1, seed=seed)]
    for lines in ([0], [0, 1], list(range(0, len(model.lines), 3))[:12]):
        law = model.law(lines)
        out += [np.asarray(law.offset), np.asarray(law.coins)]
    return out


@pytest.mark.parametrize("native", (True, False))
@pytest.mark.parametrize("name", ("ccz_toy", "rm15rep", "ex422_obs", "ch_cultivation", "cultivation_d3_faithful"))
def test_renamed_gauges_keep_the_rows_and_the_law(name, native, tmp_path):
    if native and not _backend.native_available():
        pytest.skip("needs sdim._native")
    text = (FILES / f"{name}.xdem").read_text()
    want = got = None
    for most in (None, 1000):
        file = tmp_path / "file.xdem"
        file.write_text(text if most is None else spread(text, 3, most))
        if native:
            got = results(XdemModel.from_file(file), 3000)
        else:
            with _backend._without_native():
                got = results(XdemModel.from_file(file), 3000)
        if want is not None:
            assert len(got) == len(want)
            for a, b in zip(got, want):
                np.testing.assert_array_equal(a, b)
        want = got


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs RLIMIT_AS")
@pytest.mark.parametrize("native", (True, False))
def test_a_small_file_with_large_gauge_numbers_takes_little_memory(native, tmp_path):
    if native and not _backend.native_available():
        pytest.skip("needs sdim._native")
    (tmp_path / "wide.xdem").write_text(spread((FILES / "ccz_toy.xdem").read_text(), 1, WIDE))
    code = f"""
import resource
from sdim.magic import XdemModel
def used():
    return int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
warm = XdemModel.from_file({str(FILES / "ccz_toy.xdem")!r})
warm.sample(1, seed=1), warm.sample(300, seed=1), warm.law([0, 1])
resource.setrlimit(resource.RLIMIT_AS, (used() + 200_000_000,) * 2)
model = XdemModel.from_file({str(tmp_path / "wide.xdem")!r})
for seed in range(200):
    model.sample(1, seed=seed)
model.sample(300, seed=1), model.law([0, 1])
"""
    env = dict(os.environ, NUMBA_NUM_THREADS="1")
    env["PYTHONPATH"] = str(Path(sdim.__file__).parents[1])
    env.pop("SDIM_NO_NATIVE", None)
    if not native:
        env["SDIM_NO_NATIVE"] = "1"
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], env=env, capture_output=True, text=True,
                          cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
