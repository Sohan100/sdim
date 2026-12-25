"""
`convert` of a small file takes a route without NumPy (sdim._convert). That route may only succeed or give up:
where it succeeds, its files are those of the route through sdim._shots, and where it gives up, it leaves nothing,
so that the other route writes every error message.
"""

import argparse
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from sdim import _backend, _convert, _shots
from sdim.__main__ import main
from sdim._shots import FORMATS, write_shots

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="the route needs the extension")

_DIMENSIONS = (2, 3, 251, 257, 65537)


def _args(folder, in_format, out_format, split, obs_format="01", out="out"):
    return argparse.Namespace(in_format=in_format, out_format=out_format, obs_out_format=obs_format,
                              out=str(folder / out), obs_out=str(folder / (out + ".obs")) if split else None)


def _argv(args, counts, q):
    argv = ["convert", "--in", None, "--in_format", args.in_format, "--out_format", args.out_format, "--out", args.out,
            "--num_measurements", str(counts[0]), "--num_detectors", str(counts[1]), "--num_observables",
            str(counts[2]), "--dimension", str(q)]
    if args.obs_out:
        argv += ["--obs_out", args.obs_out, "--obs_out_format", args.obs_out_format]
    return argv


def _read(path):
    if path is None or not os.path.exists(path):
        return None
    with open(path, "rb") as file:
        return file.read()


def _both(folder, source, in_format, out_format, counts, q, split=False, obs_format="01"):
    """(whether the route without NumPy did it, the exit code of the other route), after comparing their files."""
    fast = _args(folder, in_format, out_format, split, obs_format, "fast")
    done = _convert.convert(fast, str(source), counts, q)
    slow = _args(folder, in_format, out_format, split, obs_format, "slow")
    argv = _argv(slow, counts, q)
    argv[2] = str(source)
    code = main(argv)
    if done:
        assert code == 0
        assert _read(fast.out) == _read(slow.out)
        assert _read(fast.obs_out) == _read(slow.obs_out)
    else:
        assert _read(fast.out) is None and _read(fast.obs_out) is None
    assert not [name for name in os.listdir(folder) if name.endswith(".tmp")]
    for path in (fast.out, fast.obs_out, slow.out, slow.obs_out):
        if path and os.path.exists(path):
            os.remove(path)
    return done, code


def _input(folder, format, q, counts, rows, seed=0):
    values = np.random.default_rng(seed).integers(0, q, (rows, sum(counts)))
    values[values % 3 == 0] = 0         # runs of zeros for r8 and hits
    path = folder / "in"
    write_shots(path, values, format, num_measurements=counts[0], num_detectors=counts[1],
                num_observables=counts[2], dimension=q)
    return path


@pytest.mark.parametrize("q", _DIMENSIONS)
@pytest.mark.parametrize("in_format", FORMATS)
def test_every_pair_of_formats_gives_the_bytes_of_the_other_route(q, in_format, tmp_path):
    for counts in ((0, 1, 0), (3, 4, 1), (0, 8, 1), (5, 0, 4), (200, 70, 3)):
        for rows in (0, 1, 3, 64, 192):
            if in_format == "ptb64" and rows % 64:
                continue
            source = _input(tmp_path, in_format, q, counts, rows)
            for out_format in FORMATS:
                done, code = _both(tmp_path, source, in_format, out_format, counts, q)
                whole = out_format != "ptb64" or not rows % 64
                assert (done, code == 0) == (whole, whole), (counts, rows, out_format)


@pytest.mark.parametrize("q", (2, 5, 257))
@pytest.mark.parametrize("in_format", FORMATS)
def test_observables_in_a_file_of_their_own(q, in_format, tmp_path):
    for counts in ((0, 9, 2), (4, 0, 8), (70, 1, 1)):
        for rows in (0, 2, 64):
            if in_format == "ptb64" and rows % 64:
                continue
            source = _input(tmp_path, in_format, q, counts, rows)
            for out_format in FORMATS:
                for obs_format in FORMATS:
                    done, code = _both(tmp_path, source, in_format, out_format, counts, q, True, obs_format)
                    whole = "ptb64" not in (out_format, obs_format) or not rows % 64
                    assert (done, code == 0) == (whole, whole), (counts, rows, out_format, obs_format)


@pytest.mark.parametrize("q", (2, 3, 257))
@pytest.mark.parametrize("in_format", FORMATS)
def test_damaged_files_are_left_to_the_other_route(q, in_format, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(_shots, "_BLOCK", 32)          # so that shots cross the reads
    counts, rng = (6, 3, 2), random.Random(in_format + str(q))
    good = _input(tmp_path, in_format, q, counts, 64).read_bytes()
    refused = 0
    for _ in range(150):
        data = bytearray(good)
        for _ in range(rng.choice((1, 1, 2, 5))):
            if not data:
                break
            at = rng.randrange(len(data))
            change = rng.choice(("byte", "bit", "cut", "drop", "add"))
            if change == "byte":
                data[at] = rng.choice(b"0123456789 ,=\r\nMDLshotx\x00\xff")
            elif change == "bit":
                data[at] ^= 1 << rng.randrange(8)
            elif change == "cut":
                del data[at + 1:]
            elif change == "drop":
                del data[at]
            else:
                data.insert(at, rng.choice(data))
        (tmp_path / "in").write_bytes(data)
        done, code = _both(tmp_path, tmp_path / "in", in_format, rng.choice(("01", "dets", "b8")), counts, q)
        refused += code != 0
        assert not done or code == 0
    capsys.readouterr()
    assert refused or (q, in_format) == (2, "b8")          # every bit of that file is a value


def _command(argv, cwd, numpy_first):
    code = ("import sys\n" + ("import numpy\n" if numpy_first else "") +
            "from sdim.__main__ import main\ncode = main(sys.argv[1:])\n"
            "print('numpy' in sys.modules, file=sys.stdout)\nsys.exit(code)")
    root = os.path.dirname(os.path.dirname(os.path.abspath(_shots.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p))
    return subprocess.run([sys.executable, "-c", code, *argv], cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=600)


def test_the_command_runs_without_numpy_and_says_every_refusal_as_before(tmp_path):
    (tmp_path / "good").write_text("0101\n1111\n")
    (tmp_path / "bad").write_text("0101\n11x1\n")
    base = ["convert", "--in_format", "01", "--out_format", "b8", "--out", "out"]
    cases = {
        "good": ["--in", "good", "--bits_per_shot", "4"],
        "bad": ["--in", "bad", "--bits_per_shot", "4"],
        "short": ["--in", "good", "--bits_per_shot", "5"],
        "none": ["--in", "nowhere", "--bits_per_shot", "4"],
        "over": ["--in", "out", "--bits_per_shot", "4"],
        "q": ["--in", "good", "--bits_per_shot", "4", "--dimension", "3"],
    }
    for name, options in cases.items():
        results = []
        for numpy_first in (False, True):
            done = _command(base + options, tmp_path, numpy_first)
            results.append((done.returncode, done.stdout.splitlines()[:-1], done.stderr, _read(str(tmp_path / "out"))))
            if not numpy_first and name == "good":
                assert done.stdout.splitlines()[-1] == "False", done.stdout + done.stderr
            if name != "over" and os.path.exists(tmp_path / "out"):
                os.remove(tmp_path / "out")
        assert results[0] == results[1], name
        assert (results[0][0] == 0) == (name == "good"), name


@pytest.mark.parametrize("in_format", FORMATS)
def test_much_work_is_left_to_numpy(in_format, tmp_path, monkeypatch):
    monkeypatch.setattr(_convert, "_VALUES", 1000)
    monkeypatch.setattr(_convert, "_ROW", 100)
    for counts, rows, done in (((0, 10, 0), 64, True), ((0, 10, 0), 128, False), ((0, 101, 0), 0, False)):
        source = _input(tmp_path, in_format, 2, counts, rows)
        assert _both(tmp_path, source, in_format, "01", counts, 2) == (done, 0), (counts, rows)


@pytest.mark.parametrize("argv, code", [(["sample", "--shots", "-1", "--in", "t.stim"], 1),
                                        (["sample", "--shots", "1", "--in", "t.stim"], 3),
                                        (["convert", "--in", "a", "--in_format", "01", "--out_format", "b8",
                                          "--bits_per_shot", "4", "--out", "a"], 1),
                                        (["sample_dem", "--shots", "1", "--in", "a"], 2),
                                        (["m2d", "--circuit", "t.stim", "--in", "a", "--out_format", "01"], 3)])
def test_a_refusal_of_python_m_sdim_is_one_line(argv, code, tmp_path):
    (tmp_path / "t.stim").write_text("R 0\nT 0\nM 0\n")
    (tmp_path / "a").write_text("0101\n")
    root = os.path.dirname(os.path.dirname(os.path.abspath(_shots.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p))
    done = subprocess.run([sys.executable, "-m", "sdim", *argv], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=600)
    assert (done.returncode, len(done.stderr.splitlines())) == (code, 1), done.stderr


def test_a_small_file_that_holds_many_values_is_left_to_numpy(tmp_path):
    (tmp_path / "in").write_bytes(b"\n" * 1000)          # 1000 shots of nothing but zeros in 2000 columns
    assert _both(tmp_path, tmp_path / "in", "hits", "b8", (0, 2000, 0), 2) == (False, 0)
