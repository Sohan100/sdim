"""
The gates and noise of a loop are written for two rounds and copied for the others. Each circuit here also comes with its loops
written out in the text, where nothing is copied, and gives the same records.
"""
import random

import numpy as np
import pytest

from sdim import _backend
from sdim.program import Program
from sdim.stim_io import from_stim

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")


def lines(rng, n, count, noise):
    out = []
    for _ in range(count):
        some = " ".join(map(str, rng.sample(range(n), rng.randint(1, n))))
        two = " ".join(map(str, rng.sample(range(n), 2 * rng.randint(1, n // 2))))
        kind = rng.random()
        if kind < noise:
            out.append(rng.choice((f"X_ERROR(0.2) {some}", f"Z_ERROR(0.1) {some}", f"DEPOLARIZE1(0.3) {some}", f"DEPOLARIZE2(0.2) {two}")))
        elif kind < 0.6:
            out.append(rng.choice((f"M {some}", f"MR {some}", f"R {some}", f"MX {some}", f"M(0.1) {some}")))
        else:
            out.append(rng.choice((f"H {some}", f"S {some}", f"X {some}", f"CX {two}", f"CX {two}", f"CZ {two}", f"SWAP {two}", "TICK")))
    return out


def circuit_texts(rng, n, depth=0):
    """(the text with loops, the text without)"""
    folded, flat = [], []
    for _ in range(rng.randint(1, 3)):
        own = lines(rng, n, rng.randint(0, 5), rng.choice((0.1, 0.3)))
        folded += own
        flat += own
        if depth < 2 and rng.random() < (0.9 if depth == 0 else 0.2):
            rounds = rng.choice((1, 2, 3, 4, 9, 40 if depth == 0 else 5))
            inner, written = circuit_texts(rng, n, depth + 1)
            if inner:
                folded += [f"REPEAT {rounds} {{", *inner, "}"]
                flat += written * rounds
    return folded, flat


def same_rows(folded, flat, q, shots=70, later=()):
    loops, plain = (from_stim("\n".join(text) + "\n", q) for text in (folded, flat))
    for seed in (1, 2):
        found, want = (Program(circuit) for circuit in (loops, plain))
        rows = []
        for program in (found, want):
            np.random.seed(seed)
            random.seed(seed)
            # The later calls draw from a table, which has all rounds.
            rows.append([program.sample_measurements(count, dtype="auto") for count in (1, shots, 1100, *later)])
        for x, y in zip(*rows, strict=True):
            assert x.dtype == y.dtype and np.array_equal(x, y), folded


@pytest.mark.parametrize("q", (2, 3, 5, 257, 65537))
def test_random_loops(q):
    rng = random.Random(q)
    for _ in range(60 if q == 2 else 25):
        folded, flat = circuit_texts(rng, rng.randint(2, 7))
        flat += ["M 0 1"]
        same_rows(folded + ["M 0 1"], flat, q, later=(9000, 3, 3, 3, 3, 3, 3, 3, 3, 200))


@pytest.mark.parametrize("body", (["H 0"], ["X_ERROR(0.2) 0"], ["X_ERROR(0.2) 0", "Z_ERROR(0.2) 1", "X_ERROR(0.2) 1"], ["M 0"], ["MR 0 1"],
                                  ["M 0", "H 0", "M 1"], ["X_ERROR(0.2) 0", "H 0", "X_ERROR(0.2) 0"], ["TICK"], ["R 0", "H 0", "R 0 1"]))
def test_bodies_that_join_the_rounds(body):
    """A round can begin with the gate or the noise that the one before it ended with."""
    for before in ([], body[-1:], ["H 1"]):
        for after in ([], body[:1], ["H 1"]):
            for rounds in (1, 2, 3, 7, 3000):
                same_rows(before + [f"REPEAT {rounds} {{", *body, "}"] + after + ["M 0 1"], before + body * rounds + after + ["M 0 1"], 2, 5)


@pytest.mark.parametrize("q", (2, 3))
def test_long_loops_and_flat_stretches(q):
    """Rounds are skipped in the loop, in rounds that the text writes out, and with a loop next to them."""
    n = 12
    round_ = ["R " + " ".join(map(str, range(1, n, 2))), "DEPOLARIZE1(0.01) 0 2 4"]
    round_ += [f"CX {a} {a + 1}" for a in range(0, n, 2)] + [f"CX {a + 2} {a + 1}" for a in range(0, n - 2, 2)]
    round_ += ["M " + " ".join(map(str, range(1, n, 2)))]
    other = ["H 0", "DEPOLARIZE2(0.01) 0 1", "CX 0 1 2 3", "MR 1 3"]
    end = ["M " + " ".join(map(str, range(n)))]
    for folded, flat in ((["REPEAT 400 {", *round_, "}"], round_ * 400), (["REPEAT 30 {", *other, "}"] + round_ * 400, other * 30 + round_ * 400),
                         (["REPEAT 500 {", *round_, "}"] + other * 300, round_ * 500 + other * 300),
                         (["REPEAT 50 {", "REPEAT 9 {", *round_, "}", *other, "}"], (round_ * 9 + other) * 50)):
        same_rows(folded + end, flat + end, q, later=(5000, 3, 70))


def test_a_table_that_is_made_while_other_threads_draw():
    """The plan keeps its folded noise, and the table has its own copy with all rounds."""
    from concurrent.futures import ThreadPoolExecutor

    body = ["R 1 3", "DEPOLARIZE1(0.05) 0 1 2 3 4", "CX 0 1 2 3", "DEPOLARIZE2(0.05) 0 1 2 3", "CX 2 1 4 3", "M 1 3"]
    circuit = from_stim("\n".join(["REPEAT 60 {", *body, "}", "M 0 2 4"]) + "\n", 2)
    flat = from_stim("\n".join([*body * 60, "M 0 2 4"]) + "\n", 2)
    for _ in range(5):
        program = Program(circuit)
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda count: program.sample_measurements(count, dtype="auto"), [300, 20000] * 8))
        mean = np.concatenate(rows).mean(axis=0)
        assert np.abs(mean - Program(flat).sample_measurements(200000, dtype="auto").mean(axis=0)).max() < 0.01
