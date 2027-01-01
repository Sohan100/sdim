"""
The model of the reference shot's outcomes (sdim._reference_affine): the native groups, elimination and
product give the bytes of the numba kernels, on every instruction set, and a cached Program makes and
uses its model without numba.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

from sdim import _backend, _reference_affine
from tests._streams import switched

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="needs sdim._native")


def shots_of(rng, n, k, *, rank=None, wrong=False):
    """
    (rec, rows, reference, A): packed records of k + 64 shots, record rows[j] the draw j, the others random sums
    of draws and some of them equal or zero. With `rank`, the draws span only that many dimensions. With
    `wrong`, one record is no function of the draws.
    """
    m = k + 64
    draws = rng.integers(0, 2, size=(k, m), dtype=np.uint8)
    if rank is not None:
        draws[rank:] = 0
    a = rng.integers(0, 2, size=(n, k), dtype=np.uint8)
    a[rng.integers(0, n, size=n // 4)] = a[0]
    a[rng.integers(0, n, size=n // 8)] = 0
    rows = np.sort(rng.permutation(n)[:k]).astype(np.int64)
    a[rows] = np.eye(k, dtype=np.uint8)
    records = (a.astype(np.int64) @ draws % 2).astype(np.uint8)
    if wrong:
        other = next(i for i in range(n) if i not in set(rows.tolist()))
        records[other] = rng.integers(0, 2, size=m)
    words = (m + 63) >> 6
    padded = np.zeros((n, 64 * (words + 1)), dtype=np.uint8)
    padded[:, :m] = records
    padded[:, m:] = rng.integers(0, 2, size=(n, padded.shape[1] - m))      # the kernel's words past shot m
    rec = np.packbits(padded, axis=1, bitorder="little").view(np.uint64)
    return np.ascontiguousarray(rec), rows, rng.integers(0, 2, size=n, dtype=np.int64), a


def by_numba(rec, rows, reference):
    n, k = rec.shape[0], rows.shape[0]
    m = k + 64
    kw, mw = (k + 63) >> 6, (m + 63) >> 6
    matrix = np.empty((mw * 64, mw), dtype=np.uint64)
    if not _reference_affine._solve_bits(rec, rows, m, mw, np.zeros((m, kw + mw), dtype=np.uint64), matrix):
        return None
    columns = np.empty((n, kw), dtype=np.uint64)
    slots = np.full(1 << (2 * n - 1).bit_length(), -1, dtype=np.int64)
    if not _reference_affine._model_bits(rec, n, mw, matrix, k, np.zeros((mw * 8, 256, mw), dtype=np.uint64),
                                         np.empty(mw, dtype=np.uint64), slots, columns):
        return False
    base = np.empty(n, dtype=np.int64)
    _reference_affine._apply_rows(columns, reference, reference[rows], np.zeros(kw, dtype=np.uint64), base)
    return columns, base


def test_the_native_model_has_the_bytes_of_the_numba_model():
    rng = np.random.default_rng(11)
    for k in (1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 200, 321):
        for n in (k + 1, 2 * k + 5):
            rec, rows, reference, a = shots_of(rng, n, k)
            want = by_numba(rec, rows, reference)
            assert want
            bits = np.unpackbits(want[0].view(np.uint8), axis=1, bitorder="little")[:, :k]
            assert np.array_equal(bits, a)
            for isa in native.supported_isas():
                got = native.reference_model_bits(rec, rows, reference, isa)
                for x, y in zip(got, want):
                    assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
            draws = rng.integers(-3, 4, size=k)
            out = np.empty(n, dtype=np.int64)
            _reference_affine._apply_rows(*want, draws, np.zeros(want[0].shape[1], dtype=np.uint64), out)
            assert native.reference_model_outcomes(*want, draws).tobytes() == out.tobytes()


def test_shots_that_give_no_model():
    rng = np.random.default_rng(12)
    for k in (3, 64, 130):
        for options, answer in (({"rank": k - 1}, None), ({"rank": 0}, None), ({"wrong": True}, False)):
            rec, rows, reference, _ = shots_of(rng, 2 * k + 5, k, **options)
            assert by_numba(rec, rows, reference) is answer
            for isa in native.supported_isas():
                assert native.reference_model_bits(rec, rows, reference, isa) is answer


def test_arrays_that_do_not_fit_are_refused():
    rec, rows, reference, _ = shots_of(np.random.default_rng(13), 40, 20)
    for bad in ((rec, rows + 40, reference), (rec, rows - 40, reference), (rec, rows, reference[1:]),
                (rec[:, :1].copy(), rows, reference), (rec, rows[:0], reference)):
        with pytest.raises(ValueError):
            native.reference_model_bits(*bad)
    with pytest.raises(ValueError):
        native.reference_model_bits(rec, rows, reference, "nothing")
    columns, base = native.reference_model_bits(rec, rows, reference)
    with pytest.raises(ValueError):
        native.reference_model_outcomes(columns, base[1:], np.zeros(20, dtype=np.int64))
    with pytest.raises(ValueError):
        native.reference_model_outcomes(columns, base, np.zeros(65, dtype=np.int64))


PRIMES = (3, 5, 7, 31, 127, 8191, 8209, 32749, 65537, 2147483629, 2147483647)


def shots_mod(rng, q, m, g, k, *, wrong=False):
    """(shots, rows, A): m shots of g records that are A times the shot's k draws mod q, with A the identity on rows."""
    rows = rng.permutation(g)[:k].astype(np.int64)
    a = rng.integers(0, q, size=(k, g)) * (rng.random((k, g)) < rng.choice([0.05, 1]))
    a[:, rows] = np.eye(k, dtype=np.int64)
    draws = rng.integers(0, q, size=(m, k))
    draws[rng.random((m, k)) < rng.choice([0, 0.6])] = 0
    draws[rng.integers(0, m, size=3)] = q - 1
    shots = np.zeros((m, g), dtype=np.int64)
    for j in range(k):
        shots = (shots + draws[:, j:j + 1] * a[j]) % q
    if wrong:
        shots[rng.integers(0, m), next(c for c in range(g) if c not in set(rows.tolist()))] += 1
        shots %= q
    return shots, rows, a


def by_numba_mod(shots, rows, q):
    shots = shots.copy()
    return shots[:len(rows)] if _reference_affine._eliminate_mod(shots, rows, np.int64(q)) else None


@pytest.mark.parametrize("q", (2, *PRIMES))
def test_the_native_elimination_mod_q_has_the_bytes_of_the_numba_one(q):
    rng = np.random.default_rng(q)
    answers = []
    for k, g in ((1, 1), (1, 2), (2, 40), (7, 8), (31, 33), (32, 32), (32, 70), (33, 65), (63, 64), (65, 200), (100, 131)):
        for m, wrong in ((k, False), (k + 1, False), (k + 16, False), (k + 16, g > k)):
            shots, rows, a = shots_mod(rng, q, m, g, k, wrong=wrong)
            want = by_numba_mod(shots, rows, q)
            answers.append(want is not None)
            if want is not None and not wrong:
                assert np.array_equal(want, a)
            for isa in native.supported_isas():
                kept = shots.copy()
                got = native.reference_model_mod(shots, rows, q, isa)
                assert np.array_equal(shots, kept)
                assert (got is None) == (want is None)
                if want is not None:
                    assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()
    assert 10 < sum(answers) < len(answers)


def test_the_largest_entries_do_not_overflow():
    """Every entry q - 1 where the elimination allows it: a pivot block, then rows and columns of q - 1."""
    for q in PRIMES:
        for k in (32, 64, 96):
            a = np.full((k, 150), q - 1, dtype=np.int64)
            rows = np.arange(k, dtype=np.int64)
            a[:, :k] = np.eye(k, dtype=np.int64)
            draws = np.concatenate((np.eye(k, dtype=np.int64), np.full((40, k), 1), np.full((40, k), q - 1)))
            shots = np.array([[sum(int(x) * int(y) for x, y in zip(r, c)) % q for c in a.T[[0, k - 1, k]]] for r in draws])
            whole = draws @ np.zeros((k, 150), dtype=np.int64)
            whole[:, :k], whole[:, k:] = draws, shots[:, 2:]
            for isa in native.supported_isas():
                assert np.array_equal(native.reference_model_mod(whole, rows, q, isa), a)


@pytest.mark.parametrize("q", (2, *PRIMES))
def test_the_native_product_mod_q_has_the_bytes_of_the_numba_one(q):
    rng = np.random.default_rng(q)
    for k, g, n in ((0, 1, 5), (1, 1, 1), (5, 9, 40), (70, 133, 1000)):
        columns, index = rng.integers(0, q, size=(k, g)), rng.integers(0, g, size=n)
        base = rng.integers(0, q, size=n)
        for draws in (rng.integers(0, q, size=k), rng.integers(-2 ** 62, 2 ** 62, size=k), np.full(k, q - 1, dtype=np.int64)):
            want = np.empty(n, dtype=np.int64)
            _reference_affine._apply_mod(columns, index, base, draws, np.int64(q), np.zeros(g, dtype=np.int64), want)
            for isa in native.supported_isas():
                got = native.reference_model_outcomes_mod(columns, index, base, draws, q, isa)
                assert got.dtype == want.dtype and got.tobytes() == want.tobytes()


def test_the_native_groups_are_those_of_the_numba_kernel():
    rng = np.random.default_rng(5)
    for n, m, q in ((0, 3, 3), (1, 0, 3), (9, 0, 3), (1, 1, 3), (400, 1, 3), (500, 7, 3), (500, 8, 2), (600, 19, 2147483629)):
        pool = rng.integers(0, q, size=(max(n // 3, 1), m), dtype=np.int32)
        records = np.ascontiguousarray(pool[rng.integers(0, len(pool), size=n)])
        for old in (None, rng.integers(0, 3, size=n)):
            wide = records if old is None else np.concatenate((records, old[:, None].astype(np.int32)), axis=1)
            seen = {}
            index = [seen.setdefault(row.tobytes(), len(seen)) for row in wide]
            first, got = native.reference_groups(records, old)
            assert first.dtype == got.dtype == np.int64 and got.tolist() == index
            assert first.tolist() == [index.index(g) for g in range(len(seen))]


def test_equal_records_of_different_old_groups_stay_apart():
    """Equal records of 700 old groups, enough that some of them meet in one slot of the hash table."""
    records = np.zeros((1000, 64), dtype=np.int32)
    old = np.arange(1000, dtype=np.int64) % 700
    first, index = native.reference_groups(records, old)
    assert np.array_equal(first, np.arange(700)) and np.array_equal(index, old)


def test_arrays_that_do_not_fit_are_refused_mod_q():
    ok = np.eye(3, dtype=np.int64)
    rows, base = np.arange(3, dtype=np.int64), np.zeros(4, dtype=np.int64)
    for shots, at, q in ((ok, rows + 1, 5), (ok, rows - 1, 5), (ok[:2], rows, 5), (ok, rows[:0], 5), (ok + 4, rows, 5), (ok - 1, rows, 5),
                         (ok, rows, 1), (ok, rows, 1 << 31)):
        with pytest.raises(ValueError):
            native.reference_model_mod(shots.copy(), at, q)
    with pytest.raises(ValueError):
        native.reference_model_mod(ok, rows, 5, "nothing")
    for entry in (-2 ** 63, 2 ** 63 - 1):
        with pytest.raises(ValueError):
            native.reference_model_mod(np.full((3, 3), entry, dtype=np.int64), rows, 5)
    assert native.reference_model_mod(ok, np.zeros(3, dtype=np.int64), 5) is None
    index = np.array([0, 1, 2, 0], dtype=np.int64)
    for columns, i, b, draws, q in ((ok, index + 1, base, rows, 5), (ok, index - 1, base, rows, 5), (ok, index, base[1:], rows, 5),
                                    (ok, index, base, rows[1:], 5), (ok, index, base + 5, rows, 5), (ok * 5, index, base, rows, 5),
                                    (ok, index, base, rows, 1 << 31)):
        with pytest.raises(ValueError):
            native.reference_model_outcomes_mod(columns.copy(), i, b.copy(), draws.copy(), q)
    with pytest.raises(ValueError):
        native.reference_groups(np.zeros((3, 2), dtype=np.int32), base)


def in_a_child(code):
    """The words that `code` prints in a new process, with the JIT on, since no model is made without it."""
    env = {name: value for name, value in os.environ.items() if name != "NUMBA_DISABLE_JIT"}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env).stdout.split()


@pytest.mark.parametrize("q", (2, 3, 2147483629))
def test_a_program_makes_and_uses_its_model_without_numba(q):
    code = switched(False) + f"q = {q}" + """
import copy, random, sys, numpy as np
from sdim import Circuit, Program, program
program._REPLAY_REFERENCE = False
c = Circuit(20, q)
for _ in range(4):
    c.add_gate("H", list(range(20)))
    c.add_gate("CNOT", list(range(0, 20, 2)), list(range(1, 20, 2)))
    c.add_gate("N1", list(range(20)), prob=0.01, noise_channel="d")
    c.add_gate("M", list(range(20)))
p = Program(c)
for k in range(5):
    random.seed(k); np.random.seed(k)
    got = p.sample_measurements(7)
    random.seed(k); np.random.seed(k)
    assert np.array_equal(got, Program(copy.deepcopy(c)).sample_measurements(7))
print(bool(p._frame_cache.affine), "numba" in sys.modules)
"""
    out = in_a_child(code)
    assert out == ["True", "False"]


@pytest.mark.parametrize("q", (3, 2147483629))
@pytest.mark.parametrize("read", (False, True))
def test_a_dense_circuit_gets_its_model_after_few_calls_and_without_numba(q, read):
    """100 qudits, scrambled and measured twice. Where its operations were read, the shots run on the tableau."""
    code = switched(False) + f"q, read = {q}, {read}" + """
import random, sys
from sdim import Circuit, Program
r, c = random.Random(1), Circuit(100, q)
for _ in range(12):
    for i in range(100):
        c.add_gate(r.choice(["H", "P", "H_INV"]), i)
    o = list(range(100))
    r.shuffle(o)
    for i in range(0, 99, 2):
        c.add_gate("CNOT", o[i], o[i + 1])
c.add_gate("N1", 0, prob=0.1)
c.add_gate("M", list(range(100)))
c.add_gate("M", list(range(100)))
if read:
    list(c.operations)
p, came = Program(c), None
for call in range(1, 60):
    random.seed(call)
    p.sample_measurements(1)
    if came is None and p._frame_cache and p._frame_cache.affine:
        came = call
print(came, "numba" in sys.modules)
"""
    out = in_a_child(code)
    assert out[1] == "False" and int(out[0]) <= (3 if read else 30)
