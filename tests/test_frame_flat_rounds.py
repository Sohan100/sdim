"""Differential checks for repeated flat frame reads and their irregular suffixes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim.circuit import operations_of

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs native frame calls")


def _circuit(mode, separate, dimension=2):
    c = Circuit(8, dimension)
    q = [4, 5, 6]
    if mode.startswith("callback_"):
        c.add_gate("MUL", 0, a=1)
    c.add_gates("RESET", list(range(8)))
    boundary = {"below": -1, "at": 0, "above": 1}
    rounds = 1170 if mode in boundary else 1171
    for turn in range(rounds):
        # TICK has no effect on the frame. Moving it in every third round
        # breaks the repetition without changing the row or operand count.
        tick = turn + 1 < rounds or mode not in ("end", "below")
        moved = tick and separate and turn % 3 == 2
        p = 0.01001 if mode == "rate" and turn == 900 else 0.01
        c.add_gates("N1", [0, 1, 2, 3], noise_channel="d", prob=p)
        c.add_gates("H", q)
        if moved:
            c.add_gate("TICK")
        c.add_gates("N1", q, noise_channel="d", prob=0.01)
        targets = q[::-1] if mode == "operands" and turn == 1170 else q
        c.add_gates("CNOT", [0, 1, 2], targets)
        c.add_gates("N2", [0, 1, 2], targets, prob=0.0125)
        c.add_gates("H_INV", q)
        c.add_gates("N1", q, noise_channel="f", prob=0.003)
        c.add_gates("M", q)
        c.add_gates("RESET", q[:2] if mode == "spacing" and turn == 0 else q)
        c.add_gates("N1", q, noise_channel="f", prob=0.003)
        if mode == "join" and turn:
            c.add_gates("N1", [0, 1, 2, 3], noise_channel="d", prob=0.01)
        for k in range(1, 4):
            expr = f"rec[-{k}]"
            if turn:
                expr += " + rec[0]" if mode == "absolute" else f" + rec[-{k + 3}]"
            if mode == "residues" and turn:
                expr = f"2*rec[-{k}] - 3*rec[-{k + 3}] + {dimension}*rec[-{k + 1}]"
            if mode == "terms" and k == 2 and turn == 1169:
                expr = "rec[-3] + rec[-5]"
            c.add_gate("DETECTOR", expr=expr)
        if tick and not moved:
            c.add_gate("TICK")
    if mode != "end":
        rate = 0.01 if mode in ("same", "mixed") else 0.01001
        c.add_gate("N1", 1, noise_channel="p" if mode == "mixed" else "d", prob=rate)
        c.add_gate("M", 1)
        c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    if mode.startswith("callback_"):
        c.add_gate("MUL", 0, a=1)
        c.add_gate("MUL", 2, a=1)
    if mode == "above":
        c.add_gate("TICK")
    if mode in boundary:
        # The middle case is one initial row, 1170 x 14 rows, then three final rows.
        assert operations_of(c)._packed() == 16384 + boundary[mode]
    return c


def _digest(parts):
    return tuple((a.shape, a.dtype.str, sha256(a.tobytes()).digest()) for a in parts)


def _trace(mode, separate, dimension=2):
    random.seed(31415)
    np.random.seed(27182)
    c = _circuit(mode, separate, dimension)
    p = Program(c)
    results = []
    for n in (1, 8, 65, 257):
        arrays = p.sample_detectors(n, dtype="auto", bit_packed=dimension == 2 and n in (8, 257))
        results.append((_digest(arrays), _random_state(), np.random.bytes(17), random.getrandbits(96)))
        if n == 1:
            plan = p.__dict__["_forward_plan"][1]
            frame = plan.native
            blocks, kinds = frame.parts()
            results.append((blocks, kinds, frame.counts(len(kinds)), frame.records(), frame.widths()))
            if mode in ("places", "bits"):
                assert plan.make_table(mode)
        if n == 65 and mode == "append":
            c.add_gate("DETECTOR", expr="rec[-1]")
    if mode == "append":
        # The two detector counts occupy the same number of packed bytes.
        det, obs = p.sample_detectors(1, dtype="auto", bit_packed=False)
        assert det.shape == (1, 3514) and obs.shape == (1, 1)
        results.append((_digest([det, obs]), _random_state()))
    records = p.sample_measurements(17, dtype="auto", bit_packed=dimension == 2)
    results.append((_digest([records]), _random_state()))
    return results


@pytest.mark.parametrize("mode", [
    "below", "at", "above", "same", "end", "terms", "absolute", "spacing",
    "operands", "rate", "join", "append", "places", "bits",
])
def test_flat_rounds_match_rows_with_moved_ticks(mode):
    _compare(mode, 2)


@pytest.mark.parametrize("dimension, mode", [
    (3, "same"), (6, "residues"), (65537, "spacing"), (2**31 - 2, "mixed"),
    (2**31 - 1, "residues"), (2**31 - 2, "operands"), (6, "absolute"), (3, "rate"),
])
def test_flat_qudit_rounds(dimension, mode):
    _compare(mode, dimension)


def _compare(mode, dimension):
    # The native scratch area is thread local. Start both traces with an empty area and avoid concurrent draws.
    old = random.getstate(), np.random.get_state()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            flat = pool.submit(_trace, mode, False, dimension).result()
        with ThreadPoolExecutor(max_workers=1) as pool:
            control = pool.submit(_trace, mode, True, dimension).result()
        assert flat == control
    finally:
        random.setstate(old[0])
        np.random.set_state(old[1])


def _random_state():
    key, words, loc, pending, value = np.random.get_state()
    return sha256(repr((random.getstate(), key, loc, pending, value)).encode() + words.tobytes()).digest()


def _callback_trace(mode, separate):
    from struct import iter_unpack
    from sdim import _frame_forward as fw

    random.seed(31415)
    np.random.seed(27182)
    c = _circuit(mode, separate)
    store = operations_of(c)
    rows = store._packed()
    detector = max(i for i, row in enumerate(iter_unpack("=iiqqii", store.rows)) if row[0] == 19)
    initial = _random_state()
    q, per_word, fill_width, fixed = fw._small_facts(2)
    called = []

    def visit(head, value):
        called.append(store.readers)
        if mode == "callback_edit" and len(called) == 1:
            store.blocks[detector][4]["expr"] = "rec[-1]"
            assert store.count() == rows
        if mode == "callback_raise" and len(called) == 2:
            raise KeyError("suffix callback")
        return fixed(head, value)

    def first():
        return fw._small_calls().first(store, 8, q, per_word, fill_width, visit, 1, np.dtype(np.uint8), False)

    if mode == "callback_raise":
        with pytest.raises(KeyError, match="suffix callback"):
            first()
        assert called == [1, 1] and _random_state() == initial
        result = ("raised",)
    elif mode == "callback_edit":
        assert first() == 0
        assert called == [1] and _random_state() == initial
        result = ("declined",)
    else:
        plan, count, det, obs, expected = first()
        assert count == rows and called == [1, 1, 1]
        assert tuple(plan.factors()) == (1, 1, 1, 1, 1, 1)
        continuation = fw._small_calls().again(plan, 65, np.dtype(np.uint8), True, False)
        result = (_digest([det, obs]), _digest(continuation), plan.parts(), expected)
    assert store.readers == 0
    return result, called, _random_state()


@pytest.mark.parametrize("mode", ["callback_edit", "callback_raise", "callback_ok"])
def test_prefix_and_tail_callbacks_match_unrolled(mode):
    old = random.getstate(), np.random.get_state()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            flat = pool.submit(_callback_trace, mode, False).result()
        with ThreadPoolExecutor(max_workers=1) as pool:
            control = pool.submit(_callback_trace, mode, True).result()
        assert flat == control
    finally:
        random.setstate(old[0])
        np.random.set_state(old[1])
