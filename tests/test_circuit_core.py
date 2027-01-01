"""The circuit object of the extension: what it holds, and that its engines give the rows of the present ones."""
import random
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _frame_forward, gatedata, stim_io
from sdim._circuit_core import _GATE_IDS, core_of_text, frame_shots, held_of, new_core, noiseless_shot
from sdim._frame_forward import ForwardShots, plan_of
from sdim._symbol_run import one_shot
from sdim.stim_io import from_stim

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")

PRIMES = 2, 3, 5, 131, 32771, 2147483629
MEMORY = """
QUBIT_COORDS(1, 1.5) 7
R 0 1 2 3 4
X_ERROR(0.01) 0 1 2
TICK
REPEAT 9 {
    H 1 3
    DEPOLARIZE1(0.02) 1 3
    CX 0 1 2 3  # a comment
    DEPOLARIZE2(0.03) 0 1 2 3
    CZ 2 1 4 3
    H 1 3
    Z_ERROR(1.25e-2) 1 3
    MR 1 3
    SHIFT_COORDS(0, 1)
    REPEAT 2 {
        S 0
        X_ERROR(0.05) 4
        M 4
    }
    DETECTOR(0, 1) rec[-1] rec[-2]
    DETECTOR rec[-1]
}
RX 3
MX 3 0
DETECTOR rec[-1] rec[-5] rec[-1]
OBSERVABLE_INCLUDE(1) rec[-1] rec[-2]
M 2
OBSERVABLE_INCLUDE(1) rec[-1]
"""


def listed(circuit):
    """The operations as _CircuitCore.operations gives them."""
    out = []
    for o in circuit.operations:
        p = o.params or {}
        records, coefs = [], []
        if "expr" in p and p["expr"] != "0":
            for term in p["expr"].split(" + "):
                coef, _, rec = term.rpartition("*")
                records.append(int(rec[4:-1]))
                coefs.append(int(coef or 1))
        out.append((o.gate_id, o.qudit_index, o.target_index, p.get("noise_channel", ""), p.get("prob", 0.0), records, coefs))
    return out


def same_frames(core, circuit, shots, seed, objects=()):
    plan = plan_of([circuit], circuit.num_qudits, circuit.dimension)
    dtype = np.uint8 if circuit.dimension <= 256 else np.int64
    want = [np.empty((shots, width), dtype=dtype) for width in plan.widths]
    source = ForwardShots(plan, seed, shots)
    source.fill(source.next(shots), want, False)
    if shots >= 64:         # through the gates, which a call of many shots only takes for a very long circuit
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_circuit_core, "_MOST_WRITTEN", 0)
            _circuit_core._facts.cache_clear()
            for a, b in zip(frame_shots(core.copy(), shots, seed, dtype, objects), want):
                assert np.array_equal(a, b)
        _circuit_core._facts.cache_clear()
    if objects:     # that could have changed, so the object keeps nothing
        for a, b in zip(frame_shots(core, shots, seed, dtype, objects), want):
            assert np.array_equal(a, b)
    got = frame_shots(core, shots, seed, dtype, objects, True)
    assert got is not None
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    return got


@pytest.mark.parametrize("q", PRIMES)
def test_text_gives_the_same_operations_and_rows(q):
    core, circuit = core_of_text(MEMORY, q), from_stim(MEMORY, q)
    assert core.num_qudits == circuit.num_qudits
    assert core.operations() == listed(circuit)
    assert core.totals()[0] == len(circuit.operations)
    noise = 0
    for seed, shots in (1, 1), (2, 5), (3, 64), (4, 1500):
        noise += int(np.count_nonzero(same_frames(core, circuit, shots, seed)[0]))
    assert noise > 0
    quiet = "\n".join(line for line in MEMORY.splitlines() if "ERROR" not in line and "DEPOL" not in line)
    for seed in range(20):
        want = one_shot(from_stim(quiet, q), seed)
        # The object leaves the noise out by itself.
        for text in quiet, MEMORY:
            assert np.array_equal(noiseless_shot(core_of_text(text, q), seed), want)


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("seed", range(6))
def test_random_circuits(q, seed):
    rng = random.Random(1000 * seed + q)
    n = rng.choice((2, 5, 70))
    core, circuit = new_core(n, q), Circuit(n, q)
    quiet = Circuit(n, q)
    measured = 0
    for _ in range(rng.choice((30, 300))):
        name = rng.choice([g for g in _GATE_IDS if g not in ("TICK",)] + ["DETECTOR", "LOGICAL_OBSERVABLE", "M", "CNOT", "H"])
        if name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            back = sorted(rng.sample(range(-measured, 0), min(measured, rng.randrange(5))))
            coefs = [rng.randrange(1, q) for _ in back]
            core.append_sum(name != "DETECTOR", back, coefs)
            circuit.add_gate(name, expr=" + ".join(f"{c}*rec[{r}]" for c, r in zip(coefs, back)) or "0")
            continue
        qudits = rng.sample(range(n), rng.randrange(1, n // 2 + 1))
        others = [rng.choice([b for b in range(n) if b != a]) for a in qudits]
        if name == "N1":
            channel, p = rng.choice("fpd"), rng.choice((0.0, 0.1, 0.01, 0.2))
            core.append(17, qudits, None, channel, p)
            circuit.add_gates("N1", qudits, noise_channel=channel, prob=p)
        elif name == "N2":
            core.append(18, qudits, others, "", 0.05)
            circuit.add_gates("N2", qudits, others, prob=0.05)
        else:
            two = 9 <= _GATE_IDS[name] <= 13
            core.append(_GATE_IDS[name], qudits, others if two else None)
            for c in circuit, quiet:
                c.add_gates(name, qudits, *([others] if two else []))
            measured += len(qudits) * (name in ("M", "M_X"))
    assert core.totals()[0] == len(circuit.operations)
    for shots in 1, 8, 9, 700:
        same_frames(core, circuit, shots, seed)
    assert np.array_equal(noiseless_shot(core, seed), one_shot(quiet, seed))


def test_copies_and_joins():
    a = core_of_text("R 0 1\nREPEAT 3 {\n H 0\n CX 0 1\n M 1\n DETECTOR rec[-1]\n}\n")
    before = a.operations()
    b = a.copy()
    b.append(5, [0])
    assert a.operations() == before and b.operations() == before + [(5, 0, None, "", 0.0, [], [])]
    c = a.copy()
    c.join(b)
    assert c.operations() == before + b.operations()
    c = a.copy()
    c.join(c, 4)
    assert c.operations() == 5 * before
    assert c.totals() == tuple(5 * k for k in a.totals())
    assert c.rows() == 2 * a.rows() + 1


def test_many_rounds_stay_folded():
    core = core_of_text("R 0\nREPEAT 1000000 {\n X_ERROR(0.1) 0\n M 0\n}\nDETECTOR rec[-1]\n")
    assert core.rows() == 5 and core.totals()[1] == 1000000


@pytest.mark.parametrize("text", [
    "M !0", "CX rec[-1] 0", "H 0 0 x", "CX 0", "CX 1 1", "M(0.9) 0", "DETECTOR rec[-1]", "REPEAT 0 {\nH 0\n}", "REPEAT 2 {\nH 0", "}",
    "H 0 }", "MPP X0*X0", "MPP(0.7) X0", "S[T] 0", "X_ERROR(0.9) 0", "X_ERROR 0", "H(1) 0", "h 0", "H 16777216", "H 0 # \u2028", "NOPE 1",
    "REPEAT 2 {\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n}",
])
def test_other_text_is_left_to_the_present_reader(text):
    assert core_of_text(text) is None


@pytest.mark.parametrize("isa", _backend.native_supported_isas())
def test_instruction_sets_give_the_same_rows(isa, monkeypatch):
    core = core_of_text(MEMORY)
    want = [*frame_shots(core, 700, 3), noiseless_shot(core, 3)]
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    for a, b in zip([*frame_shots(core, 700, 3), noiseless_shot(core, 3)], want):
        assert np.array_equal(a, b)


def test_refused_calls_leave_the_circuit_as_it_was():
    core = new_core(3, 3)
    core.append(9, [0, 1], [1, 2])
    core.append(14, [-1])
    before, totals = core.operations(), core.totals()
    for call in (lambda: core.append(9, [0, 1], [1, 1]), lambda: core.append(5, [0, 3]), lambda: core.append(9, [0, 1], [1]),
                 lambda: core.append(5, [0, "a"]), lambda: core.append_sum(False, [-2], [1]), lambda: core.append_sum(False, [-1], [3]),
                 lambda: core.append(5), lambda: core.append(99, [0]), lambda: core.close_loop(), lambda: core.open_loop(0)):
        with pytest.raises((IndexError, ValueError, TypeError, RuntimeError)):
            call()
        assert core.operations() == before and core.totals() == totals


class Word:
    """An int that runs a function when it is read."""

    def __init__(self, value, act):
        self.value, self.act = value, act

    def __index__(self):
        self.act()
        return self.value


def test_python_code_that_runs_while_words_are_read():
    core, copies = new_core(3, 2), []
    core.append(5, [0])
    core.append(5, [Word(1, lambda: copies.append(core.copy())), 2])
    assert copies[0].totals()[0] == 1 and core.totals()[0] == 3

    def change():
        core.append(1, [0])
        copies.clear()

    copies.append(core.copy())
    core.append(5, [Word(1, change)])
    assert [o[0] for o in core.operations()] == [5, 5, 5, 1, 5]
    qudits = [Word(0, lambda: qudits.clear()), 1, 2]
    core.append(5, qudits)
    assert core.totals()[0] == 6
    controls = [Word(0, lambda: targets.clear()), 1]
    targets = [2, 2]
    with pytest.raises(ValueError):
        core.append(9, controls, targets)
    core.append(14, [0, 1])
    before = core.operations()
    seen = []
    core.append_sum(False, [-2, -1], [1, 1])
    with pytest.raises((TypeError, RuntimeError, ValueError)):
        core.append_sum(False, [-1, "a"], [1, 1])
    with pytest.raises(IndexError):
        core.append(5, [Word(7, lambda: seen.append(core.copy()))])
    assert core.operations()[:-1] == before and seen[0].operations() == core.operations()


def test_what_the_object_refuses():
    core = new_core(3, 3)
    core.append(14, [0])
    before = core.operations(), core.totals()
    for call in (lambda: core.append(17, [0], None, "x", 0.1), lambda: core.append(17, [0], None, "", 0.1),
                 lambda: core.append(17, [0], None, "f", -1.0), lambda: core.append(17, [0], None, "f", float("nan")),
                 lambda: core.append(17, [0], None, "\u00e9", 0.1), lambda: core.append(17, [0], None, "fp", 0.1),
                 lambda: core.append(18, [0], [1], "f", 0.1), lambda: core.append(5, [0], None, "f"),
                 lambda: core.append_row(9, 1, [0]), lambda: core.append_row(5, 2, [0, 1]), lambda: core.append_row(18, 1, [0]),
                 lambda: core.append_row(19, 1, [0]), lambda: core.append_row(27, 2, [0, 1]), lambda: core.append_row(5, 0, []),
                 lambda: core.append_row(22, 1, [0], scalar=2, inverse=1), lambda: core.join(core, -1)):
        with pytest.raises(ValueError):
            call()
    assert (core.operations(), core.totals()) == before


def test_widths_and_failed_joins():
    core, wide, empty = new_core(2, 2), new_core(6, 2), new_core(9, 2)
    core.append(14, [0, 1])
    wide.append(14, [5])
    core.join(wide)
    assert core.num_qudits == 6
    assert core.operations()[-1][1] == 5
    core.join(empty)
    assert core.num_qudits == 9
    before = core.operations(), core.totals(), core.rows()
    with pytest.raises(OverflowError):
        core.join(core, 2**62)
    core.join(empty, 0)
    assert (core.operations(), core.totals(), core.rows()) == before
    core.append_sum(False, [-3], [1])          # the records are those from before too
    with pytest.raises(IndexError):
        core.append_sum(False, [-4], [1])


def test_many_tags_and_kinds():
    text = "".join(f"H[t{k % 3000}] 0\nX_ERROR({k % 700 + 1}e-4) 0\n" for k in range(9000))
    core = core_of_text(text)
    assert core.operations() == listed(from_stim(text))
    again = core.copy()
    again.join(core)
    assert again.operations() == 2 * core.operations()
    assert again.row(18000 + 2 * 2999)[-1] == again.row(2 * 2999)[-1] == "t2999"


def test_numbers_and_lines_of_the_reader():
    for text in ("REPEAT 110680464442257309697 {\nH 0\n}", "REPEAT 1152921504606846976 {\n REPEAT 2 {\n }\n}", "REPEAT 60000000 {\n}\nREPEAT 60000000 {\n}",
                 "REPEAT 60000000 {\nSHIFT_COORDS(1)\nTICK\n}", "H 18446744073709551616", "H 18446744073709551617", "REPEAT {\nH 0\n}", "X_ERROR(e5) 0",
                 "X_ERROR(1e) 0", "X_ERROR(.) 0", "M 0\nDETECTOR rec[-]", "M 0\nDETECTOR rec[-18446744073709551617]"):
        assert core_of_text(text) is None, text
    for text in "SHIFT_COORDS(1)", "TICK", "", "REPEAT 5 {\n}", "# H 4":
        assert core_of_text(text).num_qudits == from_stim(text).num_qudits == 1, text
    assert core_of_text("SHIFT_COORDS(1) 4") is None


@pytest.mark.parametrize("q", (2, 3, 7))
def test_rates_that_share_a_group_and_nested_loops(q):
    text = """R 0 1 2
REPEAT 7 {
    X_ERROR(0.01) 0 1 2
    X_ERROR(0.0101) 0 1 2
    REPEAT 3 {
        S_DAG 0 1
        H 0
        REPEAT 2 {
            DEPOLARIZE1(0.02) 1 2
            DEPOLARIZE1(0.03) 0
            MR 1 2
        }
        S 2
        CX 2 0
    }
    S_DAG 2
    H 2
    M 0
    DETECTOR rec[-1] rec[-2]
    DETECTOR rec[-3] rec[-9]
}
MR 0 1
DETECTOR rec[-1] rec[-2]
"""
    core, circuit = core_of_text(text, q), from_stim(text, q)
    assert core.operations() == listed(circuit)
    ids = [o.gate_id for o in circuit.operations]
    assert core.totals()[1:3] == (ids.count(14), ids.count(14) + ids.count(16))
    for shots in 64, 5000:
        assert same_frames(core, circuit, shots, 11)[0].any()
    quiet = from_stim("\n".join(line for line in text.splitlines() if "ERROR" not in line and "DEPOL" not in line), q)
    for seed in range(10):
        assert np.array_equal(noiseless_shot(core, seed), one_shot(quiet, seed))


def test_a_run_with_more_than_16_million_events():
    text = "R 0 1\nREPEAT 10000 {\n X_ERROR(0.3) 0 1 0 1 0 1\n M 0\n}\nDETECTOR rec[-1]\nDETECTOR rec[-10000]"
    core = core_of_text(text)
    same_frames(core, from_stim(text), 1024, 3)


@pytest.mark.parametrize("q", (2, 5))
@pytest.mark.parametrize("written", (True, False))
def test_threads_share_a_call(q, written, monkeypatch):
    core = core_of_text(MEMORY, q)
    want = frame_shots(core, 6001, 5)
    parts = []

    def share(draw, *rest):
        def counted(first, end):
            parts.append((first, end))
            draw(first, end)
        monkeypatch.setattr(_circuit_core, "thread_count", lambda: 3)
        monkeypatch.setattr(_frame_forward, "_THREAD_NS", 1)
        _share_shots(counted, *rest)

    _share_shots = _circuit_core._share_shots
    monkeypatch.setattr(_circuit_core, "_share_shots", share)
    if not written:
        monkeypatch.setattr(_circuit_core, "_MOST_WRITTEN", 0)
    _circuit_core._facts.cache_clear()
    try:
        got = frame_shots(core, 6001, 5)
    finally:
        _circuit_core._facts.cache_clear()
    assert len(parts) > 3 and sorted(parts)[0][0] == 0 and max(parts)[1] == 6001
    for a, b in zip(got, want):
        assert np.array_equal(a, b)


def test_an_error_in_a_part_comes_out(monkeypatch):
    core = core_of_text(MEMORY)

    def share(draw, count, *rest):
        draw(0, count + 1)

    monkeypatch.setattr(_circuit_core, "_share_shots", share)
    _circuit_core._facts.cache_clear()
    try:
        with pytest.raises(ValueError):
            frame_shots(core, 5000, 5)
    finally:
        _circuit_core._facts.cache_clear()


@pytest.mark.parametrize("q", (2, 3))
def test_the_table_stays_until_the_circuit_changes(q):
    text = "\n".join(line for line in MEMORY.splitlines() if not line.startswith("OBS"))
    changes = [lambda c: c.append_row(14, 1, [0]), lambda c: c.append_sum(True, [-1], [1]), lambda c: c.join(core_of_text("X_ERROR(0.3) 0\nM 0", q)),
               lambda c: (c.open_loop(3), c.append_row(5, 1, [0]), c.close_loop()), lambda c: c.append_row(17, 1, [2], "f", 0.2)]
    for change in changes:
        core, few = core_of_text(text, q), 9
        plain = [x[:few] for x in frame_shots(core, 1000, 8)]
        core = core_of_text(text, q)
        for a, b in zip(frame_shots(core, few, 8), plain):
            assert np.array_equal(a, b)
        plan = core.table_bytes()                           # a small call makes a plan without a table
        want = frame_shots(core, 1000, 8)
        size = core.table_bytes()
        assert size != plan and size > 0 and plan > 0       # the one with a table holds no gates
        for shots in few, 1000, 300:                        # and takes one that is there
            for a, b in zip(frame_shots(core, shots, 8), want):
                assert np.array_equal(a, b[:shots])
        other = core.copy()
        assert other.table_bytes() == size
        change(other)
        assert other.table_bytes() == 0 and core.table_bytes() == size
        fresh = core_of_text(text, q)
        change(fresh)
        for shots in few, 1000:
            for a, b in zip(frame_shots(other, shots, 8), frame_shots(fresh, shots, 8)):
                assert np.array_equal(a, b)
        for a, b in zip(frame_shots(core, 1000, 8), want):
            assert np.array_equal(a, b)


@pytest.mark.parametrize("q, limit", [(2, 256), (3, 64)])
@pytest.mark.parametrize("line", ["", "X_ERROR(0.45) 0\nM 0\nDETECTOR rec[-1]\n"])     # the rate needs a plan from Python
def test_many_small_calls_make_the_table(q, limit, line):
    core = core_of_text(MEMORY + line, q)
    want = frame_shots(core.copy(), 1000, 8)
    sizes = []
    for shots in [1, 7, 1, limit - 10, 1, 1, 5, 1]:         # they pass the limit with the fifth
        for a, b in zip(frame_shots(core, shots, 8), want):
            assert np.array_equal(a, b[:shots])
        sizes.append(core.table_bytes())
    assert len(set(sizes[:4])) == 1 and len(set(sizes[4:])) == 1 and 0 < sizes[0] != sizes[4] > 0
    # A copy goes on with the count, and a change starts a new one.
    core = core_of_text(MEMORY + line, q)
    frame_shots(core, limit - 1, 8)
    small, other = core.table_bytes(), core.copy()
    frame_shots(other, 1, 8)
    assert other.table_bytes() != small == core.table_bytes()
    core.append_row(5, 1, [0])
    assert core.table_bytes() == 0
    frame_shots(core, limit - 1, 8)
    plan = core.table_bytes()
    frame_shots(core, 1, 8)
    assert 0 < plan != core.table_bytes()


def test_a_change_during_the_first_batch(monkeypatch):
    core = core_of_text(MEMORY + "X_ERROR(0.0123456789) 1\nM 1")
    share = _circuit_core._share_shots

    def changing(*args):        # C++ calls it for the parts of a call with many shots
        if core.rows() == rows:
            core.append_row(17, 1, [0], "f", 0.5)
        return share(*args)

    rows = core.rows()
    monkeypatch.setattr(_circuit_core, "_share_shots", changing)
    _circuit_core._facts.cache_clear()
    try:
        got = frame_shots(core, 1000, 8)
    finally:
        monkeypatch.undo()
        _circuit_core._facts.cache_clear()
    assert core.rows() == rows + 1 and core.table_bytes() == 0
    want = frame_shots(core_of_text(MEMORY + "X_ERROR(0.0123456789) 1\nM 1"), 1000, 8)
    for a, b in zip(got, want):
        assert np.array_equal(a, b)


def test_a_circuit_without_a_table_keeps_its_plan(monkeypatch):
    core = core_of_text(MEMORY, 3)
    want = frame_shots(core.copy(), 1000, 8)
    monkeypatch.setattr(_circuit_core, "_MOST_WRITTEN", 0)
    _circuit_core._facts.cache_clear()
    try:
        for _ in range(2):
            for a, b in zip(frame_shots(core, 1000, 8), want):
                assert np.array_equal(a, b)
            assert core.table_bytes() > 0
    finally:
        _circuit_core._facts.cache_clear()


def test_threads_draw_from_one_table():
    core = core_of_text(MEMORY)
    want = frame_shots(core_of_text(MEMORY), 3000, 8)
    with ThreadPoolExecutor(4) as pool:
        for got in pool.map(lambda _: frame_shots(core, 3000, 8), range(40)):
            for a, b in zip(got, want):
                assert np.array_equal(a, b)


def every_noise(q, rng, n=6, size=60):
    """A circuit with loops and noise of all kinds, among them rates up to 1, tables, and rates that share a group."""
    c = Circuit(n, q)
    for _ in range(size):
        a, b = rng.sample(range(n), 2)
        name = rng.choice(["H", "P", "CNOT", "CZ_INV", "M", "RESET", "M_X", "MUL", "table", "N1", "N1", "N2"])
        if name == "table":
            kind = rng.randrange(4 if q < 4 else 3)
            if kind == 0:
                c.add_gate("N1", [a, b], pauli_probs={(1, 0): 0.2, (q - 1, 1): rng.choice((0.1, 0.7))})
            elif kind == 1:
                c.add_gate("N2", a, b, pauli_probs={"X*,Z*": 0.01, "Z*,X*": 0.02})
            elif kind == 2:
                c.add_gate("N1", a, pauli_probs={"X*": 0.005})
            else:
                dist = [30.0] + [rng.random() for _ in range(q ** 4 - 1)]
                c.add_gate("N2", a, b, prob_dist=[x / sum(dist) for x in dist])
        elif name == "N1":
            c.add_gate(name, [a, b], prob=rng.choice((0.001, 0.0011, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0)), noise_channel=rng.choice("fpd"))
        elif name == "N2":
            c.add_gate(name, a, b, prob=rng.choice((0.002, 0.5, 0.95, 1.0)))
        elif name == "MUL":
            c.add_gate(name, a, a=rng.randrange(1, q))
        else:
            c.add_gate(name, a, *([b] if name.startswith("C") else []))
    c.add_gate("M", list(range(n)))
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-3]")
    c.add_gate("DETECTOR", expr=f"{q - 1}*rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-4]")
    return c


@pytest.mark.parametrize("q", PRIMES)
def test_noise_of_every_kind(q):
    planned = 0
    for k in range(10):
        rng = random.Random(q + k)
        circuit = every_noise(q, rng) * rng.choice((1, 40))
        held = held_of(circuit)
        for shots in 1, 70, 1500:
            same_frames(held.core, circuit, shots, k, held.objects)
        # The table that is kept, and a copy that changes after it.
        assert held.core.table_bytes() > 0
        same_frames(held.core, circuit, 5, k + 1, held.objects)
        planned += held_of(circuit).core.frame_shots(1, 1, *_circuit_core._facts(q, np.int64), "scalar", None, 0.0) is False
        circuit.add_gate("N1", 0, pauli_probs={(1, 0): 0.6})
        held = held_of(circuit)
        same_frames(held.core, circuit, 300, k, held.objects)
    assert planned > 5


@pytest.mark.parametrize("q", [2, 3, 32771])
def test_large_rates_in_text(q):
    """Up to the rates that leave a qudit without any information, where the reader stops."""
    limits = {"X_ERROR": 1 - 1 / q, "Z_ERROR": 1 - 1 / q, "DEPOLARIZE1": 0.75, "DEPOLARIZE2": 0.9375}
    for part in 0.3, 0.6, 0.9, 1:
        def noisy(match):
            return f"{match[1]}({int(limits[match[1]] * part * 1e6) / 1e6})"
        text = re.sub(r"(\w*ERROR|DEPOLARIZE\d)\(.*?\)", noisy, MEMORY)
        core = core_of_text(text, q)
        assert core is not None and text != MEMORY
        for shots in 1, 9, 2000:
            same_frames(core, from_stim(text, q), shots, 4)


def test_what_the_forward_sampler_refuses():
    core = new_core(2, 3)
    core.append_row(17, 1, [0], "t", 0.0, 0, 0, 0)
    core.append_row(14, 1, [0])
    core.append_sum(False, [-1], [1])
    assert frame_shots(core, 3, 1) is None                                              # without its table
    assert frame_shots(core, 3, 1, objects=[{"pauli_probs": {(1, 0): 1.5}}]) is None    # which isn't valid
    assert frame_shots(core, 3, 1, objects=[{"pauli_probs": {(1, 0): 1.0}}])[0].tolist() == [[1]] * 3


def test_text_that_from_stim_reads_in_another_way(monkeypatch):
    for q in 1, True:
        assert core_of_text("H 0\nM 0\n", q) is None
        with pytest.raises(ValueError, match="prime dimension"):
            from_stim("H 0\nM 0\n", q)
    for q in 4, 6, 12, 2147483646:
        assert core_of_text("H 0\nM 0\n", q) is None
        circuit = from_stim("H 0\nM 0\n", q)
        assert circuit.dimension == q and [op.name for op in circuit.operations] == ["H", "M"]
    for module, switch in (gatedata, "_TAGS"), (stim_io, "_INDEX_EVERY_TEXT"):
        with monkeypatch.context() as patch:
            patch.setattr(module, switch, True)
            assert core_of_text("M 0\n") is None
    assert core_of_text("M 0\n") is not None


def test_long_loops(monkeypatch):
    text, rounds = "R 0 1\nREPEAT %d {\n    H 0\n    CX 0 1\n    X_ERROR(0.1) 0\n    M 0\n    DETECTOR rec[-1]\n}\nM 1\n", 2 ** 40
    assert core_of_text(text % rounds) is None              # from_stim refuses it too, with its message
    with pytest.raises(ValueError, match="raise sdim.stim_io.MAX_INSTRUCTIONS"):
        from_stim(text % rounds)
    monkeypatch.setattr(stim_io, "MAX_INSTRUCTIONS", 2 ** 50)
    core = core_of_text(text % rounds)
    assert core.totals() == (5 * rounds + 3, rounds + 1, rounds + 3, rounds, 0) and core.rows() < 12
    circuit = Circuit(2, 2)
    circuit.add_gate("RESET", [0, 1])
    store = circuit.__dict__["operations"]
    store._open_loop(rounds)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="f")
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    store._close_loop()
    circuit.add_gate("M", 1)
    found = _circuit_core.held_core(circuit)
    assert found[0].totals() == core.totals()
    for one in core, found[0]:
        assert noiseless_shot(one, 1) is None and _circuit_core.noisy_shot(one) is None and frame_shots(one, 1, 1) is None
    for use in (lambda: len(circuit.operations), lambda: Program(circuit).sample_measurements(1, method="tableau"),
                lambda: Program(circuit).sample_detectors(1)):
        with pytest.raises(OverflowError, match="too many operations to write them out"):
            use()
    monkeypatch.setattr(stim_io, "MAX_INSTRUCTIONS", 2 ** 70)
    assert core_of_text("REPEAT %d {\nREPEAT %d {\nM 0 1 2 3\n}\n}\n" % (2 ** 31, 2 ** 31)) is None         # 2^64 records


def test_more_operations_than_lines():
    text = "R" + " 0 1 2 3 4 5 6 7 8 9" * 1 + "\nREPEAT 11000000 {\n    H 0 1 2 3 4 5 6 7 8 9\n}\nM 0\n"
    assert core_of_text(text).totals()[0] == 110000011
