"""The circuit object of the extension: what it holds, and that its engines give the rows of the present ones."""
import random

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._circuit_core import _GATE_IDS, core_of_text, frame_shots, new_core, noiseless_shot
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


def same_frames(core, circuit, shots, seed):
    plan = plan_of([circuit], circuit.num_qudits, circuit.dimension)
    dtype = np.uint8 if circuit.dimension <= 256 else np.int64
    want = [np.empty((shots, width), dtype=dtype) for width in plan.widths]
    source = ForwardShots(plan, seed, shots)
    source.fill(source.next(shots), want, False)
    got = frame_shots(core, shots, seed, dtype)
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
    "M !0", "CX rec[-1] 0", "H 0 0 x", "CX 0", "CX 1 1", "M(0.1) 0", "DETECTOR rec[-1]", "REPEAT 0 {\nH 0\n}", "REPEAT 2 {\nH 0", "}",
    "H 0 }", "MPP X0*X1", "S[T] 0", "X_ERROR(0.9) 0", "X_ERROR 0", "H(1) 0", "h 0", "H 16777216", "H 0 # \u2028", "NOPE 1",
    "REPEAT 2 {\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n}",
])
def test_other_text_is_left_to_the_present_reader(text):
    assert core_of_text(text) is None


@pytest.mark.parametrize("text", ["DEPOLARIZE1(0.3) 0\nM 0\nDETECTOR rec[-1]"])
def test_noise_with_a_table_of_its_own_is_left_to_the_present_sampler(text):
    assert frame_shots(core_of_text(text), 1, 1) is None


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
