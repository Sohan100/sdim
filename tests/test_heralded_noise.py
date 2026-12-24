"""
Heralded noise: `HERALDED_ERASE` and `HERALDED_PAULI_CHANNEL_1` in Stim text, their exact laws, and
the comparison with Stim.
"""
import math
import pickle
import random
import time

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim.dem import DetectorErrorModel
from sdim.stim_io import _from_stim_native, from_stim, to_stim
from tests._law import dem_law
from tests._statevector import detector_law

BELL = """MPP Z0*Z1 X0*X1
HERALDED_PAULI_CHANNEL_1(0.05, 0.1, 0.15, 0.2) 0
HERALDED_ERASE(0.3) 1
MPP Z0*Z1 X0*X1
DETECTOR rec[-1] rec[-5]
DETECTOR rec[-2] rec[-6]
DETECTOR rec[-3]
DETECTOR rec[-4]
"""


def _python(text):
    with _backend._without_native():
        return from_stim(text)


def _random_text(rng: random.Random, n: int = 3) -> str:
    """Two rounds of a random stabilizer group's products, with heralds and other noise between them."""
    products = rng.sample(["X0*X1", "Z0*Z1", "Y0*Y1", "Z1*Z2", "X0*X1*X2"], 2)
    if set(products) & {"X0*X1*X2"} or {"X0*X1", "Z1*Z2"} == set(products) or {"Y0*Y1", "Z1*Z2"} == set(products):
        products = products[:1]
    lines = [f"MPP {p}" for p in products]
    heralds = 0
    for _ in range(3):
        q = rng.randrange(n)
        lines.append(rng.choice(["HERALDED_ERASE(0.25) {}", "HERALDED_PAULI_CHANNEL_1(0.1, 0.05, 0, 0.2) {}",
                                 "HERALDED_PAULI_CHANNEL_1(0, 0, 0.3, 0) {}"]).format(q))
        heralds += 1
        lines.append(rng.choice([f"H {q}\nH {q}", f"X_ERROR(0.1) {q}", "TICK"]))
    lines += [f"MPP {p}" for p in products]
    m = len(products)
    lines += [f"DETECTOR rec[-{k}] rec[-{k + m + heralds}]" for k in range(1, m + 1)]
    lines += [f"DETECTOR rec[-{m + k}]" for k in range(1, heralds + 1)]
    return "\n".join(lines) + "\n"


def test_native_and_python_read_the_same():
    text = BELL + "REPEAT 3 {\nHERALDED_ERASE(0.1) 1 0 1\nMPP X0*X1\n}\nHERALDED_ERASE(0) 3\nHERALDED_ERASE(1) 2\n"
    a, b = from_stim(text), _python(text)
    assert str(a) == str(b) and a.num_qudits == b.num_qudits == 5
    if _backend._native() is not None:
        assert _from_stim_native(text, 2) is not None


def test_law_is_the_oracles():
    for seed in range(25):
        c = from_stim(_random_text(random.Random(seed)))
        np.testing.assert_allclose(dem_law(DetectorErrorModel.from_circuit(c)),
                                   detector_law(c, max_branches=2_000_000), atol=1e-9, err_msg=str(seed))


def _counts(rows):
    rows = np.asarray(rows) % 2
    return np.bincount(rows.astype(np.int64) @ (1 << np.arange(rows.shape[1])), minlength=1 << rows.shape[1])


def _chi_square(observed, law):
    stats = pytest.importorskip("scipy.stats")
    keep = law > 0
    assert observed[~keep].sum() == 0
    expected = law[keep] / law[keep].sum() * observed.sum()
    return stats.chi2.sf(((observed[keep] - expected) ** 2 / expected).sum(), keep.sum() - 1)


def test_a_million_shots_of_every_sampler_follow_the_exact_law():
    """All 16 outcomes, for Stim's detector sampler too, so sdim and Stim are held to one law."""
    stim = pytest.importorskip("stim")
    shots = 1_000_000
    c = from_stim(BELL)
    dem = DetectorErrorModel.from_circuit(c)
    law = dem_law(dem).transpose().ravel()     # detector 0 in the lowest bit, as _counts has it
    np.random.seed(3)
    random.seed(3)
    samples = {
        "stim": stim.Circuit(BELL).compile_detector_sampler(seed=3).sample(shots),
        "frame": Program(c).sample_detectors(shots)[0],
        "dem": dem.sample(shots, seed=3)[0],
        "fast": dem.sample(shots, seed=3, fast=True)[0],
    }
    for name, rows in samples.items():
        assert _chi_square(_counts(rows), law) > 1e-4, name


def test_the_record_is_the_herald():
    c = from_stim("R 0\nHERALDED_PAULI_CHANNEL_1(0, 1, 0, 0) 0\nM 0\nHERALDED_ERASE(0) 0\nHERALDED_ERASE(1) 0\nM 0\n")
    random.seed(1)
    np.random.seed(1)
    # sample_measurements has a column for every RESET too.
    kinds = [op.name for op in c.operations if op.name in ("M", "RESET")]
    records = Program(c).sample_measurements(4000)[:, [k for k, name in enumerate(kinds) if name == "M"]]
    assert (records[:, 0] == 1).all() and (records[:, 1] == 1).all()
    assert (records[:, 2] == 0).all() and (records[:, 3] == 1).all()
    assert abs(records[:, 4].mean() - 0.5) < 0.05


def test_first_order_lines_are_stims_model():
    """Stim takes the cases of a herald as independent, which is what the first-order lines do."""
    stim = pytest.importorskip("stim")
    for seed in range(40):
        text = _random_text(random.Random(seed)).replace("X_ERROR(0.1)", "TICK #")
        theirs = {}
        for e in stim.Circuit(text).detector_error_model(approximate_disjoint_errors=True):
            if e.type == "error":
                theirs[frozenset(t.val for t in e.targets_copy())] = e.args_copy()[0]
        lines = DetectorErrorModel.from_circuit(from_stim(text)).to_lines(approximate=True)
        ours = {frozenset(m.generators[0]): m.probability / 2 for m in lines.mechanisms}
        assert ours == pytest.approx(theirs, rel=1e-9), seed


def test_text_of_heralds_alone_comes_back_the_same():
    text = "R 0\nHERALDED_ERASE(0.1) 0\nHERALDED_PAULI_CHANNEL_1(0.1, 0.2, 0.0, 0.05) 1\nM 0\nDETECTOR rec[-3]\n"
    assert to_stim(from_stim(text)) == text


def test_text_both_ways():
    stim = pytest.importorskip("stim")
    for seed in range(20):
        text = _random_text(random.Random(seed))
        c = from_stim(text)
        out = to_stim(c)
        assert out.count("HERALDED") == text.count("HERALDED") and "PAULI_CHANNEL_2" not in out
        # The ancilla that MPP uses is a qubit of the text, so reading it again adds a new one.
        again = DetectorErrorModel.from_circuit(from_stim(out))
        assert [(m.probability, m.generators, m.table) for m in again.mechanisms] == \
            [(m.probability, m.generators, m.table) for m in DetectorErrorModel.from_circuit(c).mechanisms]
        assert stim.Circuit(out).num_measurements == stim.Circuit(text).num_measurements
        with _backend._without_native():
            assert to_stim(c) == out


@pytest.mark.parametrize("after", ["H 1", "CX 0 1", "M 1", "MPP X0*Z1"])
def test_an_ancilla_that_is_used_again_keeps_the_gates(after):
    """The herald's ancilla holds the record's value, which HERALDED_ERASE would not leave on it."""
    c = from_stim("HERALDED_ERASE(0.2) 0\n")
    if after == "H 1":
        c.add_gate("H", 1)
    elif after == "CX 0 1":
        c.add_gate("CNOT", 0, 1)
    elif after == "M 1":
        c.add_gate("M", 1)
    else:
        c.add_gate("SPP", pauli="X0*Z1")
    assert to_stim(c).startswith("R 1\nPAULI_CHANNEL_2(0.0, 0.0, 0.0, 0.05, 0.05, 0.05, 0.05, 0.0")
    c.add_gate("RESET", 1)
    assert "HERALDED" not in to_stim(c)


def test_only_the_ancilla_of_from_stim_is_written_as_a_herald():
    c = from_stim("HERALDED_ERASE(0.2) 0\n")
    assert c._ancilla == 1 and _python("HERALDED_ERASE(0.2) 0\n")._ancilla == 1
    assert pickle.loads(pickle.dumps(c))._ancilla == 1 and "HERALDED" in to_stim(pickle.loads(pickle.dumps(c)))
    by_hand = Circuit(2, 2)
    by_hand.operations = list(c.operations)
    assert "HERALDED" not in to_stim(by_hand) and "PAULI_CHANNEL_2" in to_stim(by_hand)
    assert "_ancilla" not in from_stim("M 0\n").__dict__ and "_ancilla" not in _python("M 0\n").__dict__


@pytest.mark.parametrize("text, words", [
    ("HERALDED_ERASE 0", "takes 1 probability, not 0"),
    ("HERALDED_ERASE(0.1, 0.1) 0", "takes 1 probability, not 2"),
    ("HERALDED_ERASE(1.5) 0", r"must lie in \[0, 1\]"),
    ("HERALDED_PAULI_CHANNEL_1(0.1) 0", "takes 4 probabilities, not 1"),
    ("HERALDED_PAULI_CHANNEL_1(0.5, 0.5, 0.5, 0) 0", "sum to 1.5"),
    ("HERALDED_ERASE(0.1) !0", "expected a qubit index"),
    ("HERALDED_ERASE(0.1) rec[-1]", "expected a qubit index"),
])
def test_malformed_text_is_refused_with_its_line(text, words):
    with pytest.raises(ValueError, match="line 2: .*" + words):
        from_stim("H 0\n" + text + "\n")


@pytest.mark.parametrize("line", ["HERALDED_PAULI_CHANNEL_1(0.1, 0.2, 0.3, 0.4) 0", "HERALDED_PAULI_CHANNEL_1(0.4, 0.3, 0.2, 0.1) 0",
                                  "HERALDED_ERASE(1) 0", "PAULI_CHANNEL_1(0.1, 0.2, 0.7) 0", "PAULI_CHANNEL_1(0.6, 0.3, 0.1) 0",
                                  "PAULI_CHANNEL_2(" + ", ".join(["0.0666666666666666666"] * 14) + ", 0.06666666666666672) 0 1"])
def test_probabilities_that_add_up_to_one_with_a_rounding(line):
    c = from_stim(line + "\nM 0\n")
    table = next(op.params["pauli_probs"] for op in c.operations if op.name in ("N1", "N2"))
    assert 1 - 1e-15 < math.fsum(table.values()) <= 1
    with pytest.raises(ValueError, match="line 1: .* sum to"):
        from_stim("HERALDED_PAULI_CHANNEL_1(0.1, 0.2, 0.3, 0.400001) 0\n")


def test_taking_the_rounding_at_once_changes_no_table():
    """The tables are the ones of single steps, and a sum far above 1 for a rounding takes few steps."""
    from fractions import Fraction

    from sdim.stim_io import _take_rounding

    def slowly(table):
        while sum(map(Fraction, table.values())) > 1:
            big = max(table, key=table.get)
            table[big] = math.nextafter(table[big], 0.0)

    rng, seen = random.Random(3), 0
    for _ in range(4000):
        size, parts = rng.choice([3, 4, 15]), 10 ** rng.randint(1, 6)
        cuts = sorted(rng.randint(0, parts) for _ in range(size - 1))
        table = {k: (b - a) / parts for k, (a, b) in enumerate(zip([0, *cuts], [*cuts, parts]))}
        seen += sum(map(Fraction, table.values())) > 1
        want = dict(table)
        slowly(want)
        _take_rounding(table)
        assert table == want
    assert seen > 500
    table = {k: 1 / 15 + 6e-14 for k in range(15)}
    start = time.perf_counter()
    _take_rounding(table)
    assert time.perf_counter() - start < 0.1
    assert 1 - 1e-15 < sum(map(Fraction, table.values())) <= 1


def test_heralds_read_natively_are_those_of_the_python_reader():
    """The same circuit, mark and Stim text from both readers, alone, repeated and joined."""
    texts = ["HERALDED_ERASE(0.1) 0 1\nM 0\n", "H 0\nREPEAT 3 {\nHERALDED_PAULI_CHANNEL_1(0.1, 0, 0.2, 0) 1\nM(0.2) 0\n}\n",
             "MPP X0*Z2\nHERALDED_ERASE(0) 1\nHERALDED_ERASE(1) 0\n", "M 0 1 2 3\n"]

    def seen(circuit):
        return (str(circuit), circuit.num_qudits, getattr(circuit, "_ancilla", None),
                getattr(circuit, "_ancilla_uses", (None,))[0], to_stim(circuit))

    def made():
        read = [from_stim(text) for text in texts]
        return [seen(c) for c in (*read, *(c * 3 for c in read), *(a + b for a in read for b in read))]
    if _backend._native() is not None:
        assert all(_from_stim_native(text, 2) is not None for text in texts)
    first = made()
    with _backend._without_native():
        assert made() == first
    assert first[0][-1].startswith("HERALDED_ERASE(0.1) 0\n") and all("HERALDED" in s[-1] for s in first[:3])
