"""E and ELSE_CORRELATED_ERROR on more than two qubits: the alternatives stay disjoint, with Stim's exact law."""
import itertools
import random

import numpy as np
import pytest

from sdim import Program
from sdim._chains import _anticommute, _generators, _qubits_needed, on_two_qubits
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim, to_stim
from tests._law import dem_law

LETTERS = {"X": (1, 0), "Y": (1, 1), "Z": (0, 1)}


def _chain(rng, n, length):
    """(the lines, [(probability, {qubit: letter})])."""
    lines, cases = [], []
    for k in range(length):
        qubits = rng.sample(range(n), rng.randint(1, n))
        pauli = {q: rng.choice("XYZ") for q in qubits}
        p = rng.choice([0.0, 0.1, 0.25, 0.4, 1.0]) if rng.random() < 0.3 else rng.randint(1, 60) / 100
        lines.append(f"{'ELSE_CORRELATED_ERROR' if k else 'E'}({p}) " + " ".join(f"{a}{q}" for q, a in pauli.items()))
        cases.append((p, pauli))
    return lines, cases


def _circuits(n, lines):
    """Texts whose detectors together show each Pauli: Bell pairs of every qubit with a partner, read in ZZ and XX."""
    pairs = " ".join(f"{q} {q + n}" for q in range(n))
    everyone = " ".join(map(str, range(n)))
    out = [f"R {' '.join(map(str, range(2 * n)))}", f"H {everyone}", f"CX {pairs}", *lines,
           f"CX {pairs}", f"H {everyone}", f"M {' '.join(map(str, range(2 * n)))}"]
    return "\n".join(out + [f"DETECTOR rec[-{k}]" for k in range(2 * n, 0, -1)]) + "\n"


def _law(n, cases):
    """The chain by its definition: a pattern of Z parts (then X parts) to its probability."""
    law, left = {}, 1.0
    for p, pauli in cases:
        parts = [LETTERS.get(pauli.get(q), (0, 0)) for q in range(n)]
        key = tuple(z for _, z in parts) + tuple(x for x, _ in parts)
        law[key] = law.get(key, 0.0) + left * p
        left *= 1 - p
    none = (0,) * (2 * n)
    law[none] = law.get(none, 0.0) + left
    out = np.zeros((2,) * (2 * n))
    for key, p in law.items():
        out[key] = p
    return out


def test_the_law_of_random_chains():
    read = refused = 0
    for seed in range(500):
        rng = random.Random(seed)
        n = rng.choice([3, 3, 4])
        lines, cases = _chain(rng, n, rng.randint(2, 5))
        try:
            c = from_stim(_circuits(n, lines))
        except ValueError as error:
            assert "at most 4 independent" in str(error) and "line 4" in str(error)
            refused += 1
            continue
        read += 1
        law = np.asarray(dem_law(DetectorErrorModel.from_circuit(c))).reshape((2,) * (2 * n))
        np.testing.assert_allclose(law, _law(n, cases), atol=1e-12, err_msg=str(lines))
    assert read > 350 and refused > 5


def test_the_same_law_from_stim_and_from_every_sampler():
    stim = pytest.importorskip("stim")
    lines = ["E(0.2) X0 Y1 Z2", "ELSE_CORRELATED_ERROR(0.3) Z0 X3", "ELSE_CORRELATED_ERROR(0.5) Y1 Y2 X3"]
    text = _circuits(4, lines)
    c, shots = from_stim(text), 200_000
    weights = 1 << np.arange(8)
    law = _law(4, [(0.2, {0: "X", 1: "Y", 2: "Z"}), (0.3, {0: "Z", 3: "X"}), (0.5, {1: "Y", 2: "Y", 3: "X"})])
    law = np.array([law[tuple(k >> i & 1 for i in range(8))] for k in range(256)])
    np.random.seed(5)
    random.seed(5)
    for rows in (stim.Circuit(text).compile_detector_sampler(seed=5).sample(shots), Program(c).sample_detectors(shots)[0],
                 Program(c).sample_detectors(shots, method="dem")[0]):
        counts = np.bincount(rows.astype(np.int64) @ weights, minlength=256)
        assert not counts[law == 0].any()
        assert (abs(counts - shots * law) <= 5 * np.sqrt(shots * law * (1 - law)) + 1e-9).all()


def test_without_noise_the_gates_are_the_identity():
    """The Clifford gates around the N2 undo each other, on a random state and with the ancilla in use."""
    for seed in range(60):
        rng = random.Random(seed)
        lines, _ = _chain(rng, 4, 3)
        prepare = [rng.choice([f"H {q}", f"S {q}", f"H {q}\nS {q}", f"CX {q} {(q + 1) % 4}"]) for q in range(4) for _ in "ab"]
        back = "\n".join(str(x) for x in reversed("\n".join(prepare).split("\n")))
        text = "MPAD 1\n" + "\n".join(prepare + lines) + "\n" + back.replace("S ", "S_DAG ") + "\nM 0 1 2 3\n"
        c = from_stim(text)
        c.operations = [op for op in c.operations if op.name not in ("N1", "N2")]
        assert Program(c).sample_measurements(3, method="tableau")[:, -4:].tolist() == [[0] * 4] * 3


def test_which_chains_fit():
    ancilla = "a"
    pauli = lambda word: {q: LETTERS[a] for q, a in enumerate(word) if a != "I"}    # noqa: E731
    for words, fits in ((["XII", "IXI", "IIX"], True), (["XIIII", "IXIII", "IIXII", "IIIXI"], False),
                        (["XIII", "ZIII", "IIXI", "IIIX"], True), (["XXX", "YYY", "ZZZ"], True),
                        (["XIIII", "IXIII", "IIXII", "IIIXI", "IIIIX"], False),
                        (["XIII", "ZIII", "IXII", "IZII", "IIXI"], False),
                        (["XXII", "IXXI", "XIXI", "IIXX", "XIIX"], True)):
        assert (on_two_qubits([pauli(w) for w in words], ancilla) is not None) == fits, words
    # Every set of two or three Paulis fits.
    for words in itertools.combinations(("XXX", "ZZI", "IYX", "YII", "ZXY", "XII", "IXI", "IIX", "ZII", "IIZ"), 3):
        gates, targets, images, _ = on_two_qubits([pauli(w) for w in words], ancilla)
        assert len(targets) <= 2 and all(set(i) <= set(targets) for i in images)
        assert _qubits_needed(_generators(images)[0]) <= 2
        # Clifford gates keep who anticommutes with whom, but for the ancilla's part.
        if not any(ancilla in g for g in gates):
            assert [_anticommute(a, b) for a in images for b in images] == [
                _anticommute(pauli(a), pauli(b)) for a in words for b in words]


def test_text_goes_out_and_comes_back():
    text = "E(0.2) X0 X1 X2\nELSE_CORRELATED_ERROR(0.3) Z0 Z1 Z2\nM 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n"
    c = from_stim(text)
    np.testing.assert_allclose(dem_law(DetectorErrorModel.from_circuit(from_stim(to_stim(c)))),
                               dem_law(DetectorErrorModel.from_circuit(c)), atol=1e-12)


@pytest.mark.parametrize("lines, cases", [
    (["E(0.1) X0", "ELSE_CORRELATED_ERROR(0.2)", "ELSE_CORRELATED_ERROR(0.2) Z1 Z2"],
     [(0.1, {0: "X"}), (0.2, {}), (0.2, {1: "Z", 2: "Z"})]),
    (["E(0.1) X0 X0", "ELSE_CORRELATED_ERROR(0.2) X0", "ELSE_CORRELATED_ERROR(0.3) Z1 Z2"],
     [(0.1, {}), (0.2, {0: "X"}), (0.3, {1: "Z", 2: "Z"})]),
    (["E(0.1) X0", "ELSE_CORRELATED_ERROR(1) Y1 Y1", "ELSE_CORRELATED_ERROR(0.3) Z1 Z2"],
     [(0.1, {0: "X"}), (1, {}), (0.3, {1: "Z", 2: "Z"})]),
])
def test_a_line_without_a_pauli_takes_its_probability(lines, cases):
    law = dem_law(DetectorErrorModel.from_circuit(from_stim(_circuits(3, lines))))
    np.testing.assert_allclose(np.asarray(law).reshape((2,) * 6), _law(3, cases), atol=1e-12)


@pytest.mark.parametrize("lines", [
    ["E(0.1) !X0"], ["E(0.1) !X0 Y1 !Z2"], ["E(0.1) !X0*!Z1"], ["E(0.1) X0", "ELSE_CORRELATED_ERROR(0.2) !Z0 Y1"],
    ["E(0.1) X0", "ELSE_CORRELATED_ERROR(0.2) !Z1 !Z2"], ["E(0.1) !X0 X0"],
])
def test_an_inverted_target_is_the_same_error(lines):
    text = _circuits(3, lines)
    plain = text.replace("!", "")
    assert from_stim(text).operations == from_stim(plain).operations
    stim = pytest.importorskip("stim")
    one, other = (stim.Circuit(t).detector_error_model(approximate_disjoint_errors=True) for t in (text, plain))
    assert one == other
