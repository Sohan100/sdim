"""
Error models of circuits with detectors that are random without noise (`sdim.dem._dem_with_gauges`).

The exact laws come from the statevector oracle, which knows neither the frame rules nor `sdim.dem`,
and at q = 2 the models are compared with Stim's `allow_gauge_detectors=True`.
"""
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import dem as dem_module
from sdim.dem import DetectorErrorModel, _dem_with_gauges
from sdim.stim_io import from_stim
from tests._law import chi_square_test, dem_law
from tests._statevector import detector_law

LARGE = (7, 65537, 2147483629)


def _random_circuit(q: int, rng: random.Random, n: int = 2, gates: int = 10, detectors: int = 3) -> Circuit:
    """A random noisy circuit whose detectors read random combinations of its records."""
    c = Circuit(n, q)
    for _ in range(gates):
        a, b = rng.sample(range(n), 2)
        name = rng.choice(["H", "H_INV", "P", "CNOT", "CZ", "M", "M_X", "RESET"])
        c.add_gate(name, a, b) if name in ("CNOT", "CZ") else c.add_gate(name, a)
    noisy = Circuit(n, q)
    places = set(rng.sample(range(gates), 2))
    for i, op in enumerate(c.operations):
        noisy.add_gate(op.name, op.qudit_index, op.target_index) if op.target_index is not None \
            else noisy.add_gate(op.name, op.qudit_index)
        if i in places:
            if rng.random() < 0.5:
                noisy.add_gate("N1", rng.randrange(n), noise_channel=rng.choice("dfp"), prob=0.2)
            else:
                noisy.add_gate("N1", rng.randrange(n), pauli_probs={"X": 0.1, "XZ": 0.15})
    noisy.add_gate("M_X", 0)
    noisy.add_gate("M", list(range(n)))
    records = sum(op.name in ("M", "M_X") for op in noisy.operations)
    for _ in range(detectors):
        picked = rng.sample(range(records), 2)
        noisy.add_gate("DETECTOR", expr=" + ".join(f"{rng.randrange(1, q)}*rec[{k}]" for k in picked))
    return noisy


@pytest.mark.parametrize("q, count", [(2, 40), (3, 30), (5, 8)])
def test_law_is_the_oracles(q, count):
    gauges = 0
    for seed in range(count):
        c = _random_circuit(q, random.Random(seed), gates=10 if q < 5 else 5)
        dem = _dem_with_gauges(c)
        gauges += sum(m.source == "gauge" for m in dem.mechanisms)
        np.testing.assert_allclose(dem_law(dem), detector_law(c, max_branches=2_000_000), atol=1e-9, err_msg=f"q={q} seed={seed}")
        assert np.allclose(dem_law(_dem_with_gauges(c, merge=False)), dem_law(dem), atol=1e-12)
    assert gauges > count // 2


@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
def test_gauges_are_reduced_and_both_sweeps_agree(q, monkeypatch):
    for seed in range(10):
        c = _random_circuit(q, random.Random(seed), n=4, gates=40, detectors=8)
        dem = _dem_with_gauges(c, merge=False)
        rows = [m.generators[0] for m in dem.mechanisms if m.source == "gauge"]
        assert rows and dem.mechanisms[:len(rows)] == [m for m in dem.mechanisms if m.source == "gauge"]
        pivots = [max(row) for row in rows]
        assert pivots == sorted(set(pivots)) and all(row[p] == 1 for row, p in zip(rows, pivots))
        for m in dem.mechanisms:
            for g in m.generators:
                assert all(0 < v < q for v in g.values())
                assert len(set(g) & set(pivots)) == (m.source == "gauge")
        monkeypatch.setattr(dem_module, "_BACKWARD", False)
        assert str(_dem_with_gauges(c, merge=False)) == str(dem)
        monkeypatch.undo()


@pytest.mark.parametrize("q", (2, 3, 5) + LARGE)
def test_sampled_detectors(q):
    """D0 is uniform, D1 = 2 D0, D2 sees only the flip."""
    c = Circuit(1, q)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=0.25)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="2*rec[0]" if q > 2 else "rec[0]")
    c.add_gate("DETECTOR", expr="rec[1] - rec[0]")
    dem = _dem_with_gauges(c)
    np.random.seed(5)
    for det, _ in (dem.sample(20_000, seed=3), dem.compile_sampler(seed=4).sample(20_000),
                   Program(c).sample_detectors(20_000)):
        det = np.asarray(det)
        assert (det[:, 1] == det[:, 0] * (2 if q > 2 else 1) % q).all()
        assert abs((det[:, 2] != 0).mean() - 0.25) < 5 * (0.25 * 0.75 / 20_000) ** 0.5
        # The mean of a uniform value on 0 .. q - 1.
        assert abs(det[:, 0].mean() - (q - 1) / 2) < 5 * ((q * q - 1) / 12 / 20_000) ** 0.5
    if q <= 5:
        det, obs = dem.sample(200_000, seed=9)
        assert chi_square_test(det, obs, detector_law(c)).passed


def test_text_and_lines(tmp_path):
    c = _random_circuit(3, random.Random(4), n=3, gates=20)
    dem = _dem_with_gauges(c)
    assert "ERROR(1.0)" in str(dem) or "ERROR(1)" in str(dem)
    dem.write_to_file(tmp_path / "m.dem")
    again = DetectorErrorModel.read_from_file(tmp_path / "m.dem")
    assert str(again) == str(dem)


def test_without_random_detectors_it_is_from_circuit():
    c = from_stim("R 0 1\nX_ERROR(0.1) 0\nDEPOLARIZE2(0.1) 0 1\nPAULI_CHANNEL_1(0.1, 0, 0.1) 0\nCX 0 1\nM 1 0\n"
                  "DETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    for merge in (True, False):
        assert str(_dem_with_gauges(c, merge)) == str(DetectorErrorModel.from_circuit(c, merge))


def test_no_noise_and_no_detectors():
    c = from_stim("H 0\nM 0\nDETECTOR rec[-1]\n")
    dem = _dem_with_gauges(c)
    assert [(m.probability, m.generators) for m in dem.mechanisms] == [(1.0, [{0: 1}])]
    assert _dem_with_gauges(from_stim("H 0\nM 0\n")).mechanisms == []


def test_refusals():
    with pytest.raises(ValueError, match="not deterministic without noise.*: L0$"):
        _dem_with_gauges(from_stim("H 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"))
    c = from_stim("H 0\nM 0\nDETECTOR rec[-1]\n")
    with pytest.raises(ValueError, match="not deterministic without noise.*: D0$"):
        DetectorErrorModel.from_circuit(c)
    composite = Circuit(1, 4)
    composite.add_gate("M", 0)
    composite.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(ValueError, match="prime dimension"):
        _dem_with_gauges(composite)


# --------------------------------------------------------------------------
# q = 2 against Stim


def _random_stim_text(rng: random.Random, n: int = 4, layers: int = 18) -> str:
    lines, records = [], 0
    for _ in range(layers):
        a, b, e = rng.sample(range(n), 3)
        kind = rng.randrange(9)
        if kind < 3:
            lines.append(rng.choice([f"H {a}", f"S {a}", f"CX {a} {b}", f"CZ {a} {b}", f"SQRT_XX {a} {b}"]))
        elif kind < 5:
            lines.append(rng.choice([f"X_ERROR(0.01) {a}", f"Z_ERROR(0.02) {a}", f"DEPOLARIZE1(0.03) {a}",
                                     f"DEPOLARIZE2(0.04) {a} {b}", f"Y_ERROR(0.015) {a}"]))
        elif kind == 5:
            lines.append(rng.choice([f"R {a}", f"RX {a}"]))
        else:
            word = rng.choice([f"M {a}", f"MX {a}", f"MR {a}", f"MPP X{a}*X{b} Z{a}*Z{b}", f"MPP Y{a}*Z{b}*X{e}",
                               f"M(0.05) {a}"])
            lines.append(word)
            records += 2 if word.count("*") == 2 and "Y" not in word else 1
            if rng.random() < 0.8:
                picked = rng.sample(range(1, records + 1), min(records, rng.randrange(1, 4)))
                lines.append("DETECTOR " + " ".join(f"rec[-{k}]" for k in picked))
    if records:
        lines.append(f"OBSERVABLE_INCLUDE(0) rec[-{rng.randrange(1, records + 1)}]")
    return "\n".join(lines) + "\n"


def _modulo_gauges(flips: list, gauges: list) -> tuple:
    """Flips [(probability, set of targets)] with the gauges' span divided out, and a basis of it."""
    basis = {}
    for g in gauges:
        g = set(g)
        for p in sorted(basis, reverse=True):
            if p in g:
                g ^= basis[p]
        if g:
            basis[max(g)] = g
    for p in sorted(basis):
        for o in basis:
            if o != p and p in basis[o]:
                basis[o] = basis[o] ^ basis[p]
    out = {}
    for probability, targets in flips:
        targets = set(targets)
        for p in sorted(basis, reverse=True):
            if p in targets:
                targets ^= basis[p]
        if targets:
            key = frozenset(targets)
            before = out.get(key, 0.0)
            out[key] = before * (1 - probability) + (1 - before) * probability
    return out, {frozenset(g) for g in basis.values()}


def test_equals_stims_model():
    stim = pytest.importorskip("stim")
    compared = random_observables = with_gauges = 0
    for seed in range(400):
        text = _random_stim_text(random.Random(seed))
        circuit = from_stim(text)
        try:
            theirs = stim.Circuit(text).detector_error_model(allow_gauge_detectors=True)
        except ValueError as error:
            assert "non-deterministic observables" in str(error)
            with pytest.raises(ValueError, match="not deterministic without noise.*: L0"):
                _dem_with_gauges(circuit)
            random_observables += 1
            continue
        dem = _dem_with_gauges(circuit)
        nd = dem.num_detectors
        ours = [(m.probability / 2, m.generators[0]) for m in dem.to_lines().mechanisms]
        flips, gauges = _modulo_gauges([f for f in ours if f[0] < 0.5], [g for p, g in ours if p == 0.5])
        errors = [(e.args_copy()[0], [t.val + (0 if t.is_relative_detector_id() else nd) for t in e.targets_copy()])
                  for e in theirs.flattened() if e.type == "error"]
        their_flips, their_gauges = _modulo_gauges([f for f in errors if f[0] < 0.5],
                                                   [g for p, g in errors if p == 0.5])
        assert gauges == their_gauges, seed
        assert flips.keys() == their_flips.keys(), seed
        for key, p in flips.items():
            assert p == pytest.approx(their_flips[key], rel=1e-9), (seed, key)
        compared += 1
        with_gauges += bool(gauges)
    assert compared > 80 and with_gauges > 60 and random_observables > 20
