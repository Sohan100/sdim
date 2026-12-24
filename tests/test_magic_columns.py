"""
`PAULI_EXPECTATION` declarations: the annotation, its text forms and its columns in the line models
(`sdim._magic_columns`, section 24.6 of sdim/tableau/MAGIC.md).

The columns are checked against the state vector (declarations with a fixed value), against the Pauli that
each fault leaves at the end (random ones), and against xtim, with stored texts and a live run.
"""
from __future__ import annotations

import cmath
import itertools
import json
import math
import os
import re
import subprocess
import textwrap
import warnings

import numpy as np
import pytest

from sdim import Circuit
from sdim.circuit_io import read_circuit, write_circuit
from sdim.magic import (DemWarning, MagicCircuitError, detector_error_model_text, detector_error_model_with_reject,
                        erasure_lines, expectation_model, pattern_lines)
from sdim.stim_io import from_stim, to_stim

from . import _statevector as sv

# What xtim 4.4.0 writes, and the declarations it leaves out.
XTIM = {
    "R 0\nX_ERROR(0.1) 0\nPAULI_EXPECTATION(3) Z0\n": ("error(0.10000000000000001) L0\n", []),
    "R 0\nPAULI_EXPECTATION(0) Z0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n": ("error(0.10000000000000001) D0 L0\n", []),
    "H 0\nX_ERROR(0.1) 0\nPAULI_EXPECTATION(0) Z0\nPAULI_EXPECTATION(1) X0\n":
        ("error(0.10000000000000001) L0\nlogical_observable L1\n", []),
    "MX 0 1\nZ_ERROR(0.1) 0\nPAULI_EXPECTATION(0) X0*X1 rec[-1] rec[-2]\n": ("error(0.10000000000000001) L0\n", []),
    "MY 0\nZ_ERROR(0.1) 0\nPAULI_EXPECTATION(0) Y0 rec[-1]\nPAULI_EXPECTATION(1) X0\n": ("error(0.10000000000000001) L0 L1\n", []),
    "H 0\nX_ERROR(0.1) 0\nT 0\nPAULI_EXPECTATION(0) Z0\n": ("error(0.10000000000000001) L0\n", []),
    "MX 0\nMX 0\nZ_ERROR(0.1) 0\nPAULI_EXPECTATION(0) X0\nPAULI_EXPECTATION(1) X0 rec[-1]\n":
        ("error(0.10000000000000001) L1\n", [0]),
    "H 0\nCX 0 1\nM 1\nX_ERROR(0.1) 0\nPAULI_EXPECTATION(0) Z0\nPAULI_EXPECTATION(1) X0\n": ("logical_observable L1\n", [0]),
    "R 0 1\nX_ERROR(0.1) 0\nX_ERROR(0.2) 1\nPAULI_EXPECTATION(1) Z0\nPAULI_EXPECTATION(0) Z1\n":
        ("error(0.10000000000000001) L0\nerror(0.20000000000000001) L1\n", []),
}


@pytest.mark.parametrize("text", XTIM)
def test_xtims_text(text):
    c = from_stim(text)
    expected, dropped = XTIM[text]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert detector_error_model_text(c) == expected
    assert [w.category for w in caught] == [DemWarning] * bool(dropped)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        form = detector_error_model_with_reject(c)
    assert [i for i, _ in form.dropped_expectation_columns] == dropped
    assert form.lines.dropped_expectation_columns == form.dropped_expectation_columns
    assert form.lines.expectation_columns == list(range(text.count("PAULI_EXPECTATION")))
    # Without the columns the model is that of the circuit without the declarations.
    plain = from_stim("".join(line + "\n" for line in text.splitlines() if not line.startswith("PAULI")))
    assert detector_error_model_text(c, include_expectations=False) == detector_error_model_text(plain)


def test_the_warning_names_the_frame():
    c = from_stim("MX 0\nMX 0\nM 1\nPAULI_EXPECTATION(4) X0\nM 1\n")
    with pytest.warns(DemWarning, match=r"PAULI_EXPECTATION 4.*With the frame rec\[-3\]"):
        pattern_lines(c)
    # The frame that it names makes the column.
    c = from_stim("MX 0\nMX 0\nM 1\nPAULI_EXPECTATION(4) X0 rec[-3]\nM 1\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pattern_lines(c).dropped_expectation_columns == []
    c = Circuit(2, 5)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", 1)
    c.add_gate("PAULI_EXPECTATION", index=0, pauli="Z0^2")
    with pytest.warns(DemWarning, match=r"With the frame 3\*rec\[-1\]"):
        erasure_lines(c)


@pytest.mark.parametrize("d", (2, 3, 7))
def test_a_rotated_declaration_has_the_phase_of_each_fault(d):
    """X on T|+> has the size d^(-1/2), and a Z^b fault after the T gate multiplies it by a power of w."""
    c = Circuit(1, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.1)
    c.add_gate("PAULI_EXPECTATION", index=2, pauli="X0")
    form = pattern_lines(c)
    assert form.expectation_columns == [0] and not form.records
    # Every Z^b with b != 0 multiplies E, so the lines keep it with the probability of a fault without a Z part.
    kept = np.prod([1 - p for k, p in enumerate(form.line_probability) if form.line(k).get(0)])
    assert abs(kept - (1 - 0.1 * d ** 2 / (d ** 2 - 1))) < 1e-9
    assert pattern_lines(c, include_expectations=False).num_observables == 0


def test_an_expectation_that_a_fault_brings_to_life_is_refused():
    """X is 0 on T T|+> and 1 when an X between the gates turns the first one around."""
    c = Circuit(1, 2)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.1, noise_channel="f")
    c.add_gate("T", 0)
    c.add_gate("PAULI_EXPECTATION", index=2, pauli="X0")
    with pytest.raises(MagicCircuitError, match=r"PAULI_EXPECTATION 2 \(X0\).* 0 without noise and has the size 1 after faults of N1") as info:
        pattern_lines(c)
    assert info.value.code == "ROTATED_EXPECTATION"
    assert pattern_lines(c, include_expectations=False).num_observables == 0


def _random(d, seed, declarations=True):
    rng = np.random.default_rng([d, seed])
    n = 2
    c = Circuit(n, d)
    for q in range(n):
        if rng.random() < 0.5:
            c.add_gate("H", q)
    records = 0
    for _ in range(int(rng.integers(3, 7))):
        k, q = rng.random(), int(rng.integers(n))
        if k < 0.35:
            c.add_gate(str(rng.choice(["H", "P", "H_INV"])), q)
        elif k < 0.55:
            c.add_gate(str(rng.choice(["CNOT", "CZ"])), q, 1 - q)
        elif k < 0.8:
            c.add_gate("T", q)
            c.add_gate("N1", q, prob=2e-4, noise_channel=str(rng.choice(["d", "f", "p"])))
            c.add_gate("T_INV", q)
        elif records < 2:
            c.add_gate(str(rng.choice(["M", "M_X"])), q)
            records += 1
    c.add_gate("N1", int(rng.integers(n)), prob=1e-4)
    return c, records, rng


@pytest.mark.parametrize("d", (2, 3, 5))
def test_fixed_declarations_match_the_state_vector(d):
    """E w^(y + frame) under the whole noise is its noiseless value times prod over the lines of 1 - pi [J.v != 0].

    The lines of one channel are independent and its Paulis exclude each other, so the two agree up to p^2."""
    w = cmath.exp(2j * math.pi / d)
    checked = rotated = 0
    for seed in range(60 if d < 5 else 120):
        c, records, rng = _random(d, seed)
        paulis = ["*".join(f"{p}{q}" for p, q in zip(ps, range(2)) if p != "I")
                  for ps in itertools.product("IXYZ", repeat=2) if set(ps) != {"I"}]
        frames = [" + ".join(f"{k}*rec[{i}]" for i, k in enumerate(f)) for f in itertools.product(range(d), repeat=records)]
        every = [(p, f) for p in paulis for f in frames]
        if d == 5 and sum(op.name == "N1" for op in c.operations) > 2:
            continue            # too many branches for the state vector
        try:
            em = expectation_model(c, every)
        except MagicCircuitError as error:
            assert error.code == "FAULT_BETWEEN_MERGED_GATES"
            continue
        fixed = [every[k] for k, cl in enumerate(em.classes) if cl == "deterministic"][:4]
        if not fixed:
            continue
        bare = c.copy()
        for i, (p, f) in enumerate(fixed):
            c.add_gate("PAULI_EXPECTATION", index=i, pauli=p, **({"expr": f} if f else {}))
        try:
            form = pattern_lines(c, clifford_cutoff=None)
        except ValueError as error:
            assert "independent lines" in str(error) or "budget" in str(error)
            continue
        if d > 2 and any(rec.has_offset for rec in form.records):
            continue            # those lines hold the law to first order only
        rotated += bool(form.records)
        noisy, clean = list(sv.branches(bare)), list(sv.branches(bare, with_noise=False))
        for i, (p, f) in enumerate(fixed):
            operator = np.ones((1, 1))
            for q in range(2):
                operator = np.kron(operator, sv.weyl(d, *em.paulis[every.index((p, f))].get(q, (0, 0))))
            frame = eval(f"lambda rec: {f or 0}")
            truth = [sum(a * np.vdot(v.reshape(-1), operator @ v.reshape(-1)) * w ** (int(frame(rec)) % d)
                         for a, rec, v in leaves) for leaves in (noisy, clean)]
            predicted = 1.0
            for k in range(form.num_lines):
                if form.line(k).get(form.expectation_columns[i], 0) % d:
                    predicted *= 1 - form.line_probability[k]
            assert abs(truth[0] / truth[1] - predicted) < 1e-6, (seed, p, f)
            checked += predicted != 1
    assert checked > 30 and rotated > 2, (checked, rotated)


@pytest.mark.parametrize("d", (2, 3, 5))
def test_random_declarations_count_the_pauli_of_each_fault(d):
    """Without measurements a fault W(f) ends as U W(f) U^dagger, which multiplies P by a power of w."""
    seen = 0
    for seed in range(40):
        rng = np.random.default_rng([d, 7, seed])
        gates = [(str(rng.choice(["H", "P", "CNOT", "CZ"])), int(rng.integers(2))) for _ in range(6)]
        channel, wire = str(rng.choice(["f", "p"])), int(rng.integers(2))
        c = Circuit(2, d)
        c.add_gate("H", 0)
        c.add_gate("N1", wire, prob=0.1, noise_channel=channel)
        U = np.eye(d * d)
        for name, q in gates:
            two = name in ("CNOT", "CZ")
            c.add_gate(name, q, *([1 - q] if two else []))
            g = sv.gate_matrix(name, d)
            if two and q:
                swap = np.eye(d * d)[[d * (k % d) + k // d for k in range(d * d)]]
                g = swap @ g @ swap
            U = (g if two else np.kron(np.eye(d), g) if q else np.kron(g, np.eye(d))) @ U
        pauli = str(rng.choice(["X0", "Z1", "X0*Z1", "Y0", "X1*X0"]))
        kind = expectation_model(c, [pauli]).classes[0]
        c.add_gate("PAULI_EXPECTATION", index=0, pauli=pauli)
        table = expectation_model(c).paulis[0]
        P = np.kron(sv.weyl(d, *table.get(0, (0, 0))), sv.weyl(d, *table.get(1, (0, 0))))
        W = sv.weyl(d, *((1, 0) if channel == "f" else (0, 1)))
        W = U @ (np.kron(np.eye(d), W) if wire else np.kron(W, np.eye(d))) @ U.conj().T
        power = np.trace(W.conj().T @ P @ W @ P.conj().T) / d ** 2
        shift = round(cmath.phase(power) * d / (2 * math.pi)) % d
        form = pattern_lines(c)
        assert form.num_lines == (shift != 0), (seed, pauli)
        seen += kind == "gauge" and shift != 0
    assert seen >= 5


def test_forms_and_checks():
    c = Circuit(3, 5)
    c.add_gate("M", 0)
    c.add_gate("PAULI_EXPECTATION", index=3, pauli=" X0 * Z2^3", expr="rec[-1] + 2*rec[0]")
    c.add_gate("PAULI_EXPECTATION", index=1, pauli="Y1")
    assert [op.params for op in c.operations[1:]] == [
        {"index": 3, "pauli": "X0*Z2^3", "expr": "rec[-1] + 2*rec[0]"}, {"index": 1, "pauli": "Y1", "expr": ""}]
    for bad in ({"index": -1, "pauli": "X0"}, {"index": 0, "pauli": "X3"}, {"index": 0, "pauli": "X0^5"}, {"index": 0},
                {"index": 0, "pauli": "X0", "rec": 1}, {"index": 0, "pauli": "X0", "expr": 1}):
        with pytest.raises(ValueError):
            c.add_gate("PAULI_EXPECTATION", **bad)
    with pytest.raises(ValueError):
        c.add_gate("PAULI_EXPECTATION", 0, index=0, pauli="X0")
    c.add_gate("PAULI_EXPECTATION", index=1, pauli="Y1")
    with pytest.raises(ValueError, match="declared twice"):
        pattern_lines(c)


@pytest.mark.parametrize("native", (True, False))
def test_chp_and_stim_round_trip(tmp_path, monkeypatch, native):
    if not native:
        monkeypatch.setattr("sdim._backend._native", lambda *a, **k: None)
    c = Circuit(3, 3)
    c.add_gate("M", 0)
    c.add_gate("PAULI_EXPECTATION", index=3, pauli="X0*Z2^2", expr="rec[-1] + 2*rec[0]")
    c.add_gate("PAULI_EXPECTATION", index=0, pauli="Z1")
    path = write_circuit(c, "c.chp", directory=str(tmp_path))
    assert 'PAULI_EXPECTATION 3 X0*Z2^2 expr="rec[-1] + 2*rec[0]"\nPAULI_EXPECTATION 0 Z1\n' in open(path).read()
    assert read_circuit(path) == c
    text = "M 0\nM 1\nPAULI_EXPECTATION(7) X0*Y2 rec[-2] rec[-1]\nM 1\nPAULI_EXPECTATION(0) Z1\n"
    assert to_stim(from_stim(text)) == text


@pytest.mark.parametrize("line", ["PAULI_EXPECTATION X0", "PAULI_EXPECTATION(0)", "PAULI_EXPECTATION(0) !X0", "PAULI_EXPECTATION(0) X0*Z0",
                                  "PAULI_EXPECTATION(0) X0 X1", "PAULI_EXPECTATION(0) X0 rec[-3]", "PAULI_EXPECTATION(0.5) X0",
                                  "PAULI_EXPECTATION(0) X0\nPAULI_EXPECTATION(0) X0"])
def test_text_that_xtim_refuses(line):
    with pytest.raises(ValueError, match="line 2|line 3"):
        from_stim(f"M 0\n{line}\n")


@pytest.mark.parametrize("d", (2, 3))
def test_every_simulator_skips_the_annotation(d):
    from sdim.magic import compile_sampler
    from sdim.program import Program

    def circuit(declare, magic):
        c = Circuit(2, d)
        c.add_gate("H", 0)
        if magic:
            c.add_gate("T", 0)
        if declare:
            c.add_gate("PAULI_EXPECTATION", index=0, pauli="X0")
        c.add_gate("N1", 0, prob=0.2)
        if magic:
            c.add_gate("T_INV", 0)
        if not magic:
            c.operations.pop()
        c.add_gate("H_INV", 0)
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[0]")
        return c

    rows = [compile_sampler(circuit(k, True), seed=5).sample(2000)[0] for k in (0, 1)]
    np.testing.assert_array_equal(*rows)
    results = [Program(circuit(k, False)).simulate(shots=50) for k in (0, 1)]
    assert str(results[0]) == str(results[1])


def test_an_extended_xdem_file_has_no_columns():
    c = from_stim("RX 0\nT 0\nX_ERROR(0.1) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\nPAULI_EXPECTATION(0) Z0\n")
    with pytest.raises(ValueError, match="include_expectations=False"):
        detector_error_model_text(c, format="xdem")
    assert detector_error_model_text(c, format="xdem", include_expectations=False).startswith("xdem 1")


def _random_text(seed):
    rng = np.random.default_rng([11, seed])
    n = int(rng.integers(1, 4))
    lines, records = [f"H {q}" for q in range(n) if rng.random() < 0.5], 0

    def noise():
        lines.append(f"{rng.choice(['X_ERROR', 'Y_ERROR', 'Z_ERROR', 'DEPOLARIZE1'])}(0.0{rng.integers(1, 9)}) {rng.integers(n)}")

    for _ in range(int(rng.integers(2, 11))):
        k, q = rng.random(), int(rng.integers(n))
        if k < 0.3:
            lines.append(f"{rng.choice(['H', 'S', 'X'])} {q}")
        elif k < 0.5 and n > 1:
            lines.append(f"{rng.choice(['CX', 'CZ'])} {q} {(q + 1) % n}")
        elif k < 0.55:
            lines += [f"T {q}", f"T_DAG {q}"]
        elif k < 0.8:
            noise()
        else:
            gate = str(rng.choice(["M", "MX", "R"]))
            lines.append(f"{gate} {q}")
            records += gate != "R"
    noise()
    for k in rng.permutation(int(rng.integers(1, 4))).tolist():
        qubits = rng.permutation(n)[:int(rng.integers(1, 3))].tolist()
        frame = "".join(f" rec[-{i}]" for i in range(1, records + 1) if rng.random() < 0.25)
        lines.append(f"PAULI_EXPECTATION({k}) " + "*".join(f"{rng.choice(list('XYZ'))}{q}" for q in qubits) + frame)
    return "\n".join(lines) + "\n"


@pytest.mark.skipif(not os.environ.get("SDIM_XTIM_PYTHON"), reason="set SDIM_XTIM_PYTHON to a Python with xtim")
def test_live_columns_are_xtims():
    texts = [_random_text(seed) for seed in range(400)]
    script = textwrap.dedent("""
        import json, sys, warnings, xtim
        warnings.simplefilter("ignore")
        out = []
        for text in json.load(sys.stdin):
            c = xtim.Circuit(text)
            r = c.detector_error_model_with_reject()
            out.append([c.detector_error_model_text(), [i for i, _ in r.dropped_expectation_columns], c.expectation_columns])
        json.dump(out, sys.stdout)
    """)
    run = subprocess.run([os.environ["SDIM_XTIM_PYTHON"], "-c", script], input=json.dumps(texts), capture_output=True,
                         text=True, check=True)

    def lines(text):
        found = [re.fullmatch(r"error\((.*)\) (.*)", line) for line in text.splitlines()]
        return ({m[2]: float(m[1]) for m in found if m}, [line for line in text.splitlines() if line and not line.startswith("error")])

    same = left_out = 0
    for text, (theirs, dropped, columns) in zip(texts, json.loads(run.stdout)):
        c = from_stim(text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                form = detector_error_model_with_reject(c)
            except MagicCircuitError as error:
                assert error.code == "ROTATED_EXPECTATION"
                continue
            mine = detector_error_model_text(c)
        assert [i for i, _ in form.dropped_expectation_columns] == dropped, text
        assert form.lines.expectation_columns == columns
        (a, rest), (b, other) = lines(theirs), lines(mine)
        assert a.keys() == b.keys() and rest == other, text
        assert all(abs(a[k] - b[k]) < 1e-12 for k in a), text
        same += 1
        left_out += bool(dropped)
    assert same > 300 and left_out > 20
