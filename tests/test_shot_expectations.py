"""Shot-conditioned values use the observed records and average over the hidden ones."""

import numpy as np
import pytest

from sdim import Circuit
from sdim._shot_expectations import _shot_expectations
from sdim.magic import MagicCircuitError, expectation_model

from . import _statevector as sv


@pytest.mark.parametrize("q", [2, 3, 5, 7, 257, 65537, 2147483629])
def test_a_record_can_fix_a_gauge_declaration(q):
    circuit = Circuit(2, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", 1)
    circuit.add_gate("DECISION", index=2, rec=-1)
    circuit.add_gate("PAULI_EXPECTATION", index=3, pauli="Z0", expr=f"{q - 1}*rec[-1]")
    circuit.add_gate("M", 1)
    assert expectation_model(circuit, ["Z0"]).value(1).zero
    rows = np.array([[0], [1], [q - 1], [1]], dtype=np.uint64)
    got = _shot_expectations(circuit, rows, ["Z0", "X0"])
    np.testing.assert_allclose(got[:, 0], 1, atol=1e-12)
    np.testing.assert_allclose(got[:, 1], np.exp(2j * np.pi * rows[:, 0] / q), atol=1e-12)
    np.testing.assert_array_equal(got[:, 2], 0)
    assert _shot_expectations(circuit, rows[:0]).shape == (0, 1)


def test_condition_on_the_given_targets_only():
    circuit = Circuit(2, 3)
    for i in range(2):
        circuit.add_gate("H", i)
        circuit.add_gate("M", i)
    circuit.add_gate("DETECTOR", expr="rec[0] + rec[1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="2*rec[1] + 2*rec[0]")
    got = _shot_expectations(circuit, [[1, 2]], ["Z0", "Z0*Z1"])
    w = np.exp(2j * np.pi / 3)
    np.testing.assert_allclose(got, [[0, w]], atol=1e-12)
    got = _shot_expectations(circuit, [[1, 2, 2]], ["Z0", "Z1"], decisions=[-1])
    np.testing.assert_allclose(got, [[w**2, w**2]], atol=1e-12)
    with pytest.raises(ValueError, match="impossible"):
        _shot_expectations(circuit, [[1, 1]], ["Z0"])


def test_two_shots_of_a_rotated_qubit():
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("T", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M_X", 1)
    decl = ["X0", "Y0", ("X0", "rec[-1]"), "Z0"]
    got = _shot_expectations(circuit, [[0], [1]], decl, decisions=[0])
    np.testing.assert_allclose(got, np.array([[1, 1, 1, 0], [-1, -1, 1, 0]]) / np.sqrt(2), atol=1e-12)
    np.testing.assert_allclose(_shot_expectations(circuit, np.empty((1, 0), int), decl), got.mean(axis=0, keepdims=True),
                               atol=1e-12)


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("faults", [(), ((2, 0, 1, 0), (5, 2, 0, -1))])
def test_six_qudits_against_the_branch_state_vectors(q, faults):
    circuit = Circuit(6, q)
    for name, args in [("H", (0,)), ("H", (2,)), ("CNOT", (0, 1)), ("T", (0,)), ("T_INV", (2,)),
                       ("CNOT", (2, 3)), ("CNOT", (3, 4)), ("CNOT", (4, 5)), ("M_X", (1,)), ("M_X", (5,))]:
        circuit.add_gate(name, *args)
    # Keep only the first measurement. The frame still reads the other one.
    weight, total = np.zeros(q), np.zeros((q, 3), complex)
    for p, (a, b), state in sv.branches(circuit, faults, with_noise=False):
        weight[a] += p
        for j, (label, phase) in enumerate([({0: (1, 1)}, a), ({0: (1, 0)}, 0),
                                           ({2: (1, 0), 3: (1, 0), 4: (1, 0)}, b)]):
            after = state
            for wire, powers in label.items():
                after = np.moveaxis(np.tensordot(sv.weyl(q, *powers), after, axes=(1, wire)), 0, wire)
            total[a, j] += p * np.vdot(state, after) * np.exp(2j * np.pi * phase / q)
    decl = [("Y0", "rec[0]"), "X0", ("X2*X3*X4", "rec[-1]")]
    got = _shot_expectations(circuit, np.arange(q)[:, None], decl, decisions=[0], faults=faults)
    np.testing.assert_allclose(got, total / weight[:, None], atol=1e-10)


def test_records_at_the_declaration_and_at_the_end_differ():
    c = Circuit(2, 3)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    c.add_gate("PAULI_EXPECTATION", index=5, pauli="Z0", expr="2*rec[-1]")
    c.add_gate("M", 1)
    c.add_gate("DECISION", index=7, rec=-1)
    c.add_gate("DECISION", index=2, rec=-2)
    got = _shot_expectations(c, [[1, 0]], [("Z0", "2*rec[-1]")])
    np.testing.assert_allclose(got, [[1, np.exp(2j * np.pi / 3)]], atol=1e-12)


def test_rare_rotated_record_is_conditioned_and_hidden_record_is_averaged():
    c = Circuit(1, 2)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("M_X", 0)
    # Both branches are possible. Their probabilities differ.
    values = _shot_expectations(c, [[False], [True]], ["X0"], decisions=[0])
    np.testing.assert_allclose(values, [[1], [-1]], atol=1e-12)
    np.testing.assert_allclose(_shot_expectations(c, [[], []], ["X0"]), 1 / np.sqrt(2), atol=1e-12)


def test_no_declarations_and_bad_shots():
    c = Circuit(1, 2)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(ValueError, match="declaration"):
        _shot_expectations(c, [[0]])
    with pytest.raises(ValueError, match="columns"):
        _shot_expectations(c, [[0, 0]], ["X0"])
    for invalid in ([[1.5]], [[2]], [[-1]], [0], np.array([[2**64 - 1]], np.uint64)):
        with pytest.raises(ValueError, match="residues"):
            _shot_expectations(c, invalid, ["X0"])
    for fault in ((-2, 0, 0, 0), (1, 1, 0, 1), (2, 0, 0, 0)):
        with pytest.raises(ValueError, match="fault"):
            _shot_expectations(c, [[0]], ["X0"], faults=[fault])


def test_large_dimension_and_setup_limits():
    q = 2147483629
    c = Circuit(1, q)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    # A declared Pauli without a condition has an exact closed form.
    expected = expectation_model(c, ["X0"]).value(0).value
    np.testing.assert_allclose(_shot_expectations(c, np.empty((1, 0), int), ["X0"]), expected, atol=1e-12)
    with pytest.raises(MagicCircuitError, match="STATE_TOO_LARGE"):
        _shot_expectations(Circuit(10000, 2), [[0]], ["Z0"])


def test_many_outputs_on_one_wire_are_limited_before_planning(monkeypatch):
    from sdim import _magic_state

    def unexpected(*args, **kwargs):
        pytest.fail("planning would allocate a 20 GB matrix")

    monkeypatch.setattr(_magic_state, "make_plan", unexpected)
    c = Circuit(1, 2)
    c.add_gate("M", 0)
    with pytest.raises(MagicCircuitError, match="STATE_TOO_LARGE"):
        _shot_expectations(c, np.zeros((1, 50000), np.uint8), ["Z0"], decisions=[0] * 50000)


def test_condition_a_hidden_born_measurement_on_its_parity_with_a_coin():
    from sdim.stim_io import from_stim

    c = from_stim("H 0 1\nT 0\nMX 0\nM 1\nDETECTOR rec[-1] rec[-2]")
    got = _shot_expectations(c, [[0], [1]], ["Z1", "X0", ("X0", "rec[-1]")])
    h = 1 / np.sqrt(2)
    np.testing.assert_allclose(got, [[h, h, 1], [-h, h, -1]], atol=1e-12)


def test_qubit_frames_against_xtim():
    """xtim 4.4.0 serves these values on a measured state, outside its detector sampler."""
    from sdim.stim_io import from_stim

    from ._xtim import run_xtim

    cases = run_xtim("""
        cases = []
        for prefix, basis, wire, read in [
            ("H 0", "Z", 0, "Z"),
            ("H 0\\nCX 0 1", "Z", 1, "Z"),
            ("H 0\\nT 0\\nCX 0 1", "X", 1, "X"),
            ("H 0\\nT 0\\nCX 0 1", "X", 1, "Y"),
            ("H 0\\nT 0\\nCX 0 1", "Y", 1, "Y"),
        ]:
            gate = "M" if basis == "Z" else "M" + basis
            state = xtim.bare_state_of(prefix)
            rows = []
            for bit, u in enumerate((0.01, 0.99)):
                shot = state.copy()
                sign = shot.measure_pauli("XYZ".index(basis), wire, u)
                assert sign == 1 - 2 * bit
                raw = getattr(shot, "pauli_expectation_" + read.lower())(0)
                rows.append([raw, sign * raw])
            cases.append([f"{prefix}\\n{gate} {wire}", read + "0", rows])
        _out(cases)
    """)
    for text, pauli, expected in cases:
        got = _shot_expectations(from_stim(text), [[0], [1]], [pauli, (pauli, "rec[-1]")], decisions=[-1])
        np.testing.assert_allclose(got, expected, atol=1e-12)
