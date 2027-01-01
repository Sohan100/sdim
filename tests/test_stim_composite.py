"""Stim instructions defined by Circuit at composite dimensions."""
import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim.stim_io import from_stim, to_stim

from ._statevector import branches

SMALL = (4, 6, 9)
DIMENSIONS = (*SMALL, 16, 65536, 2**31 - 2)


def instructions(circuit):
    return [(op.name, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


@pytest.mark.parametrize("q", DIMENSIONS)
def test_composite_circuit(q):
    text = ("QUBIT_COORDS(2,3) 0\nR 0\nRX 1\nH 0\nS 0\nS_DAG 1\nCX 0 1\nCZ 1 0\nSWAP 0 1\n"
            "X 0\nZ 1\nI 0\nTICK\nX_ERROR(0.1) 0\nZ_ERROR(0.2) 1\nDEPOLARIZE1(0.3) 0\n"
            "DEPOLARIZE2(0.4) 1 0\nMR 1\nMRX 0\nDETECTOR(4,5) rec[-1] rec[-1]\n"
            "OBSERVABLE_INCLUDE(0) rec[-2]\n")
    want = Circuit(2, q)
    for name, *args in (("RESET", 0), ("RESET", 1), ("H", 1), ("H", 0), ("P", 0), ("P_INV", 1),
                        ("CNOT", 0, 1), ("CZ", 1, 0), ("SWAP", 0, 1), ("X", 0), ("Z", 1), ("TICK",)):
        want.add_gate(name, *args)
    for channel, target, p in (("f", 0, 0.1), ("p", 1, 0.2), ("d", 0, 0.3)):
        want.add_gate("N1", target, noise_channel=channel, prob=p)
    want.add_gate("N2", 1, 0, prob=0.4)
    for name, arg in (("M", 1), ("RESET", 1), ("M_X", 0), ("RESET", 0), ("H", 0)):
        want.add_gate(name, arg)
    want.add_gate("DETECTOR", expr="2*rec[-1]")
    want.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    circuit, info = from_stim(text, q, return_info=True)
    with _backend._without_native():
        plain, other = from_stim(text, q, return_info=True)
    assert info == other and info.num_measurements == 2
    assert info.qubit_coords == {0: (2., 3.)} and info.detector_coords == [(4., 5.)]
    for got in (plain, circuit, from_stim(text, q)):
        assert got.dimension == q and got.num_qudits == 2
        assert instructions(got) == instructions(want)


@pytest.mark.parametrize("q", SMALL)
@pytest.mark.parametrize("gate, direction", [("S", 1), ("S_DAG", -1)])
def test_composite_phase(q, gate, direction):
    # In the composite convention P has diagonal tau**(j*j), with tau**2 = exp(2 pi i / q).
    tau = (-1)**q * np.exp(1j * np.pi / q)
    want = tau ** (direction * np.arange(q)**2) / np.sqrt(q)
    circuit = from_stim(f"H 0\n{gate} 0", q)
    (_, _, psi), = branches(circuit, any_dimension=True)
    np.testing.assert_allclose(psi, want, atol=1e-12)
    # At even q the q-th power shifts the X outcome by q/2. At odd q it is the identity.
    c = from_stim(f"X 0\nH 0\nREPEAT {q} {{\n{gate} 0\n}}\nMX 0\n", q)
    expected = 1 if q % 2 else 1 + q // 2
    assert all(record == (expected,) for _, record, _ in branches(c, any_dimension=True))
    np.testing.assert_array_equal(Program(c).sample_measurements(8), np.full((8, 1), expected))


@pytest.mark.parametrize("q", DIMENSIONS)
def test_composite_measurements(q):
    text = "X 0\nH 0\nS 0\nS_DAG 0\nMX 0\nH 0\nCNOT 0 1\nM 0 1\n"
    made = from_stim(text, q)
    want = Circuit(2, q)
    for name, *args in (("X", 0), ("H", 0), ("P", 0), ("P_INV", 0), ("M_X", 0), ("H", 0),
                        ("CNOT", 0, 1), ("M", 0), ("M", 1)):
        want.add_gate(name, *args)
    assert instructions(made) == instructions(want)
    rows = Program(made).sample_measurements(7)
    np.testing.assert_array_equal(rows, Program(want).sample_measurements(7))
    np.testing.assert_array_equal(rows, np.tile([1, q - 1, q - 1], (7, 1)))


@pytest.mark.parametrize("q", (4, 9, 2**31 - 2))
@pytest.mark.parametrize("bad, reason", [
    ("T 0", "prime"), ("t_dag 0", "prime"), ("T_INV", "prime"), ("cs 0 1", "prime"),
    ("CS_DAG 0 1", "prime"), ("CS_INV 0 1", "prime"), ("CH 0 1", "prime"), ("CCZ 0 1 2", "prime"),
    ("CX rec[-1] 0", "prime"), ("cnot rec[-1] 0", "prime"), ("CZ 1 rec[-1]", "prime"),
    ("CX[tag#1] rec[-1] 1", "prime"), ("CZ[tag#2] 1 rec[-1]", "prime"),
    ("ZCX rec[-1] 1", "prime"), ("ZCZ rec[-1] 0", "prime"), ("M !0", "inverted record"),
    ("TPP X0", "qubit"), ("SPP Z0", "qubit"), ("CY rec[-1] 0", "qubit"),
    ("SQRT_X 0", "qubit"), ("Y_ERROR(0.1) 0", "qubit"), ("MPP X0*Z1", "qubit"),
    ("E(0.1) X0 X0", "composite"), ("CORRELATED_ERROR(0.1) X0", "composite"),
])
def test_undefined_composite_instruction(q, bad, reason):
    text = f"M 0\nREPEAT 2 {{\n  {bad}\n}}\n"
    for details in (False, True):
        with pytest.raises(ValueError, match=f"^line 3: .*{reason}"):
            from_stim(text, q, return_info=details)


@pytest.mark.parametrize("q", (4, 9, 2**31 - 2))
def test_composite_ancilla_and_annotations(q):
    text = ("RZ 0\nH_XZ 0\nSQRT_Z 0\nSQRT_Z_DAG 0\nMX(0.125) 0\nMZ 0\n"
            "DECISION(3) rec[-2]\nOUTPUT_QUBITS out 0\n")
    made, info = from_stim(text, q, return_info=True)
    assert info.ancilla == 1 and info.num_measurements == 2
    assert info.output_qubits == {"out": [0]} and info.decisions == {3: 0}
    want = Circuit(2, q)
    for name, *args in (("RESET", 0), ("H", 0), ("P", 0), ("P_INV", 0), ("RESET", 1),
                        ("H_INV", 0), ("CNOT", 0, 1), ("H", 0)):
        want.add_gate(name, *args)
    want.add_gate("N1", 1, noise_channel="f", prob=0.125)
    want.add_gate("M", 1)
    want.add_gate("M", 0)
    want.add_gate("DECISION", index=3, rec=-2)
    want.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
    assert instructions(made) == instructions(want) == instructions(from_stim(text, q))


@pytest.mark.parametrize("q", SMALL)
def test_written_shared_gates(q):
    c = Circuit(2, 2)
    for name, *args in (("H", 0), ("P", 0), ("P_INV", 1), ("CNOT", 0, 1), ("M_X", 0), ("M", 1)):
        c.add_gate(name, *args)
    assert instructions(from_stim(to_stim(c), q)) == instructions(c)
    with pytest.raises(ValueError, match="dimension 2"):
        to_stim(Circuit(1, q))


@pytest.mark.parametrize("q", (4, 9, 2**31 - 2))
@pytest.mark.parametrize("details", (False, True))
def test_composite_keeps_loop(q, details):
    if _backend._native() is None:
        pytest.skip("the native reader keeps loops")
    text = "H 0 # T is reserved for primes\nREPEAT 1000000 {\nS 0\nS_DAG 0\nM 0\n}\n"
    read = from_stim(text, q, return_info=details)
    circuit = read[0] if details else read
    assert circuit.__dict__["operations"].folded
    assert len(circuit.operations) == 3_000_001
    if details:
        assert read[1].num_measurements == 1_000_000


@pytest.mark.parametrize("ending", ["\n", "\r", "\r\n", "\f", "\u2028"])
@pytest.mark.parametrize("details", (False, True))
def test_composite_invalid_gate_after_large_loop(ending, details, monkeypatch):
    from sdim import stim_io
    text = ending.join(("REPEAT 1000000 {", "H 0", "}", "T 0"))
    with monkeypatch.context() as patch:
        patch.setattr(stim_io, "_from_stim_python", lambda *a, **kw: pytest.fail("unrolled before the error"))
        with pytest.raises(ValueError, match=r"^line 4: .*prime"):
            from_stim(text, 6, return_info=details)
    with pytest.raises(ValueError, match=r"^line 2: .*twice"):
        from_stim(f"# output{ending}OUTPUT_QUBITS out 0 0", 6)


def test_many_control_names_in_a_comment():
    text = "# " + "CX " * 8000 + "\nCX 0 1 # rec[-1]\nH 0"
    assert [op.name for op in from_stim(text, 6).operations] == ["CNOT", "H"]


@pytest.mark.parametrize("details", (False, True))
@pytest.mark.parametrize("gate", ("T 0", "CZ 1 rec[-1]", "E(0.1) X0"))
def test_nearby_large_dimensions(gate, details):
    # A square with its first factor near the trial division limit, between prime reads.
    text = "M 0\n" + gate
    for q in (2147483647, 46337**2, 2147483629, 46337**2):
        if q == 46337**2:
            with pytest.raises(ValueError, match=r"^line 2: .*(prime|composite)"):
                from_stim(text, q, return_info=details)
        else:
            got = from_stim(text, q, return_info=details)
            assert (got[0] if details else got).dimension == q


@pytest.mark.parametrize("details", (False, True))
def test_native_composite_read_once(details, monkeypatch):
    from sdim import stim_io

    native = _backend._native()
    if not getattr(native, "_checks_composite_gates", False):
        pytest.skip("needs the composite checks in the native reader")

    def extra_scan(*args):
        pytest.fail("valid native text should not be split into lines again")

    monkeypatch.setattr(stim_io, "_check_composite_gates", extra_scan)
    text = "H 0\nCX 0 1\nM 0 1\nDETECTOR rec[-1]\n" * 500
    read = from_stim(text, 6, return_info=details)
    assert len((read[0] if details else read).operations) == 2500


def test_composite_older_reader(monkeypatch):
    from sdim import stim_io

    native = _backend._native()
    if native is None:
        pytest.skip("needs an extension")
    monkeypatch.delattr(native, "_checks_composite_gates", raising=False)
    monkeypatch.setattr(stim_io, "_from_stim_native", lambda *args: pytest.fail("accepted by an older reader"))
    with pytest.raises(ValueError, match=r"^line 2: .*prime"):
        from_stim("M 0\nCZ 1 rec[-1]", 4)


@pytest.mark.parametrize("q", (2, 3, 2147483647))
@pytest.mark.parametrize("text", (
    "SQRT_Z 0\nCNOT 0 1\nT_DAG 1\nCS_DAG 0 1\nSQRT_Z_DAG 1\nT 0\nCS 1 0",
    "M 0 1\nCX 1 2 rec[-1] 0\nCNOT rec[-2] 1 2 0\nCZ 0 rec[-1]",
))
def test_common_and_prime_gate_aliases(text, q):
    with _backend._without_native():
        want, info = from_stim(text, q, return_info=True)
    read, details = from_stim(text, q, return_info=True)
    assert info == details
    assert instructions(read) == instructions(want) == instructions(from_stim(text, q))
    line = 2 if text.startswith("M ") else 3
    for with_info in (False, True):
        with pytest.raises(ValueError, match=rf"^line {line}: .*prime"):
            from_stim(text, 4, return_info=with_info)
