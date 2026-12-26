"""A text with a lone surrogate, as open(..., errors="surrogateescape") gives it, is read or refused as the Python part does it."""
import pickle

import pytest

from sdim import Circuit, _backend, _circuit_core, _magic_xdem, stim_io
from sdim._flip_simulator import FlipSimulator
from sdim._pauli_string import PauliString
from sdim.magic import MagicDetectorErrorModel, compile_sampler
from sdim.stim_io import from_stim, to_stim

LONE = "\udc80"
native_only = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


def answer(call, *args):
    try:
        return call(*args)
    except Exception as error:      # noqa: BLE001  the type is part of the answer
        return type(error), str(error)


def without_native(monkeypatch, call, *args):
    with monkeypatch.context() as patch:
        patch.setattr(_backend, "_native", lambda: None)
        return answer(call, *args)


@pytest.mark.parametrize("info", [False, True])
@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("text", [
    "H 0 # {}\nM 0\n", "# {}", "M 0 #{}\nDETECTOR rec[-1]", "H {}0", "H{} 0", "{}", "H[{}] 0\nM 0", "DETECTOR({}) rec[-1]", "M 0{}",
    "REPEAT 2 {{\nH 0 # {}\n}}", "MPP X0*X1 # {}", "MPP X0*{}X1", "OUTPUT_QUBITS {} 0", "M({}) 0", "Y_ERROR(0.1) 0 # {}"])
def test_stim_text(text, q, info):
    text = text.format(LONE)
    want = answer(stim_io._from_stim_python, text, q, info)
    got = answer(lambda: from_stim(text, q, return_info=info))
    assert got == want
    if isinstance(want, tuple) and isinstance(want[0], type):
        assert issubclass(want[0], ValueError)


@pytest.mark.parametrize("text", [f"X{LONE}", f"{LONE}X", f"+XY{LONE}Z", LONE, f"X0*Z{LONE}"])
def test_pauli_strings(text):
    for given in text, ["XYZ", text]:
        with pytest.raises(ValueError, match="is not a factor of a Pauli product"):
            PauliString.from_text(given)


@pytest.mark.parametrize("make", [
    lambda s: _magic_xdem.read_xdem(f"error(0.1) D0 D1{s}\nerror(0.2) D1\n"),
    lambda s: _magic_xdem.read_xdem(f"error(0.1) D0\n# {s}\nerror(0.2) D1\n"),
    lambda s: _magic_xdem.read_xdem(f"xdem 1 detectors 2 observables 1 gauge 0 hidden 0 tc 1\nerror(0.1) D0{s}\n"),
    lambda s: _magic_xdem.read_xdem(f"xdem 1 detectors 2 observables 1 gauge 0 hidden 0 tc 1\n# {s}\nerror(0.1) D0\n"),
    lambda s: _magic_xdem.read_xdem(f"xdem 1 detectors 2 observables 1 gauge 1 hidden 0 tc 0\naxis Q0 img D0 {s}\n"),
    lambda s: MagicDetectorErrorModel.from_text(f"DIMENSION 2\nDETECTORS 1\n{s}"),
], ids=range(6))
def test_error_models(make, monkeypatch):
    got, want = answer(make, LONE), without_native(monkeypatch, make, LONE)
    assert str(got) == str(want)
    assert "arguments" not in str(got) and "codec" not in str(got)


def named_output():
    circuit = Circuit(3, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("T", 0)
    circuit.add_gate("M", 1)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("OUTPUT_QUBITS", name=LONE, qudits=(0, 2))
    return circuit


@native_only
def test_the_object_leaves_a_name_that_is_no_utf8():
    assert _circuit_core.held_core(named_output()) is None
    assert _circuit_core.held_of(named_output()) is None
    listed = named_output()
    assert len(listed.operations) == 5 and _circuit_core.readable_core(listed) is None
    assert to_stim(named_output()).endswith(f"OUTPUT_QUBITS {LONE} 0 2\n")
    assert pickle.loads(pickle.dumps(named_output())) == named_output()
    detectors, _ = compile_sampler(named_output(), seed=1).sample(3)
    assert detectors.tolist() == [[0]] * 3


@native_only
def test_the_object_refuses_a_row_with_such_a_text():
    core = _circuit_core.new_core(2, 2)
    for channel, tag in (LONE, ""), ("", LONE):
        with pytest.raises(ValueError, match="UTF-8"):
            core.append_row(17, 1, [0], channel, 0.1, 1, 0, -1, 0, False, tag)
    assert core.rows() == 0
    for wrong in 3, None, b"H 0":
        with pytest.raises(TypeError):
            _backend._native()._CircuitCore.from_text(wrong, 2, 100)


def test_a_rate_that_is_such_a_text():
    circuit = Circuit(2, 2)
    circuit.add_gates("N1", [0, 1], noise_channel="f", prob=0.1)
    for op in circuit.operations:
        op.params["prob"] = LONE
    with pytest.raises(ValueError, match="could not convert string to float"):
        FlipSimulator(batch_size=2, num_qubits=2).do(circuit)
