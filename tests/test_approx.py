"""approx_equals and rounded, against Stim at q = 2 and by construction at other q."""

import numpy as np
import pytest

from sdim import Circuit
from sdim._approx import approx_equals, rounded
from sdim.dem import DetectorErrorModel


def _circuit(q, p, extra=None):
    circuit = Circuit(2, q)
    circuit.add_gate("N1", 0, prob=p)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N2", 0, 1, prob=p)
    circuit.add_gate("N1", 1, pauli_probs={(1, 0): p, (0, 1): 2 * p})
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    if extra:
        circuit.add_gate(extra, 0)
    return circuit


def test_equals_stim_on_random_models():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(1)
    from sdim.stim_io import from_stim

    for trial in range(1000):
        base = [float(rng.uniform(0.01, 0.3)) for _ in range(3)]
        moved = [p + float(rng.choice([0, 1e-4, -2e-3, 0.02])) for p in base]
        moved = [min(max(p, 1e-3), 0.5) for p in moved]        # from_stim leaves out noise of probability 0

        def build(values):
            return stim.Circuit("R 0 1\nX_ERROR({}) 0\nCX 0 1\nX_ERROR({}) 1\nX_ERROR({}) 0\nM 0 1\n"
                                "DETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]".format(*values))

        a, b = build(base), build(moved)
        atol = float(rng.choice([0, 1e-3, 0.01]))
        ours = [from_stim(str(c)) for c in (a, b)]
        assert approx_equals(*ours, atol=atol) == a.approx_equals(b, atol=atol), trial
        models = [c.detector_error_model() for c in (a, b)]
        mine = [DetectorErrorModel.from_circuit(c) for c in ours]
        if [len(m) for m in models][0] == len(models[1]) and len(mine[0].mechanisms) == len(mine[1].mechanisms):
            # A mechanism fires with q / (q - 1) times the probability that Stim writes.
            assert approx_equals(*mine, atol=2 * atol) == models[0].approx_equals(models[1], atol=atol), trial
        digits = int(rng.integers(1, 6))
        stim_probabilities = [i.args_copy()[0] for i in models[0] if i.type == "error"]
        ours_probabilities = [m.probability for m in mine[0].mechanisms]
        assert sorted(ours_probabilities) == pytest.approx(sorted(2 * p for p in stim_probabilities), rel=1e-4), trial
        assert [m.probability for m in rounded(mine[0], digits).mechanisms] == [
            round(p, digits) for p in ours_probabilities], trial


@pytest.mark.parametrize("q", [2, 3, 4, 9, 65537])
def test_circuits_and_models(q):
    a, b = _circuit(q, 0.01), _circuit(q, 0.0101)
    assert approx_equals(a, a, atol=0) and approx_equals(a, b, atol=0.001)
    assert not approx_equals(a, b, atol=1e-6)
    assert not approx_equals(a, _circuit(q, 0.01, "H"), atol=9)
    assert not approx_equals(a, "a", atol=9)
    if q in (4, 9):
        return
    first, second = DetectorErrorModel.from_circuit(a), DetectorErrorModel.from_circuit(b)
    assert approx_equals(first, second, atol=0.001) and not approx_equals(first, second, atol=1e-7)
    near = rounded(first, 3)
    assert approx_equals(near, first, atol=5e-4 * 4) and near is not first
    assert all(m.probability == pytest.approx(round(m.probability, 3)) for m in near.mechanisms)
    assert any(m.table is not None for m in near.mechanisms)
    assert approx_equals(first, DetectorErrorModel.from_circuit(a), atol=0), "rounding left the model as it was"


def test_refusals():
    with pytest.raises(ValueError, match="atol"):
        approx_equals(Circuit(1, 2), Circuit(1, 2), atol=-1)
    with pytest.raises(TypeError, match="circuits"):
        approx_equals(1, 1, atol=0)
