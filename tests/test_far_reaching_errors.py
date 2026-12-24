"""Errors that flip many detectors each, since nothing resets the qudits that they reach."""

import time

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._explain import explain_errors

from .test_error_index import _noise, _same

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")


def _circuit(rounds, q, rng=None):
    """Each round reads the sum of qudits 0 and 1 with qudit 2, and an error on them stays until the end."""
    circuit = Circuit(3, q)
    circuit.add_gate("RESET", [0, 1, 2])
    for _ in range(rounds):
        if rng is None:
            circuit.add_gate("N1", 0, prob=0.01, noise_channel="f")
        else:
            _noise(rng, circuit)
        circuit.add_gate("CNOT", 0, 2)
        circuit.add_gate("CNOT", 1, 2)
        if rng is not None and rng.random() < 0.3:
            circuit.add_gate("CNOT", 1, 2)
        circuit.add_gate("M", 2)
        circuit.add_gate("RESET", 2)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-2] + {q - 1}*rec[-1]")
    return circuit


@pytest.mark.parametrize("q", [2, 3, 5, 2147483647])
def test_equals_python(q):
    rng = np.random.default_rng(q)
    for _ in range(4):
        circuit = _circuit(int(rng.integers(40, 80)), q, rng)
        found = explain_errors(circuit)
        assert max(len(error.detectors) for error in found) > 32
        taken = [0, 0]
        _same(circuit, None, taken)
        _same(circuit, None, taken, one_location=True)
        # Errors with one value changed, which most of the gates near them don't cause.
        errors = list(found)[::5]
        for error in errors:
            error.detectors = dict(error.detectors)
            if error.detectors:
                target = list(error.detectors)[len(error.detectors) // 2]
                error.detectors[target] = (error.detectors[target] + 1) % q
        _same(circuit, errors, taken)
        assert taken == [0, 3]


def test_the_time_grows_with_the_answer():
    """The answer has rounds**2 / 2 detectors. With rounds**3 steps it takes longer than this by far."""
    circuit = _circuit(3000, 3)
    start = time.monotonic()
    found = explain_errors(circuit)
    assert time.monotonic() - start < 15
    assert len(found) == 3000 and len(found[0].locations) == 1
