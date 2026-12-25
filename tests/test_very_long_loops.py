"""Errors and regions in the middle of a loop of 100,000,000 rounds, which are those of a short one with later numbers."""

import pytest

from sdim import Circuit, _backend
from sdim._explain import explain_errors
from sdim._regions import detecting_regions

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")


class _Symptom:
    def __init__(self, *detectors):
        self.detectors, self.observables = dict.fromkeys(detectors, 1), {}


def _memory(rounds, q):
    circuit = Circuit(5, q)
    circuit.add_gate("RESET", [0, 1, 2, 3, 4])
    circuit.add_gate("M", [1, 3])
    body = Circuit(5, q)
    body.add_gate("RESET", [1, 3])
    body.add_gate("TICK")
    body.add_gate("N1", [0, 2, 4], prob=0.01, noise_channel="f")
    body.add_gate("CNOT", [0, 2], [1, 3])
    body.add_gate("TICK")
    body.add_gate("CNOT_INV", [2, 4], [1, 3])
    body.add_gate("N1", [1, 3], prob=0.02, noise_channel="d")
    body.add_gate("M", [1, 3])
    body.add_gate("DETECTOR", expr=f"rec[-1] + {q - 1}*rec[-3]")
    body.add_gate("DETECTOR", expr=f"rec[-2] + {q - 1}*rec[-4]")
    circuit += body * rounds
    return circuit


def _found(circuit, detector):
    errors = explain_errors(circuit, [_Symptom(detector), _Symptom(detector, detector + 1)])
    region, = detecting_regions(circuit, targets=[f"D{detector}"]).values()
    return [location for error in errors for location in error.locations], region


@pytest.mark.parametrize("q", [2, 3, 2147483647])
def test_a_place_in_a_very_long_loop(q):
    rounds, later = 41, 50_000_000
    locations, region = _found(_memory(rounds, q), 40)
    far_locations, far_region = _found(_memory(2 * later + 1, q), 40 + 2 * later)
    # A round has 17 instructions, 2 of them TICKs, and 2 detectors.
    assert locations and [(place.instruction + 17 * later, place.tick + 2 * later, place.qudits, place.pauli, place.probability)
                          for place in locations] == [
        (place.instruction, place.tick, place.qudits, place.pauli, place.probability) for place in far_locations]
    assert region and {tick + 2 * later: pauli for tick, pauli in region.items()} == far_region
