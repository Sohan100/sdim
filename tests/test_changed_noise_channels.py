"""Noise whose channel was changed to something that isn't one, in the calls that read the circuit object."""

import pytest

from sdim import Circuit
from sdim._explain import explain_errors
from sdim._flows import Flow, flow_generators, has_flow, solve_flow_measurements
from sdim._regions import detecting_regions
from sdim._time_reverse import time_reversed_for_flows


@pytest.mark.parametrize("channel", [None, 0.5, "fp", "x", ""])
def test_a_channel_that_is_none(channel):
    def changed():
        circuit = Circuit(1, 3)
        circuit.add_gate("N1", 0, prob=0.1, noise_channel="f")
        circuit.operations[0].params["noise_channel"] = channel
        return circuit

    for call in (explain_errors, detecting_regions, time_reversed_for_flows):
        with pytest.raises(ValueError, match="N1 noise_channel must be"):
            call(changed())
    # The flows don't depend on noise.
    flow = Flow("Z0 -> Z0", 3)
    assert has_flow(changed(), flow)
    assert len(flow_generators(changed())) == 2
    assert solve_flow_measurements(changed(), [flow]) == [{}]
