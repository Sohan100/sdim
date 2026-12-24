"""
Joined circuits from `from_stim` that have an observable in common, in the calls that read the circuit object.  The lines with
one index are one observable, so the answers are those of one text with all of the lines, or the call refuses the circuit.
"""

import importlib.util

import pytest

from sdim import Circuit
from sdim._explain import explain_errors
from sdim._observable_sums import one_added_up
from sdim._regions import detecting_regions
from sdim._time_reverse import _reversed_in_python, time_reversed_for_flows
from sdim.stim_io import from_stim

pytestmark = pytest.mark.skipif(importlib.util.find_spec("sdim._observable_sums") is None,
                                reason="lines of joined circuits have no index yet")

PART = """
    R 0 1
    TICK
    X_ERROR(0.125) 0
    TICK
    M 0 1
    OBSERVABLE_INCLUDE(0) rec[-2]
"""


def _joined():
    return from_stim(PART) + from_stim(PART)


def _answer(call, circuit):
    try:
        return call(circuit)
    except ValueError as error:
        assert "observable" in str(error)
        return None


def _regions(circuit):
    return {target: {tick: str(pauli) for tick, pauli in region.items()} for target, region in detecting_regions(circuit).items()}


def _explained(circuit):
    return sorted((sorted(e.observables.items()), sorted((l.tick, l.qudits, l.pauli, l.probability) for l in e.locations))
                  for e in explain_errors(circuit))


def _reversed(circuit):
    out, _ = time_reversed_for_flows(circuit)
    return [op.params["expr"] for op in out.operations if op.name == "LOGICAL_OBSERVABLE"]


@pytest.mark.parametrize("call", [_regions, _explained, _reversed])
def test_lines_with_one_index_are_one_observable(call):
    want = call(from_stim(PART + PART))
    assert _answer(call, _joined()) in (None, want)
    listed = _joined()
    listed.operations
    assert _answer(call, listed) in (None, want)


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("times", (1, 2, 40))
def test_a_reversed_circuit_keeps_the_indices(q, times):
    """So that a circuit joined to the reverse adds up the lines of one observable. In C++ as in Python."""
    part = from_stim("R 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]\nOBSERVABLE_INCLUDE(2) rec[-1] rec[-2]", q)
    own = Circuit(2, q)                 # a line that has no index
    own.add_gate("RESET", 0)
    own.add_gate("M", 0)
    own.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    for make in (lambda: part * times + own, lambda: own + part * times, lambda: own * 3 + part * times):
        circuit, listed = make(), make()
        listed.operations
        want = None
        for source in (circuit, listed):
            out = time_reversed_for_flows(source)[0]
            found = [(getattr(op, "_stim_index", None), op.params["expr"]) for op in out.operations if op.name == "LOGICAL_OBSERVABLE"]
            # Lines that had to be added up are new observables.
            assert sorted(index for index, _ in found if index is not None) == ([0, 1, 2] if times == 1 else [])
            assert want in (None, found)
            want = found
        assert out.operations == _reversed_in_python(one_added_up(make(), places=False), [], False)[0].operations
