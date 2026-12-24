"""The flow functions on the circuit object against the way through Python, which a build without the extension takes."""

import copy
import signal
import time

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim import _flows
from sdim._circuit_core import held_of
from sdim._flows import (Flow, _combine, _flow, _flow_generators, _generator_rows, _Program, _solve_flow_measurements, flow_generators,
                         has_all_flows, has_flow, solve_flow_measurements)
from sdim._pauli import Pauli

from .test_error_index import flat_circuit, looped_circuit

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")

DIMENSIONS = [2, 3, 5, 7, 2147483647]


def free_circuit(rng, q):
    """Gates, measurements and resets anywhere, with noise, TICKs and loops."""
    n = int(rng.integers(1, 6))
    out = Circuit(n, q)
    for _ in range(int(rng.integers(1, 4))):
        part = Circuit(n, q)
        for _ in range(int(rng.integers(1, 14))):
            kind, k = rng.random(), int(rng.integers(n))
            if kind < 0.35:
                part.add_gate(str(rng.choice(["X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "I"])), k)
            elif kind < 0.65 and n > 1:
                name = str(rng.choice(["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]))
                part.add_gate(name, *rng.choice(n, 2, replace=False).tolist())
            elif kind < 0.85:
                part.add_gate(str(rng.choice(["M", "M_X", "RESET", "MEASURE_RESET"])), k)
            elif kind < 0.9 and q > 2:
                part.add_gate("MUL", k, a=1 + int(rng.integers(min(q - 1, 1 << 40))))
            elif kind < 0.95:
                part.add_gate("N1", k, prob=0.01, noise_channel="d")
            else:
                part.add_gate("TICK")
        out += part * int(rng.choice([1, 1, 2, 9, 30]))
    return out


def _mixed(rng, circuit):
    """Products of generators, some of them with a mistake."""
    q = int(circuit.dimension)
    program = _Program(circuit)
    rows, out = _generator_rows(program), []
    for _ in range(int(rng.choice([1, 5, 40]))):
        row = copy.deepcopy(rows[int(rng.integers(len(rows)))])
        for _ in range(int(rng.integers(3))):
            other = rows[int(rng.integers(len(rows)))]
            if other.here or other.out or other.records:
                _combine(row, other, 1 + int(rng.integers(min(q - 1, 1 << 40))), q)
        flow = _flow(row, q)
        # A record from the end, or split over both names of it.
        for record in list(flow.records)[:2]:
            if rng.random() < 0.3:
                flow.records[record - program.num_records] = flow.records.pop(record)
        out.append(flow)
    if rng.random() < 0.6:
        flow, kind = out[int(rng.integers(len(out)))], int(rng.integers(4))
        if kind == 0:
            flow.output.phase = (flow.output.phase + 1) % q
        elif kind == 1:
            flow.input.factors[int(rng.integers(circuit.num_qudits))] = (1, int(rng.integers(q)))
        elif kind == 2 and program.num_records:
            record = int(rng.integers(program.num_records))
            flow.records[record] = (flow.records.get(record, 0) + 1) % q
        elif kind == 3:
            flow.output.factors.pop(next(iter(flow.output.factors), None), None)
    return out


def _python_holds(circuit, flows, unsigned):
    return bool(_Program(circuit).holds(flows, unsigned).all())


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("make", [free_circuit, flat_circuit, looped_circuit])
def test_equals_python(q, make):
    rng = np.random.default_rng([q, [free_circuit, flat_circuit, looped_circuit].index(make), 31])
    answers = set()
    for _ in range(60 if make is free_circuit else 15):
        circuit = make(rng, q)
        core = held_of(circuit).core
        generators = _flow_generators(circuit)
        assert core.flow_generators(Flow, Pauli) == generators
        assert list(map(str, flow_generators(circuit))) == list(map(str, generators))
        for _ in range(3):
            flows = _mixed(rng, circuit)
            for unsigned in (False, True):
                expected = _python_holds(circuit, flows, unsigned)
                answers.add(expected)
                assert core.flows_hold(flows, unsigned) is expected
                assert has_all_flows(circuit, flows, unsigned=unsigned) is expected
                assert has_flow(circuit, flows[0], unsigned=unsigned) is _python_holds(circuit, flows[:1], unsigned)
            records = _solve_flow_measurements(circuit, flows)
            assert core.solve_flows(flows) == records == solve_flow_measurements(circuit, flows)
    assert answers == {False, True}


@pytest.mark.parametrize("q", [2, 3, 7])
def test_solved_records_hold(q):
    rng = np.random.default_rng([q, 32])
    solved = 0
    for _ in range(30):
        circuit = free_circuit(rng, q)
        flows = _mixed(rng, circuit)
        for flow, records in zip(flows, solve_flow_measurements(circuit, flows)):
            if records is not None:
                solved += 1
                assert has_flow(circuit, Flow(input=flow.input, output=flow.output, records=records, dimension=q))
    assert solved


def test_equals_stim():
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    rng = np.random.default_rng(33)
    for _ in range(40):
        source = stim.Circuit()
        for _ in range(30):
            a, b = rng.choice(5, 2, replace=False).tolist()
            name = str(rng.choice(["H", "S", "S_DAG", "X", "Z", "CX", "CZ", "SWAP", "M", "MX", "R", "TICK"]))
            source.append(name, [] if name == "TICK" else [a, b] if name in ("CX", "CZ", "SWAP") else [a])
        circuit = from_stim(str(source))
        ours = flow_generators(circuit)
        theirs = source.flow_generators()
        # Each generates the other: all hold there, and there are as many.
        assert len(ours) == len(theirs)
        assert has_all_flows(circuit, [str(flow) for flow in theirs])
        for flow in theirs[:8]:
            text = str(flow)
            for wrong in (text, "-" + text):
                assert has_flow(circuit, wrong) == source.has_flow(stim.Flow(wrong))
                assert has_flow(circuit, wrong, unsigned=True) == source.has_flow(stim.Flow(wrong), unsigned=True)


@pytest.mark.parametrize("q", [2, 3])
def test_a_long_loop(q):
    body = Circuit(3, q)
    for name, qudits in [("CNOT", (0, 2)), ("X", (2,)), ("M", (2,)), ("X", (0,)), ("RESET", (2,)), ("CNOT", (0, 1)), ("CNOT_INV", (0, 1))]:
        body.add_gate(name, *qudits)
    rounds = 5_000_000 + 1
    circuit = Circuit(3, q)
    circuit.add_gate("RESET", 2)
    circuit += body * rounds
    # Every round adds 1 to qudit 0, so its value at the end is that at the start plus the rounds.
    for shift in range(q):
        phase = f"w^{shift}*" if q > 2 else "-" * shift
        assert has_flow(circuit, f"Z0 -> {phase}Z0") == (shift == -rounds % q)
        middle = (rounds // 2 + 1) % q          # what record rounds // 2 shows above the start
        expected = shift == -middle % q
        assert has_flow(circuit, f"Z0 -> {phase}I + rec[{rounds // 2}]") == expected


def test_what_python_refuses():
    circuit = Circuit(2, 3)
    circuit.add_gate("M", 0)
    for flow, message in [("Z0 -> rec[1]", "no record"), ("Z4 -> I", "qudit 4"), ("Z0", "a flow is written"),
                          (Flow("Z0 -> Z0", 5), "dimension 5")]:
        with pytest.raises(ValueError, match=message):
            has_flow(circuit, flow)
    circuit.add_gate("T", 0)
    for call in (lambda: has_flow(circuit, "nonsense"), lambda: flow_generators(circuit), lambda: solve_flow_measurements(circuit, [])):
        with pytest.raises(ValueError, match="T"):
            call()


def test_threads(monkeypatch):
    circuit = looped_circuit(np.random.default_rng(34), 3, rounds=30)
    want = _flow_generators(circuit)
    monkeypatch.setattr(_flows, "_generator_rows", None)       # the extension answers
    with ThreadPoolExecutor(6) as pool:
        assert all(pool.map(lambda _: flow_generators(circuit) == want, range(12)))
        assert all(pool.map(lambda _: has_all_flows(circuit, want), range(12)))


@pytest.mark.skipif(not hasattr(signal, "setitimer") or not hasattr(signal, "SIGALRM"), reason="needs a timer signal")
@pytest.mark.parametrize("unsigned", [False, True])
def test_a_signal_stops_the_check_of_flows(unsigned):
    """The Pauli after each round is a new one, so all rounds are walked, which takes far longer than the timer."""
    q = 2147483647
    circuit = Circuit(2, q)
    circuit.add_gate("I", 0)
    body = Circuit(2, q)
    for _ in range(5):
        body.add_gate("P", 0)
        body.add_gate("CNOT", 0, 1)
    circuit += body * 1_000_000_000
    flow = Flow("X0 -> X0", q)

    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    before = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        start = time.monotonic()
        with pytest.raises(Stop):
            has_all_flows(circuit, [flow], unsigned=unsigned)
        assert time.monotonic() - start < 10
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    short = Circuit(2, q)
    short.add_gate("P", 0)
    assert has_all_flows(short, [Flow("Z0 -> Z0", q)])
