"""Ctrl+C ends a long shot in C++ soon, and a handler that doesn't raise changes nothing."""
import random
import signal
import time

import numpy as np
import pytest

from sdim import Circuit, Program, _backend

pytestmark = pytest.mark.skipif(not _backend.native_available() or not hasattr(signal, "setitimer"),
                                reason="needs the extension and a timer that sends signals")


def circuit_of(q, n, layers, noise):
    """Random gates, whose rounds don't repeat."""
    rng, circuit = random.Random(q), Circuit(n, q)
    for k in range(layers):
        a, b = rng.sample(range(n), 2)
        circuit.add_gate("H", a)
        circuit.add_gate("P", b)
        circuit.add_gate("CNOT", a, b)
        if k % 5 == 0:
            circuit.add_gate("M", rng.randrange(n))
        if noise and k % 50 == 0:
            circuit.add_gate("N1", a, prob=0.1, noise_channel="d")
    return circuit


def tableau_of(program):
    tableau = program.stabilizer_tableau
    return [np.asarray(x).tolist() for x in (tableau.x_block, tableau.z_block, tableau.phase_vector)]


def all_of(program):
    results = [r.measurement_value for r in program.simulate(1)]
    return results, tableau_of(program)


@pytest.fixture
def alarm():
    old = signal.getsignal(signal.SIGALRM)

    def start(handler, *times):
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, *times)
    yield start
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, old)


@pytest.mark.parametrize("what", ["shot", "tableau"])
@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5, 40009])
def test_an_exception_of_a_handler_ends_the_shot(q, noise, what, alarm):
    # Large enough that the signal comes long before the end on any machine.
    n, layers = (1000, 60000) if what == "tableau" else (2500, 200000)
    program, sent = Program(circuit_of(q, n, layers, noise)), []
    if what == "tableau":
        program.simulate(1)

    def stop(*_):
        sent.append(time.perf_counter())
        raise KeyboardInterrupt
    start = time.perf_counter()
    alarm(stop, 0.2)
    try:
        with pytest.raises(KeyboardInterrupt):
            tableau_of(program) if what == "tableau" else program.simulate(1)
            pytest.skip("this machine was done before the signal")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    # The handler itself ran soon after the signal. A loaded machine gets much more than the .1 s that it takes.
    assert sent[0] - start < 0.2 + 2


@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_a_handler_that_runs_other_shots(q, noise, alarm):
    circuit, small, calls = circuit_of(q, 300, 12000, noise), circuit_of(q, 40, 400, noise), []

    def shot():
        random.seed(5)
        np.random.seed(5)
        return all_of(Program(circuit))

    def other(*_):
        states = random.getstate(), np.random.get_state()
        random.seed(6)
        np.random.seed(6)
        calls.append(all_of(Program(small)))
        random.setstate(states[0])
        np.random.set_state(states[1])
    want = shot()
    other()
    alarm(other, 0.02, 0.06)
    for _ in range(3):
        assert shot() == want
    signal.setitimer(signal.ITIMER_REAL, 0)
    assert all(call == calls[0] for call in calls)


def test_the_next_shot_after_a_stopped_one(alarm):
    program = Program(circuit_of(5, 1500, 100000, False))

    def stop(*_):
        raise KeyboardInterrupt
    alarm(stop, 0.1)
    try:
        program.simulate(1)
    except KeyboardInterrupt:
        pass
    signal.setitimer(signal.ITIMER_REAL, 0)
    random.seed(1)
    again = [r.measurement_value for r in program.simulate(1)]
    random.seed(1)
    assert again == [r.measurement_value for r in Program(program.circuits[0]).simulate(1)]
