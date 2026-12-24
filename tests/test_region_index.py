"""`detecting_regions` on the circuit object against the way through Python, which a build without the extension takes."""

import signal
import time

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._region_index import FoldedRegions
from sdim._regions import _detecting_regions, detecting_regions
from sdim.stim_io import from_stim

from .test_error_index import flat_circuit, looped_circuit

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")

DIMENSIONS = [2, 3, 5, 7, 2147483647]


def _same(circuit, taken, targets=None, ticks=None, ignore=False):
    try:
        expected = _detecting_regions(circuit, int(circuit.dimension), targets, ticks, ignore)
    except Exception as error:
        with pytest.raises(type(error)) as raised:
            detecting_regions(circuit, targets, ticks, ignore_anticommutation_errors=ignore)
        assert str(raised.value) == str(error)
        return
    found = detecting_regions(circuit, targets, ticks, ignore_anticommutation_errors=ignore)
    taken[type(found) is FoldedRegions] += 1
    assert found == expected and len(found) == len(expected)
    assert repr(found) == repr(expected)        # the order of targets, TICKs and qudits too


def _some(rng, circuit):
    """Names of some targets of a circuit."""
    counts = [sum(op.name == name for op in circuit.operations) for name in ("DETECTOR", "LOGICAL_OBSERVABLE")]
    names = [f"D{k}" for k in range(counts[0])] + [f"L{k}" for k in range(counts[1])]
    chosen = rng.choice(names, int(rng.integers(1, 4))).tolist() if names else []
    return [chosen, "D", "L", ["L", *chosen], chosen[:1]][int(rng.integers(5))]


def _ways(rng, circuit, taken):
    ticks = sum(op.name == "TICK" for op in circuit.operations)
    some = rng.integers(-1, ticks + 2, int(rng.integers(5))).tolist()
    _same(circuit, taken)
    _same(circuit, taken, targets=_some(rng, circuit))
    _same(circuit, taken, targets=_some(rng, circuit), ticks=some)
    _same(circuit, taken, ticks=some, ignore=True)


def _with_random_targets(rng, circuit):
    """The circuit with detectors that random outcomes reach."""
    q, n = circuit.dimension, circuit.num_qudits
    for _ in range(int(rng.integers(1, 4))):
        circuit.add_gate("H", int(rng.integers(n)))
        circuit.add_gate("TICK")
        circuit.add_gate(str(rng.choice(["M", "M_X"])), list(range(n)))
        circuit.add_gate("DETECTOR", expr=f"{1 + int(rng.integers(q - 1))}*rec[-{1 + int(rng.integers(n))}]")
    return circuit


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("make", [flat_circuit, looped_circuit])
def test_equals_python(q, make):
    rng = np.random.default_rng([q, make is flat_circuit, 21])
    taken = [0, 0]
    for _ in range(20):
        circuit = make(rng, q)
        _ways(rng, circuit, taken)
        circuit = _with_random_targets(rng, circuit)
        if rng.random() < 0.5:
            circuit = circuit * int(rng.integers(2, 20))
        _ways(rng, circuit, taken)
    assert taken[1] > 5 * taken[0]


def test_composite_dimension_raises():
    with pytest.raises(ValueError, match="prime dimension"):
        detecting_regions(flat_circuit(np.random.default_rng(1), 4))


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_z", "surface_code:rotated_memory_x", "repetition_code:memory"])
@pytest.mark.parametrize("rounds", [3, 40])
def test_equals_stim(task, rounds):
    stim = pytest.importorskip("stim")
    source = stim.Circuit.generated(task, distance=3, rounds=rounds, after_clifford_depolarization=0.01)
    found = detecting_regions(from_stim(str(source)))
    assert type(found) is FoldedRegions
    letters = {(1, 0): "X", (1, 1): "Y", (0, 1): "Z"}
    made = {name: {tick: {k: letters[power] for k, power in pauli.factors.items()} for tick, pauli in region.items()}
            for name, region in found.items()}
    expected = {str(target): {tick: {k: "_XYZ"[pauli[k]] for k in range(len(pauli)) if pauli[k]} for tick, pauli in region.items()}
                for target, region in source.detecting_regions().items()}
    assert made == expected


def test_a_long_loop_stays_folded():
    body = Circuit(2, 3)
    for name, args in [("CNOT", (0, 1)), ("TICK", ()), ("M", (1,)), ("RESET", (1,)), ("TICK", ())]:
        body.add_gate(name, *args)
    body.add_gate("DETECTOR", expr="rec[-1] + 2*rec[-2]")
    long, short = Circuit(2, 3), Circuit(2, 3)
    for circuit, rounds in [(long, 1_000_000), (short, 60)]:
        circuit.add_gate("RESET", [0, 1])
        circuit.add_gate("M", 1)
        circuit += body * rounds
    many, few = detecting_regions(long), detecting_regions(short)
    assert many._native.places < 200
    for name in ("D0", "D3", "D21", "D30"):
        assert many[name] == few[name]
    last = {tick - 2 * (1_000_000 - 60): pauli for tick, pauli in many["D999999"].items()}
    assert last == few["D59"]
    assert detecting_regions(long, "D500000")["D500000"] == many["D500000"]
    assert detecting_regions(long, "D500000")._native.places < 200


def test_names():
    found = detecting_regions(looped_circuit(np.random.default_rng(4), 3), "D")
    assert "D0" in found and "L0" not in found and found["D0"] is found["D0"]
    for name in ("D00", "D-1", "L0", "X0", "D", "", 0, "D99999999", "D\u0661"):
        assert name not in found
        with pytest.raises(KeyError):
            found[name]


def test_threads():
    circuit = looped_circuit(np.random.default_rng(12), 3, rounds=60)
    want = _detecting_regions(circuit, 3, None, None, False)
    shared = detecting_regions(circuit)
    with ThreadPoolExecutor(6) as pool:
        assert all(pool.map(lambda _: detecting_regions(circuit) == want, range(12)))
        assert all(pool.map(lambda _: shared == want, range(12)))


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a timer signal")
def test_a_signal_stops_the_walk():
    """Every detector reaches back to the start here, so the walk takes far longer than the timer."""
    circuit, body = Circuit(3, 3), Circuit(3, 3)
    circuit.add_gate("RESET", [0, 1, 2])
    body.add_gate("CNOT", 0, 1)
    body.add_gate("CNOT_INV", 2, 1)
    body.add_gate("N1", 0, prob=0.01, noise_channel="f")
    body.add_gate("M", 1)
    body.add_gate("RESET", 1)
    body.add_gate("DETECTOR", expr="rec[-1]")
    circuit += body * 100_000

    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    before = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        start = time.monotonic()
        with pytest.raises(Stop):
            detecting_regions(circuit)
        assert time.monotonic() - start < 5
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
