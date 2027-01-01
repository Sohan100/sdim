"""simulate(1) and sample_measurements(1, method="tableau") give and leave behind the same with and without the object of a circuit."""
import pathlib
import random
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _object_shot, read_circuit, write_circuit
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_noisy_core_shot import LONG, PRIMES, bytes_of, random_circuit, seed, states  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


@pytest.fixture(autouse=True)
def short_texts_too(monkeypatch):
    """Files of any length are read into an object, as long ones are."""
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)

CALLS = {
    "simulate": lambda p: p.simulate(1),
    "row": lambda p: p.sample_measurements(1, method="tableau"),
    "bytes": lambda p: p.sample_measurements(1, method="tableau", dtype="auto"),
    "rows": lambda p: p.sample_measurements(3, method="tableau"),
    "detectors": lambda p: p.sample_detectors(2),
}


def outcome(work):
    try:
        out = work()
    except Exception as error:      # noqa: BLE001
        return type(error), str(error)
    return (out.dtype, out.shape, out.tolist()) if isinstance(out, np.ndarray) else repr(out)


def told(program, calls, read=True):
    out = []
    for k, name in enumerate(calls):
        seed(k)
        out.append((outcome(lambda: CALLS[name](program)), states()))
        if read:
            out.append((repr(program.measurement_results), bytes_of(program.stabilizer_tableau), states()))
    out.append((repr(program.measurement_results), bytes_of(program.stabilizer_tableau)))
    return out


def both(monkeypatch, make, calls, uses=None, **options):
    """What the calls on make() give with the object, after a comparison with the older ways."""
    count, way = [0], _object_shot.tableau_shot

    def counting(*args):
        out = way(*args)
        count[0] += out is not None
        return out

    with monkeypatch.context() as patch:
        patch.setattr(_object_shot, "tableau_shot", counting)
        got = told(make(), calls, **options)
    with monkeypatch.context() as patch:
        patch.setattr(_object_shot, "tableau_shot", lambda *_: None)
        want = told(make(), calls, **options)
    assert got == want
    if uses is not None:
        assert count[0] == uses
    return got


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("tables", [False, True])
def test_random_circuits(monkeypatch, q, tables):
    rng = random.Random(q)
    for k in range(15):
        state = rng.getstate()

        def make():
            rng.setstate(state)
            return Program(random_circuit(rng, q, rng.choice([2, 5]), rng.choice([10, 80]), tables))

        both(monkeypatch, make, [random.Random(k + i).choice(list(CALLS)) for i in range(5)], read=k % 2 == 0)


@pytest.mark.parametrize("q", [2, 3, 5])
def test_a_circuit_from_a_file(monkeypatch, tmp_path, q):
    path = str(tmp_path / "c.chp")
    write_circuit(random_circuit(random.Random(q), q, 4, 200), path)

    def make():
        circuit = read_circuit(path)
        assert circuit.__dict__["operations"].unread is not None
        return Program(circuit)

    both(monkeypatch, make, ["row", "simulate", "detectors", "row"], 3, read=False)


@pytest.mark.parametrize("q", [2, 3])
def test_loops(monkeypatch, q):
    both(monkeypatch, lambda: Program(from_stim(LONG, q)), ["row", "simulate"], 2)


def test_changes_between_the_shots(monkeypatch):
    circuits = []

    def make():
        circuits.append(random_circuit(random.Random(4), 3, 3, 60, True))
        return Program(circuits[-1])

    def change(program):
        circuit = program.circuits[0]
        noise = next(x for x in circuit.operations if x.gate_id == 17 and "prob" in x.params)
        noise.params["prob"] = 1.0
        circuit.add_gate("H", 0)
        circuit.add_gate("N1", 0, prob=0.5, noise_channel="d")
        circuit.add_gate("M", 0)

    monkeypatch.setitem(CALLS, "change", change)
    both(monkeypatch, make, ["row", "change", "row", "simulate", "change", "simulate"], read=False)


@pytest.mark.parametrize("change", [{"prob": 1.5}, {"prob": "x"}, {"noise_channel": "zz"}, {"pauli_probs": {(1, 0): 1.7}},
                                    {"prob_dist": [0.1] * 7}])
@pytest.mark.parametrize("q", [2, 3])
def test_wrong_noise(monkeypatch, q, change):
    def make():
        circuit = Circuit(2, q)
        for _ in range(2):
            circuit.add_gate("H", 0)
            circuit.add_gate("N1", 0, prob=0.5, noise_channel="d")
            circuit.add_gate("N2", 0, 1, prob=0.5)
            circuit.add_gate("M", 0)
        for at in (5, 6):
            circuit.operations[at].params.update(change)
        return Program(circuit)

    both(monkeypatch, make, ["row", "simulate"])


def test_a_detector_without_its_record(monkeypatch):
    def make():
        circuit = Circuit(1, 3)
        circuit.add_gate("N1", 0, prob=0.5, noise_channel="d")
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-2]")
        return Program(circuit)

    (error, message), _ = both(monkeypatch, make, ["row", "simulate"], 0)[0]
    assert error is ValueError and "rec[-2]" in message


def test_a_program_with_its_own_gates(monkeypatch):
    class Own(Program):
        def apply_gate(self, *args, **kwargs):
            return super().apply_gate(*args, **kwargs)

    both(monkeypatch, lambda: Own(random_circuit(random.Random(1), 3, 3, 60)), ["row", "simulate"], 0)


def test_a_larger_start(monkeypatch):
    from sdim.tableau.tableau_prime import ExtendedTableau

    both(monkeypatch, lambda: Program(random_circuit(random.Random(2), 3, 3, 60), ExtendedTableau(5, 3)), ["row", "simulate"], 0)
