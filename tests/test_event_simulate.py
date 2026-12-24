"""
Program.simulate with several shots on the event samplers: the values of sample_measurements and sample_detectors for the
same seeds, with the same reference shot, as the docstrings of those methods say.
"""

import random

import numpy as np
import pytest

from sdim import Circuit, Program, _streams
from sdim._primes import isprime
from sdim.tableau.tableau_prime import ExtendedTableau

PRIMES = (2, 3, 5, 7, 65537, 2147483629)
COMPOSITES = (4, 6, 9, 12, 36, 1000006, 2147483646)


@pytest.fixture(autouse=True, params=("events", "events and fills"))
def switched_on(request, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    if request.param == "events":
        monkeypatch.setattr(_streams, "EVENTS", False)
    else:
        monkeypatch.setattr(_streams, "EVENTS", True)


def seeded(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def memory(q: int, last: tuple = (), noise: float = 0.1) -> Circuit:
    """Three rounds of a check with a random first outcome, and more detectors from `last`."""
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    for r in range(3):
        if noise:
            circuit.add_gates("N1", [0, 1], noise_channel="d", prob=noise)
        circuit.add_gate("CNOT", 0, 2)
        circuit.add_gate("CNOT_INV", 1, 2)
        circuit.add_gate("M", 2)
        if noise:
            circuit.add_gate("N2", 0, 1, prob=noise)
        circuit.add_gate("RESET", 2)
        if r:
            circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("M_X", 0)
    circuit.add_gate("M", 1)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3] - rec[-4]")
    for expr in last:
        circuit.add_gate("DETECTOR", expr=expr)
    return circuit


def order(circuits: list) -> list:
    """The (qudit, round) of each record in the order of the circuits."""
    rounds, found = {}, []
    for circuit in circuits:
        for op in circuit.operations:
            if op.gate_id in (14, 15, 16):
                a = op.qudit_index
                found.append((a, rounds.get(a, 0)))
                rounds[a] = rounds.get(a, 0) + 1
    return found


def assert_equal_calls(make, shots: int, seed: int = 3) -> None:
    """simulate(shots=shots + 1), sample_measurements(shots) and sample_detectors(shots) of make() agree."""
    program = make()
    seeded(seed)
    results, (det, obs) = program.simulate(shots=shots + 1, raw_detector_output=True)
    states = np.random.get_state(), random.getstate()
    places = order(program.circuits)
    values = np.array([[one.measurement_value for one in results[a][m]] for a, m in places])
    assert values.shape == (len(places), shots + 1)
    measured, detected = make(), make()
    seeded(seed)
    rows = measured.sample_measurements(shots)
    assert (rows == values[:, 1:].T).all()
    seeded(seed)
    rows, observables = detected.sample_detectors(shots)
    assert (rows == det.T).all() and (observables == obs.T).all()
    fixed = _streams.COMPOSITE and not isprime(program.circuits[0].dimension)       # the shot that the array calls leave
    left = [measured.measurement_results[a][m][0].measurement_value for a, m in places] if fixed else values[:, 0].tolist()
    for other in (measured, detected):
        reference = other.measurement_results
        assert [reference[a][m][0].measurement_value for a, m in places] == left
        assert [reference[a][m][0].deterministic for a, m in places] == [results[a][m][0].deterministic for a, m in places]
        for name in ("x_block", "z_block", "phase_vector")[:2 if fixed else 3]:
            assert (getattr(other.stabilizer_tableau, name) == getattr(program.stabilizer_tableau, name)).all()
    after = np.random.get_state(), random.getstate()
    assert (states[0][1] == after[0][1]).all() and states[0][2] == after[0][2] and states[1] == after[1]


@pytest.mark.parametrize("q", PRIMES + COMPOSITES)
@pytest.mark.parametrize("shots", (1, 2, 64, 1500))
def test_the_values_of_the_array_calls(q, shots, monkeypatch):
    monkeypatch.setattr(_streams, "COMPOSITE", _streams.EVENTS)
    assert_equal_calls(lambda: Program(memory(q)), shots)


@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("last", ("1 + rec[-3] - rec[-4]", "(rec[-3] - rec[-4]) ** 2", "(rec[-3] - rec[-4]) * rec[-1] * 0",
                                  "1 + (rec[-3] - rec[-4]) * (rec[-4] - rec[-3])"))
@pytest.mark.parametrize("shots", (1, 700))
def test_detectors_with_constants_and_products(q, last, shots):
    """Without noise these have one value. A detector that is random without noise has other values in sample_detectors."""
    assert_equal_calls(lambda: Program(memory(q, (last,))), shots)


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("asked", (False, True))
def test_a_kept_program_sees_every_change(q, asked):
    """Calls on one Program against new ones, with detectors that are left out and that change between the calls."""
    circuit = memory(q, ("rec[-1] * rec[-2]", "rec[-1] + 1"))
    program = Program(circuit)

    def check():
        for shots in (1, 70, 1, 600):
            rows = []
            for one in (program, Program(circuit)):
                seeded(shots)
                rows.append(one.sample_detectors(shots))
            assert all((a == b).all() for a, b in zip(*rows, strict=True))
    check()
    circuit.add_gate("X", 1)
    circuit.add_gate("M", 1)
    check()
    circuit.add_gate("DETECTOR", expr="rec[-1] * rec[-2]")
    check()
    if asked:
        last = circuit.operations[-1]
        for expr in ("2 * rec[-1] * rec[-1]", "rec[-1] + 1", "rec[-1] - rec[-2]"):
            last.params["expr"] = expr
            check()


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("noise", (0.0, 0.2))
def test_several_circuits_and_another_start(q, noise):
    def make():
        start = ExtendedTableau(3, q)
        start.phase_vector[1] = 2 if q == 2 else 1      # qudit 1 in |1> or |-1>, with phases mod 4 at q = 2
        program = Program(memory(q, noise=noise), start)
        program.append_circuit(memory(q, noise=noise))
        return program
    assert_equal_calls(make, 90)


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("noise", (0.0, 0.2))
@pytest.mark.parametrize("shots", (1, 600))
def test_detectors_are_those_of_the_records(q, noise, shots):
    """Also for a detector that is random without noise, and in every row, from the shift against the reference shot."""
    program = Program(memory(q, ("rec[-5]", "2 * rec[-1] + rec[-2]"), noise))
    seeded(8)
    results, (det, obs) = program.simulate(shots=shots + 1, raw_detector_output=True)
    rows = np.array([results[a][m] for a, m in [(2, 0), (2, 2), (2, 4), (0, 0), (1, 0)]], dtype=object)
    values = np.array([[one.measurement_value for one in row] for row in rows])
    shift = (values[:, 1:] - values[:, :1]) % q
    expected = [shift[1] - shift[0], shift[2] - shift[1], shift[0], 2 * shift[4] + shift[3]]
    assert (det == np.array(expected) % q).all()
    assert (obs == (shift[2] - shift[1]) % q).all()
    if shots > 1:
        assert len(np.unique(values[0])) == q     # the outcome is random


@pytest.mark.parametrize("q", (2, 3))
def test_a_linear_detector_that_is_random_without_noise(q):
    """
    With fills for the records, sample_detectors has other values for it than simulate, whose detectors are those of its
    records. Both are uniform. The other detectors of the circuit are equal as always.
    """
    circuit = memory(q, ("rec[-5]",))
    seeded(6)
    _, (det, obs) = Program(circuit).simulate(shots=3001, raw_detector_output=True)
    seeded(6)
    rows, observables = Program(circuit).sample_detectors(3000)
    assert (rows[:, :2] == det.T[:, :2]).all() and (observables == obs.T).all()
    for values in (rows[:, 2], det[2]):
        counts = np.bincount(values, minlength=q)
        assert len(counts) == q and abs(counts - 3000 / q).max() < 6 * (3000 / q) ** 0.5


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("noise", (0.0, 0.2))
def test_records_minus_the_reference_give_the_detectors(q, noise):
    """The rows of sample_measurements against measurement_results, whose random outcomes are other ones."""
    program = Program(memory(q, noise=noise))
    seeded(4)
    rows = program.sample_measurements(400)
    reference = np.array([program.measurement_results[a][m][0].measurement_value for a, m in order(program.circuits)])
    shift = (rows - reference) % q
    seeded(4)
    det, obs = Program(memory(q, noise=noise)).sample_detectors(400)
    assert (det == np.stack([shift[:, 2] - shift[:, 0], shift[:, 4] - shift[:, 2]], axis=1) % q).all()
    assert (obs[:, 0] == (shift[:, 4] - shift[:, 2]) % q).all()
    assert det.any() == bool(noise)


def test_the_printed_reference_shot_is_the_one_returned(capsys):
    seeded(2)
    quiet = Program(memory(3)).simulate(shots=5)
    capsys.readouterr()
    seeded(2)
    loud = Program(memory(3)).simulate(shots=5, show_gate=True, show_measurement=True)
    assert str(quiet) == str(loud)
    text = capsys.readouterr().out
    assert "CNOT" in text and "5" in text


def test_a_bad_detector_is_refused_before_a_draw():
    circuit = memory(3, ("rec[-9]",))
    for call in (lambda p: p.simulate(shots=5), lambda p: p.sample_detectors(4), lambda p: p.sample_measurements(4)):
        seeded(1)
        before = random.getstate(), np.random.get_state()[1].copy()
        with pytest.raises(ValueError, match="rec"):
            call(Program(circuit))
        assert before[0] == random.getstate() and (before[1] == np.random.get_state()[1]).all()


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("last", ((), ("rec[-3] - rec[-4] + 1", "rec[-1] * rec[-2]"), ("rec[-3] - rec[-4]",) * 40))
def test_the_frame_plan_without_the_noise_gives_the_same_results(q, last, monkeypatch):
    circuit = memory(q, last)
    circuit.add_gate("N1", 1, pauli_probs={"X": 0.25, "Z": 0.5})
    circuit.add_gate("M", 1)
    found = []
    for own in (True, False):
        if not own:
            monkeypatch.setattr(Program, "_drawn_frame", lambda *_: None)
        seeded(5)
        program = Program(circuit)
        results, detected = program.simulate(shots=130)
        outcomes = [[[(shot.qudit_index, shot.deterministic, shot.measurement_value) for shot in one] for one in row]
                    for row in results]
        values = [(kind, one["label"], one["data"].dtype, one["data"].tolist())
                  for kind in detected for one in detected[kind]]
        found.append((outcomes, values, random.getstate(), np.random.get_state()[1].tolist()))
    assert found[0] == found[1]
