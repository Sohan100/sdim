"""One shot of Program.simulate at composite q by the prime powers of q (Program._parted_shot), which _FIXED_REFERENCE turns on."""
import copy
import math
import pickle
import random
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, program
from sdim._circuit_core import composite_records, held_of
from sdim._composite_shot import composite_shot
from sdim.tableau.dataclasses import MeasurementResult
from sdim.tableau.tableau_composite import WeylTableau

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")
BLOCKS = "z_block", "x_block", "phase_vector"


@pytest.fixture(autouse=True)
def parted(monkeypatch):
    monkeypatch.setattr(program, "_FIXED_REFERENCE", True)


def random_circuit(q, n, gates, rng, noise=True):
    c = Circuit(n, q)
    for _ in range(gates):
        g, a = rng.choice(["H", "P", "CNOT", "CNOT", "X", "M", "RESET", "M_X", "MR"] + 2 * noise * ["N1", "N2"]), rng.randrange(n)
        if g in ("CNOT", "N2") and n > 1:
            b = rng.choice([i for i in range(n) if i != a])
            for _ in range(rng.choice([1, 2, 3]) if g == "CNOT" and q < 100 else 1):
                c.add_gate(g, a, b, **({"prob": .2} if g == "N2" else {}))
        elif g == "N1":
            if rng.random() < .3:
                c.add_gate(g, a, pauli_probs={(1, 0): .2, (q - 1, 1): .1})
            else:
                c.add_gate(g, a, prob=.2)
        elif g == "MR":
            c.add_gate("M", a)
            c.add_gate("RESET", a)
        elif g not in ("CNOT", "N2"):
            c.add_gate(g, a)
    c.add_gate("M", list(range(n)))
    return c


def seen(results):
    return [[[(type(r), r.qudit_index, r.deterministic, r.measurement_value, type(r.measurement_value)) for r in shots]
             for shots in rounds] for rounds in results]


@pytest.mark.parametrize("q", [4, 6, 8, 9, 12, 36, 1000006, 2147483646])
def test_the_shot_is_that_of_the_tableau_for_its_key(q):
    rng = random.Random(q)
    for k in range(12):
        c = random_circuit(q, 1 + k % 5, 30, rng)
        random.seed(k)
        key, after = random.getrandbits(64), random.getstate()
        held = held_of(c)
        tableau = WeylTableau(c.num_qudits, q)
        errors = composite_records(held.core, key, held.objects).errors()
        want, flags, tableau = composite_shot(c, key, errors, tableau)
        random.seed(k)
        before, p = np.random.get_state()[1].tolist(), Program(c)
        flat = p.simulate()
        assert random.getstate() == after and np.random.get_state()[1].tolist() == before
        assert "_lazy_tableau" in p.__dict__            # nobody has read it
        measured = [op.qudit_index for op in c.operations if op.gate_id in (14, 15, 16)]
        # The list goes qudit by qudit, as in the default.
        assert [(r.qudit_index, r.deterministic, r.measurement_value) for r in flat] == sorted(
            zip(measured, flags, want), key=lambda r: r[0])
        grouped = [[[r] for r in flat if r.qudit_index == a] for a in range(c.num_qudits)]
        assert p.measurement_results == grouped and "_lazy_tableau" in p.__dict__
        for name in BLOCKS:
            assert np.array_equal(getattr(p.stabilizer_tableau, name), getattr(tableau, name))
        random.seed(k)
        assert Program(c).sample_measurements(1, method="tableau").tolist() == [want]


@pytest.mark.parametrize("q", [4, 6, 9])
def test_the_form_is_that_of_the_default(q, monkeypatch):
    c = random_circuit(q, 3, 20, random.Random(q), noise=False)
    forms = []
    for fixed in (True, False):
        monkeypatch.setattr(program, "_FIXED_REFERENCE", fixed)
        p = Program(c)
        flat = p.simulate()
        made = p.measurement_results
        forms.append((type(flat), len(flat), {(type(r), type(r.measurement_value), type(r.deterministic)) for r in flat},
                      [r.qudit_index for r in flat], [r.deterministic for r in flat], [[len(s) for s in own] for own in made],
                      type(p.stabilizer_tableau), [getattr(p.stabilizer_tableau, name).dtype for name in BLOCKS],
                      type(p.initial_tableau), p.initial_tableau.phase_vector.tolist()))
        flat.clear()
        assert p.measurement_results is made and sum(map(len, made)) == forms[-1][1]
    assert forms[0] == forms[1] and forms[0][2] == {(MeasurementResult, int, bool)}


def test_programs_can_be_used_on(monkeypatch):
    c = random_circuit(6, 3, 30, random.Random(4))
    p = Program(c)
    p.sample_detectors(3)           # leaves a reference shot
    random.seed(5)
    flat = p.simulate()
    copies = copy.deepcopy(p), pickle.loads(pickle.dumps(p))
    for one in (p, *copies):
        assert seen(one.measurement_results) == seen([[[r] for r in flat if r.qudit_index == a] for a in range(3)])
        for name in BLOCKS:
            assert np.array_equal(getattr(one.stabilizer_tableau, name), getattr(p.stabilizer_tableau, name))
    # The shot keeps the circuit that it ran.
    random.seed(5)
    other = Program(c)
    other.simulate()
    c.add_gate("H", 0)
    assert np.array_equal(other.stabilizer_tableau.x_block, p.stabilizer_tableau.x_block)
    assert p.sample_measurements(4).shape == (4, len(flat)) and p._tableau_size() == (3, 6)
    # Another initial state, printing and more than one shot go the usual way.
    moved = WeylTableau(3, 6)
    moved.phase_vector[1] = 2
    monkeypatch.setattr(program.Program, "_simulate_tableau", lambda self, options, **k: "tableau")
    assert Program(c, moved).simulate() == Program(c).simulate(record_tableau=True) == "tableau"
    assert Program(c).simulate(shots=2, force_tableau=True) == "tableau" != Program(c).simulate()


def test_errors_are_those_of_the_default(monkeypatch):
    c, said = Circuit(1, 6), []
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-2]")
    for fixed in (True, False):
        monkeypatch.setattr(program, "_FIXED_REFERENCE", fixed)
        random.seed(1)
        with pytest.raises(ValueError) as error:
            Program(c).simulate()
        said.append((type(error.value), str(error.value), random.getstate()))
    assert said[0] == said[1]


@pytest.mark.parametrize("q", [4, 6, 9, 12])
def test_noisy_shots_have_the_law_of_the_default(q, monkeypatch):
    rng, tails, shots = random.Random(q), [], 1500
    for k in range(10):
        c, count = random_circuit(q, 2, 7, rng), []
        for fixed in (True, False):
            monkeypatch.setattr(program, "_FIXED_REFERENCE", fixed)
            random.seed(k)
            np.random.seed(k)
            p = Program(c)
            count.append(Counter(tuple(r.measurement_value for r in p.simulate()[-3:]) for _ in range(shots)))
        one, two = count
        cells = [(one[k], two[k]) for k in one | two if one[k] + two[k] >= 16]
        rest = [shots - sum(own) for own in zip(*cells)]
        cells += [rest] if sum(rest) >= 16 else []
        if len(cells) > 1:
            d = len(cells) - 1
            chi = sum((x - y) ** 2 / (x + y) for x, y in cells)
            tails.append(.5 * math.erfc(((chi / d) ** (1 / 3) - 1 + 2 / (9 * d)) / math.sqrt(4 / (9 * d))))
    assert len(tails) >= 7 and min(tails) > 1e-4 and sum(t < .05 for t in tails) <= 3


def test_a_first_shot_does_not_import_the_error_model():
    code = """if True:
        import sys
        from sdim import Circuit, Program, program
        program._FIXED_REFERENCE = True
        c = Circuit(2, 6)
        c.add_gate("H", 0)
        c.add_gate("M", [0, 1])
        p = Program(c)
        p.simulate()
        assert "_lazy_tableau" in p.__dict__ and "sdim.dem" not in sys.modules
    """
    subprocess.run([sys.executable, "-c", code], check=True)
