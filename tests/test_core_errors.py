"""
The error model made from the circuit object (sdim._core_errors), against DetectorErrorModel.from_circuit: the same mechanisms
in the same order, with the same probabilities bit for bit, and None wherever from_circuit raises.
"""
import random

import pytest

from sdim import Circuit
from sdim._circuit_core import held_of
from sdim._core_errors import error_model
from sdim.dem import DetectorErrorModel, _held_mechanisms
from sdim.stim_io import from_stim

PRIMES = (2, 3, 5, 7, 65537, 2147483629)


def _held(circuit):
    held = held_of(circuit)
    if held is None:
        pytest.skip("needs sdim._native")
    return held


def _same_mechanisms(made, expected):
    """The stored columns bit for bit where both have them, else the lists, whose floats have to be equal."""
    stores = [_held_mechanisms(made), _held_mechanisms(expected)]
    if all(hasattr(store, "probability") for store in stores):
        columns = [[getattr(store, name).tobytes() for name in
                    ("probability", "first", "offset", "target", "coefficient")] for store in stores]
        assert columns[0] == columns[1]
    assert [repr(m) for m in made.mechanisms] == [repr(m) for m in expected.mechanisms]


def check(circuit, merge=True):
    """Both ways on the circuit. Returns the model, or None where both refuse it."""
    held = _held(circuit)
    made = error_model(held.core, held.objects, merge)
    try:
        expected = DetectorErrorModel.from_circuit(circuit, merge)
    except (ValueError, IndexError):
        assert made is None
        return None
    assert made is not None
    assert (made.dimension, made.num_detectors, made.num_observables) == (
        expected.dimension, expected.num_detectors, expected.num_observables)
    assert made.detector_labels == expected.detector_labels
    assert made.observable_labels == expected.observable_labels
    _same_mechanisms(made, expected)
    assert str(made) == str(expected)
    return made


# Each gate with its inverse, as (name, parameters).
_ONE = [("H", "H_INV"), ("H_INV", "H"), ("P", "P_INV"), ("P_INV", "P"), ("X", "X_INV"), ("Z", "Z_INV"), ("I", "I")]
_TWO = [("CNOT", "CNOT_INV"), ("CNOT_INV", "CNOT"), ("CZ", "CZ_INV"), ("CZ_INV", "CZ"), ("SWAP", "SWAP")]


def _table(rng, q, args):
    """A table of pauli_probs or prob_dist for a gate on `args` qudits, over one subgroup or over all Paulis."""
    if rng.random() < 0.3 and q <= 7:
        weights = [rng.random() for _ in range(q ** (2 * args))]
        total = sum(weights) / rng.choice([0.01, 0.2])
        return {"prob_dist": [w / total for w in weights]}
    letters = ["X", "Z", "Y", "XZ" if q > 2 else "X"]
    keys = set()
    for _ in range(rng.randint(1, 4)):
        word = []
        for _ in range(args):
            letter = rng.choice(letters + ["I"])
            power = rng.randrange(1, q)
            word.append("I" if letter == "I" else (f"{letter[0]}{power}Z" if letter == "XZ" else
                                                   f"{letter}{power if power > 1 else ''}"))
        if any(w != "I" for w in word):
            keys.add(("*" if args == 2 else "").join(word))
    if rng.random() < 0.4:
        keys = {rng.choice(["X*", "Z*", "**", "*I"]) if args == 2 else "*"}
    return {"pauli_probs": {key: rng.random() / (8 * len(keys)) for key in keys}} if keys else {"pauli_probs": {}}


def _noise(rng, circuit, n, tables=False):
    if tables and rng.random() < 0.5:
        args = 2 if n > 1 and rng.random() < 0.4 else 1
        try:
            circuit.add_gate(f"N{args}", *rng.sample(range(n), args), **_table(rng, circuit.dimension, args))
            return
        except ValueError:
            pass        # a key that the constructor doesn't take
    pick = rng.randrange(4)
    p = rng.choice([0.0, 1e-3, 0.01, 0.1, rng.random() / 3])
    if pick == 3 and n > 1:
        circuit.add_gate("N2", *rng.sample(range(n), 2), prob=p)
    else:
        circuit.add_gate("N1", rng.randrange(n), prob=p, noise_channel=rng.choice("dfp"))


def _block(rng, circuit, n, q, tables=False):
    """RESET, gates, the gates undone, and measurements, so that every record is 0 without noise. Returns the records."""
    circuit.add_gate("RESET", list(range(n)))
    undo = []
    basis = [rng.random() < 0.3 for _ in range(n)]
    for i in range(n):
        if basis[i]:
            circuit.add_gate("H", i)
    for _ in range(rng.randrange(1, 14)):
        pick = rng.randrange(6)
        if pick == 0:
            _noise(rng, circuit, n, tables)
        elif pick == 1 and n > 1:
            name, inverse = rng.choice(_TWO)
            a, b = rng.sample(range(n), 2)
            circuit.add_gate(name, a, b)
            undo.append((inverse, (a, b), {}))
        elif pick == 2 and q > 2:
            a, i = rng.randrange(1, q), rng.randrange(n)
            circuit.add_gate("MUL", i, a=a)
            undo.append(("MUL", (i,), {"a": pow(a, -1, q)}))
        elif pick == 3:
            circuit.add_gate("TICK")
        else:
            name, inverse = rng.choice(_ONE)
            i = rng.randrange(n)
            circuit.add_gate(name, i)
            undo.append((inverse, (i,), {}))
    _noise(rng, circuit, n, tables)
    for name, args, params in reversed(undo):
        circuit.add_gate(name, *args, **params)
        if rng.random() < 0.3:
            _noise(rng, circuit, n, tables)
    records = 0
    for i in range(n):
        # A qudit that began in |+> holds an eigenstate of X.
        circuit.add_gate("M_X" if basis[i] else "M", i)
        records += 1
        if rng.random() < 0.2:
            circuit.add_gate("M_X" if basis[i] else "M", i)
            records += 1
    return records


def random_circuit(seed, q, labels=True, tables=False):
    rng = random.Random(seed)
    n = rng.randint(1, 5)
    circuit = Circuit(n, q)
    records = 0
    for _ in range(rng.randint(1, 4)):
        here = _block(rng, circuit, n, q, tables)
        records += here
        for _ in range(rng.randint(0, 3)):
            picked = [rng.randrange(records) - records for _ in range(rng.randint(1, 4))]
            expr = " + ".join(f"rec[{k}]" if rng.random() < 0.6 else f"{rng.randrange(1, q)}*rec[{k}]" for k in picked)
            params = {"expr": expr}
            if labels and rng.random() < 0.2:
                params["label"] = f"L{rng.randrange(3)}"
            circuit.add_gate("DETECTOR" if rng.random() < 0.8 else "LOGICAL_OBSERVABLE", **params)
    return circuit


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("seed", range(150))
def test_random_circuits(q, seed):
    circuit = random_circuit(1000 * seed + q % 1000, q)
    check(circuit)
    check(circuit, merge=False)


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("seed", range(80))
def test_noise_tables(q, seed):
    circuit = random_circuit(seed + 31, q, tables=True)
    circuit = circuit + random_circuit(seed + 31, q, tables=True) * 2
    check(circuit)
    check(circuit, merge=False)


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("seed", range(100))
def test_repeated_blocks(q, seed):
    """Loops in loops, which the walk goes through round by round."""
    rng = random.Random(seed)
    inner = random_circuit(seed + 7, q)
    outer = random_circuit(seed + 7, q)
    circuit = outer + inner * rng.randint(1, 9)
    circuit = circuit * rng.randint(1, 3)
    check(circuit)


@pytest.mark.parametrize("q", [2, 3, 7])
@pytest.mark.parametrize("seed", range(60))
def test_anything(q, seed):
    """Gates in any order: most detectors are random, and then there is no model."""
    rng = random.Random(seed)
    circuit = Circuit(3, q)
    records = 0
    for _ in range(rng.randrange(40)):
        pick = rng.randrange(8)
        if pick == 0:
            circuit.add_gate(rng.choice(("M", "M_X")), rng.randrange(3))
            records += 1
        elif pick == 1:
            circuit.add_gate("RESET", rng.randrange(3))
        elif pick == 2 and records:
            circuit.add_gate("DETECTOR", expr=f"rec[-{rng.randint(1, records)}]")
        elif pick == 3:
            _noise(rng, circuit, 3)
        elif pick == 4:
            circuit.add_gate(rng.choice(_TWO)[0], *rng.sample(range(3), 2))
        else:
            circuit.add_gate(rng.choice(_ONE)[0], rng.randrange(3))
    check(circuit)


_CODES = [("repetition_code:memory", 9, 25), ("surface_code:rotated_memory_x", 3, 3), ("surface_code:rotated_memory_z", 5, 7),
          ("surface_code:unrotated_memory_z", 3, 4), ("color_code:memory_xyz", 5, 4)]


@pytest.mark.parametrize("task, d, rounds", _CODES)
@pytest.mark.parametrize("flat", [False, True])
def test_stim_codes(task, d, rounds, flat):
    stim = pytest.importorskip("stim")
    circuit = stim.Circuit.generated(task, distance=d, rounds=rounds, after_clifford_depolarization=0.001,
                                     before_round_data_depolarization=0.002, before_measure_flip_probability=0.003,
                                     after_reset_flip_probability=0.004)
    model = check(from_stim(str(circuit.flattened() if flat else circuit)))
    assert model is not None and len(model.mechanisms) > 0


@pytest.mark.parametrize("probability", [1.0, 0.8])
def test_noise_above_full_mixing(probability):
    circuit = Circuit(1, 2)
    circuit.add_gate("N1", 0, prob=probability, noise_channel="f")
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert check(circuit) is None


def test_what_the_walk_leaves_to_from_circuit():
    for build in (lambda c: c.add_gate("T", 0), lambda c: c.add_gate("DETECTOR", expr="rec[-1] * rec[-1]")):
        circuit = Circuit(1, 2)
        circuit.add_gate("M", 0)
        build(circuit)
        held = _held(circuit)
        assert error_model(held.core, held.objects) is None
    composite = Circuit(1, 4)
    held = _held(composite)
    assert error_model(held.core, held.objects) is None
