"""
The error model made from the circuit object (sdim._core_errors), against DetectorErrorModel.from_circuit: the same mechanisms
in the same order, with the same probabilities bit for bit, and None wherever from_circuit raises.
"""
import collections
import random
import signal
import time

import pytest

import sdim.circuit as sdim_circuit
from sdim import Circuit
from sdim._circuit_core import held_of
from sdim._core_errors import FoldedErrorModel, error_model
from sdim.dem import DetectorErrorModel, _held_mechanisms
from sdim.stim_io import from_stim

PRIMES = (2, 3, 5, 7, 65537, 2147483629)


@pytest.fixture(autouse=True)
def _independent_reference(monkeypatch):
    # Keep the comparison against the flat walk even on circuits eligible for folding.
    monkeypatch.setattr("sdim.dem._repeated_model", lambda circuit, merge, unread: None)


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


def check(circuit, merge=True, fold=True):
    """Both ways on the circuit. Returns the model, or None where both refuse it."""
    held = _held(circuit)
    made = error_model(held.core, held.objects, merge, fold)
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


def _carried(rng, circuit, n, q):
    """One gate that leaves every qudit in a state of the computational basis, or noise."""
    pick = rng.randrange(7)
    if pick <= 2:
        _noise(rng, circuit, n)
    elif pick == 3 and n > 1:
        circuit.add_gate(rng.choice(("CNOT", "CNOT_INV", "SWAP", "CZ")), *rng.sample(range(n), 2))
    elif pick == 4 and q > 2:
        circuit.add_gate("MUL", rng.randrange(n), a=rng.randrange(1, q))
    elif pick == 5:
        circuit.add_gate("TICK")
    else:
        circuit.add_gate(rng.choice(("X", "Z", "P", "I")), rng.randrange(n))


def loop_circuit(seed, q, nested=False):
    """
    Loops whose errors carry over from round to round: qudits that are never reset, and detectors that name records of
    earlier rounds with any coefficient. No state is ever random, so every detector is fixed without noise.
    """
    rng = random.Random(seed)
    n = rng.randint(1, 4)

    def part(records_before, at_least=0, observables=False):
        circuit = Circuit(n, q)
        records = records_before
        measured = 0
        for _ in range(rng.randrange(1, 10)):
            pick = rng.randrange(4)
            if pick == 0 or measured < at_least:
                if rng.random() < 0.3:
                    circuit.add_gate("RESET", rng.randrange(n))
                circuit.add_gate("M", rng.randrange(n))
                records += 1
                measured += 1
            else:
                _carried(rng, circuit, n, q)
            if records and rng.random() < 0.4:
                reach = min(records, rng.choice((1, 3, 8)))
                expr = " + ".join(f"{rng.randrange(1, q)}*rec[-{rng.randint(1, reach)}]" for _ in range(rng.randint(1, 3)))
                circuit.add_gate("LOGICAL_OBSERVABLE" if observables and rng.random() < 0.2 else "DETECTOR", expr=expr)
        return circuit, records - records_before

    head, before = part(0, at_least=8, observables=True)
    body, per_round = part(before)
    if nested:
        inner, inside = part(before)
        times = rng.randint(2, 40)
        body = body + inner * times
        per_round += inside * times
    rounds = rng.randint(8, 70)
    tail, _ = part(before + per_round * rounds, observables=True)
    circuit = head + body * rounds
    if rng.random() < 0.3:
        second, _ = part(before + per_round * rounds)
        circuit = circuit + second * rng.randint(8, 40)
    return circuit + tail


def check_loops(circuit):
    """check() on the folded walk and the walk of every round. Returns the noise gates that each went to."""
    check(circuit)
    check(circuit, merge=False)
    held = _held(circuit)
    walked = []
    for fold in (True, False):
        stats = {}
        error_model(held.core, held.objects, fold=fold, stats=stats)
        walked.append(stats.get("walked", 0))
    return walked


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5, 65537])
@pytest.mark.parametrize("seed", range(60))
def test_folded_loops(q, seed, nested):
    check_loops(loop_circuit(seed, q, nested))


def compared_circuit(seed, q):
    """A memory circuit: every round measures the same qudits, and each detector takes a record minus the one a round back."""
    rng = random.Random(seed)
    n = rng.randint(1, 4)
    measured = [rng.randrange(n) for _ in range(rng.randint(1, 4))]
    m = len(measured)
    head, body = Circuit(n, q), Circuit(n, q)
    for qudit in measured:
        head.add_gate("M", qudit)
    for qudit in measured:
        for _ in range(rng.randrange(4)):
            _carried(rng, body, n, q)
        body.add_gate("RESET", qudit) if rng.random() < 0.3 else None
        body.add_gate("M", qudit)
    for i in range(m):
        body.add_gate("DETECTOR", expr=f"rec[-{i + 1}] + {q - 1}*rec[-{i + 1 + m}]")
    tail = Circuit(n, q)
    for qudit in measured:
        tail.add_gate("M", qudit)
    tail.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] + rec[-{m + 1}]")
    return head + body * rng.randint(8, 200) + tail


@pytest.mark.parametrize("q", [2, 3, 5, 2147483629])
def test_loops_are_folded(q):
    folded = 0
    for seed in range(100):
        walked = check_loops(compared_circuit(seed, q))
        folded += walked[0] < walked[1] or walked[1] == 0
    assert folded >= 80


@pytest.mark.parametrize("task, d", [("repetition_code:memory", 5), ("surface_code:rotated_memory_x", 3),
                                     ("surface_code:unrotated_memory_z", 3), ("color_code:memory_xyz", 3)])
def test_folded_stim_codes(task, d):
    stim = pytest.importorskip("stim")
    walked = []
    for rounds in (50, 200):
        circuit = stim.Circuit.generated(task, distance=d, rounds=rounds, after_clifford_depolarization=0.001,
                                         before_measure_flip_probability=0.003)
        walked.append(check_loops(from_stim(str(circuit))))
    assert walked[0][0] == walked[1][0] > 0
    assert walked[1][1] > 3 * walked[1][0]


def _long_loop(rounds, table):
    circuit = Circuit(1, 2)
    body = Circuit(1, 2)
    body.add_gate("N1", 0, **table)
    body.add_gate("M", 0)
    body.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    circuit.add_gate("M", 0)
    return circuit + body * rounds


@pytest.mark.parametrize("table", [{"pauli_probs": {"X": 0.001}}, {"prob": 0.001, "noise_channel": "f"}])
def test_folded_model_of_a_long_loop_is_small(table):
    """A loop of 2**24 rounds, with a table or without, is walked and kept in a few passes."""
    _held(Circuit(1, 2))     # skips before the loop is built, which without the extension is a list of all its rounds
    held = _held(_long_loop(2 ** 24, table))
    folded = FoldedErrorModel.from_core(held.core, held.objects)
    assert folded.walked < 10 and folded.nbytes < 65536
    (passes, detectors, gates, inner), = folded.blocks
    assert passes * detectors >= 2 ** 24 - 10 and gates >= 1 and inner == ()
    short = _held(_long_loop(100, table))
    small = FoldedErrorModel.from_core(short.core, short.objects)
    assert small.walked == folded.walked
    _same_mechanisms(small.unroll(), DetectorErrorModel.from_circuit(_long_loop(100, table)))


def test_a_loop_too_long_to_write_out_is_still_folded():
    """2**30 operations: kept folded, not written out. A loop whose rounds differ that long is refused."""
    _held(Circuit(1, 2))     # skips before the loop is built, which without the extension is a list of all its rounds
    held = _held(_long_loop(2 ** 29, {"prob": 0.001, "noise_channel": "f"}))
    folded = FoldedErrorModel.from_core(held.core, held.objects)
    assert folded.walked < 10
    with pytest.raises(ValueError, match="line_sections"):
        folded.unroll()
    assert FoldedErrorModel.from_core(held.core, held.objects, fold=False) is None


def _far_observable(rounds):
    """An observable behind the loop that names a record in front of it, which waits through every round."""
    circuit, body, tail = Circuit(1, 2), Circuit(1, 2), Circuit(1, 2)
    circuit.add_gate("M", 0)
    body.add_gate("N1", 0, prob=0.001, noise_channel="f")
    body.add_gate("M", 0)
    body.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    tail.add_gate("M", 0)
    tail.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] + rec[-{rounds + 2}]")
    return circuit + body * rounds + tail


def _many_qudits(rounds, n=20000):
    """A loop whose rounds differ only at the last of many qudits."""
    circuit, body = Circuit(n, 2), Circuit(n, 2)
    body.add_gate("N1", n - 1, prob=0.001, noise_channel="f")
    body.add_gate("M", n - 1)
    body.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    circuit.add_gate("M", n - 1)
    circuit = circuit + body * rounds
    circuit.add_gate("M", n - 1)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit


@pytest.mark.parametrize("build", [_far_observable, _many_qudits])
def test_the_search_for_alike_rounds_is_bounded_by_the_walk(build):
    """Where comparing states costs far more than walking, the walk stops comparing."""
    circuit = build(20000)
    held = _held(circuit)
    folded = FoldedErrorModel.from_core(held.core, held.objects)
    compared, steps = folded.search_cost
    assert compared <= 8 * steps + 64 * (2 * circuit.num_qudits + 1024) + 2 * circuit.num_qudits + 20004
    _same_mechanisms(folded.unroll(), DetectorErrorModel.from_circuit(circuit))


@pytest.mark.parametrize("lookback", [3 * 10 ** 9, 10 ** 23])
def test_a_far_lookback_is_refused_without_an_error(lookback):
    circuit = Circuit(1, 2)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr=f"rec[-{lookback}]")
    assert check(circuit) is None


def test_the_search_counts_the_entries_that_it_compares():
    """Many observables on one qudit make each comparison long, so few rounds are compared before the walk gives up."""
    observables, rounds = 20000, 2000
    circuit, body = Circuit(2, 2147483647), Circuit(2, 2147483647)
    body.add_gate("N1", 1, prob=0.001, noise_channel="f")
    body.add_gate("MUL", 1, a=7)
    circuit = body * rounds
    circuit.add_gate("M", 1)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("M", 0)
    for _ in range(observables):
        circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    held = _held(circuit)
    compared, steps = FoldedErrorModel.from_core(held.core, held.objects).search_cost
    # Without the entries in the count it would be under a tenth of the entries of the one large map.
    assert observables <= compared <= 16 * (steps + observables) + 10 ** 5


_FAR = [2 ** 31 - 1, 2 ** 31, 2 ** 32 + 1, 2 ** 63 - 1, 2 ** 63, 2 ** 64 + 1]
_TEXTS = ([f"rec[-{k}]" for k in _FAR] + [f"rec[{k}]" for k in _FAR] + [f"{k}*rec[-1]" for k in _FAR] +
          [f"rec[-1] + rec[-{k}] + rec[-{k}]" for k in _FAR] + [f"rec[-{k}] - rec[-{k}]" for k in _FAR] +
          ["rec[-0]", "rec[0] + rec[0]", "rec[-1] - rec[-1]", "-rec[-1]", "- 3*rec[-1] + rec[-1]*3", "rec[--1]", "rec[+1]",
           "rec[-1] + rec[0]", "-1*rec[-2]", "rec[-1]*-1", "1" * 5000 + "*rec[-1]", "rec[-" + "1" * 5000 + "]"])


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("expr", _TEXTS, ids=lambda t: t[:40])
def test_awkward_detector_texts(expr, q):
    """Numbers past the ends of 32 and 64 bits and odd signs: the model of `from_circuit`, or None where that raises."""
    circuit = Circuit(1, q)
    circuit.add_gate("N1", 0, prob=0.01, noise_channel="f")
    circuit.add_gate("M", 0)
    circuit.add_gate("M", 0)
    try:
        circuit.add_gate("DETECTOR", expr=expr)
    except (ValueError, IndexError, OverflowError):
        return
    held = _held(circuit)
    made = error_model(held.core, held.objects)
    try:
        expected = DetectorErrorModel.from_circuit(circuit)
    except Exception:       # whatever from_circuit raises, the walk gives None
        assert made is None
        return
    if made is not None:
        _same_mechanisms(made, expected)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_a_signal_stops_the_walk():
    """A handler that raises, as Ctrl+C does, is seen while the walk runs and not only after it."""
    held = _held(_long_loop(2 ** 21, {"prob": 0.001, "noise_channel": "f"}))

    def walk():
        start = time.perf_counter()
        FoldedErrorModel.from_core(held.core, held.objects, fold=False)
        return time.perf_counter() - start

    whole = walk()

    def stop(*_):
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGALRM, stop)
    try:
        start = time.perf_counter()
        signal.setitimer(signal.ITIMER_REAL, whole / 10)
        with pytest.raises(KeyboardInterrupt):
            walk()
        assert time.perf_counter() - start < whole / 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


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


@pytest.mark.parametrize("join", [lambda c: c + c, lambda c: c * 100, lambda c: c + c.copy()])
@pytest.mark.parametrize("arrays", [False, True])
def test_lines_of_one_stim_observable(join, arrays, monkeypatch):
    """
    Joined circuits from Stim text can write one observable in several lines. The object does not hold their index, so
    the model of the circuit is either refused or that of `from_circuit`, which has one column for the observable.
    """
    _held(Circuit(1, 2))     # skips without the extension
    if arrays:
        monkeypatch.setattr(sdim_circuit, "_SMALL_CALLS", -1)    # joins of small circuits share arrays too
    circuit = join(from_stim("X_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\nDETECTOR rec[-1]"))
    folded = FoldedErrorModel.from_circuit(circuit)
    expected = DetectorErrorModel.from_circuit(circuit)
    if folded is not None:
        made = folded.unroll()
        assert made.num_observables == expected.num_observables
        _same_mechanisms(made, expected)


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


# A circuit, and the circuits made from it that share its instructions, as in test_shared_edits.py.
_JOINS = {
    "copy": lambda a: (a, a.copy()),
    "copy of a product": lambda a: (lambda x: (x, x * 1))(a * 50),
    "add": lambda a: (a, a + a),
    "iadd": lambda a: (a, _added_to_itself(a)),
    "mul": lambda a: (a, a * 3),
}


def _added_to_itself(a):
    out = a.copy()
    out += a
    return out


@pytest.mark.parametrize("join", _JOINS)
@pytest.mark.parametrize("q", (2, 3, 5))
def test_a_changed_shared_instruction_counts(q, join, monkeypatch):
    """The reviewer's cases of a changed instruction: noise, a qudit and a gate, in each circuit that shares them."""
    monkeypatch.setattr(sdim_circuit, "_SMALL_CALLS", -1)

    def body():
        circuit = Circuit(2, q)
        circuit.add_gate("I", 1)
        circuit.add_gate("N1", 0, prob=0.1, noise_channel="f")
        circuit.add_gate("X", 0)
        circuit.add_gate("M", 0)
        circuit.add_gate("RESET", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        return circuit

    hadamard = Circuit(1, q)
    hadamard.add_gate("H", 0)
    gate = hadamard.operations[0]
    for what in ("prob", "qudit", "gate"):
        for compiled_before in (False, True):
            for first in (0, 1):
                pair = _JOINS[join](body())
                if compiled_before:
                    for circuit in pair:
                        check(circuit)
                before = str(DetectorErrorModel.from_circuit(pair[first])) if compiled_before else None
                if what == "prob":
                    pair[first].operations[1].params["prob"] = 0.4
                elif what == "qudit":
                    pair[first].operations[1].qudit_index = 1
                else:
                    op = pair[first].operations[2]
                    op.gate_id, op.gate_name, op.name = gate.gate_id, gate.gate_name, gate.name
                for circuit in (pair[1 - first], pair[first]):
                    check(circuit)
                if before is not None and what != "gate":
                    assert str(DetectorErrorModel.from_circuit(pair[first])) != before


def _lines(model, shift=0):
    """The mechanisms of a model as sortable values, detectors moved by `shift`, probabilities bit for bit."""
    n = model.num_detectors
    return [(tuple(tuple(sorted((t + shift if t < n else t, c) for t, c in g.items())) for g in m.generators),
             m.probability.hex(), m.table is not None) for m in model.mechanisms]


def _added_up(sections):
    """The lines that line_sections() stands for, with every pass of every block written out."""
    out = collections.Counter()
    for part in sections:
        if isinstance(part, DetectorErrorModel):
            out.update(_lines(part))
            continue
        for p in range(part.count):
            out.update(_lines(part.lines, p * part.shift))
    return out


def _memory_blocks(seed, q, tables=False):
    """
    One or two loops of rounds that measure some qudits and compare with the round before. Returns the circuit that has
    `counts` rounds in its loops, and counts to start from.
    """
    rng = random.Random(seed)
    n = rng.randint(1, 5)

    def noisy(circuit):
        for _ in range(rng.randrange(4)):
            _noise(rng, circuit, n, tables) if rng.random() < 0.7 else _carried(rng, circuit, n, q)

    def block():
        measured = [rng.randrange(n) for _ in range(rng.randint(1, 3))]
        width = len(measured)
        head, body = Circuit(n, q), Circuit(n, q)
        for qudit in measured:
            head.add_gate("RESET", qudit)
            head.add_gate("M", qudit)
        for qudit in measured:
            noisy(body)
            if rng.random() < 0.4:
                body.add_gate("RESET", qudit)
            body.add_gate("M", qudit)
        for i in range(width):
            body.add_gate("DETECTOR", expr=f"rec[-{i + 1}] + {q - 1}*rec[-{i + 1 + width}]")
        if rng.random() < 0.4:
            noisy(body)
        return head, body

    parts = [block() for _ in range(rng.choice((1, 1, 2)))]
    tail = Circuit(n, q)
    for qudit in range(n):
        tail.add_gate("M", qudit)
    tail.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] + rec[-{n + 1}]")

    def made(counts):
        out = None
        for (head, body), k in zip(parts, counts):
            out = head + body * k if out is None else out + head + body * k
        return out + tail

    return made, [rng.choice((8, 9, 12, 13, 17, 30, 64, 200)) for _ in parts]


def _check_sections(circuit):
    """line_sections() adds up to the lines of from_circuit. Returns the folded model and whether a block repeats."""
    _held(circuit)
    folded = FoldedErrorModel.from_circuit(circuit)
    assert folded is not None
    sections = folded.line_sections()
    expected = DetectorErrorModel.from_circuit(circuit)
    assert sections[0].num_detectors == expected.num_detectors
    assert _added_up(sections) == collections.Counter(_lines(expected))
    return folded, any(part.count > 1 for part in sections[1::2])


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_line_sections_add_up(q, tables):
    repeated = 0
    for seed in range(25):
        made, counts = _memory_blocks(seed, q, tables)
        repeated += _check_sections(made(counts))[1]
    assert repeated >= 10


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5, 65537])
def test_line_sections_of_loops_that_carry_errors(q, nested):
    for seed in range(40):
        _check_sections(loop_circuit(seed, q, nested))
        _check_sections(compared_circuit(seed, q))


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_with_passes(q):
    """A block with k passes is the model of the circuit with that many rounds, lines in order."""
    checked = 0
    for seed in range(12):
        made, counts = _memory_blocks(seed, q)
        _held(Circuit(1, 2))
        folded = FoldedErrorModel.from_circuit(made(counts))
        if not folded.blocks or len(counts) != len(folded.blocks):
            continue
        for block, (count, *_) in enumerate(folded.blocks):
            for k in (1, 2, 3, count, count + 1, 12, 13):
                # A block's pass can be several rounds of its loop.
                expected = [str(DetectorErrorModel.from_circuit(made(counts[:block] + [n] + counts[block + 1:])))
                            for n in (counts[block] + (k - count) * period for period in range(1, 5)) if n >= 1]
                assert str(folded.with_passes(block, k)) in expected
                checked += 1
    assert checked >= 20


def test_with_passes_refuses_what_is_no_block():
    _held(Circuit(1, 2))     # skips without the extension
    folded = FoldedErrorModel.from_circuit(compared_circuit(1, 3))
    with pytest.raises(IndexError):
        folded.with_passes(len(folded.blocks), 2)
    with pytest.raises(ValueError, match="at least one pass"):
        folded.with_passes(0, 0)


def _detecting(model):
    """The lines with a detector, each as (lowest detector, the line), observables counted from the last detector."""
    n = model.num_detectors
    out = collections.Counter()
    for m in model.mechanisms:
        gens = tuple(tuple(sorted(((0, t, c) if t < n else (1, t - n, c)) for t, c in g.items())) for g in m.generators)
        low = min((t for g in gens for kind, t, _ in g if kind == 0), default=None)
        if low is not None:
            out[low, gens, m.probability.hex()] += 1
    return out


def _moved_line(line, s):
    low, gens, p = line
    return low + s, tuple(tuple((kind, t + s if kind == 0 else t, c) for kind, t, c in g) for g in gens), p


def _passes_that_repeat(models, s):
    """
    Whether one threshold splits every model of `models`, of k, k + 1, ... passes, such that the next one has the lines
    below it as they are, the others moved by `s`, and the same s detectors' worth of lines at it.
    """
    for t in range(models[0].num_detectors + 1):
        added = []
        for small, large in zip(models, models[1:]):
            kept = collections.Counter()
            for line, count in _detecting(small).items():
                kept[line if line[0] < t else _moved_line(line, s)] += count
            large = _detecting(large)
            if kept - large or any(not t <= line[0] < t + s for line in large - kept):
                break
            added.append(large - kept)
        else:
            if all(each == added[0] for each in added):
                return True
    return False


@pytest.mark.parametrize("q", [2, 3, 5, 2147483629])
def test_passes_repeat_from_the_span_on(q):
    """The law of native/core-error-model.md, "Lines across the border of a pass"."""
    checked = 0
    for seed in range(30):
        made, _ = _memory_blocks(seed, q)
        _held(Circuit(1, 2))     # skips without the extension
        for circuit in (made([40, 30]), compared_circuit(seed, q), loop_circuit(seed, q)):
            folded = FoldedErrorModel.from_circuit(circuit)
            for block, ((_, s, *_), span) in enumerate(zip(folded.blocks, folded.spans)):
                assert s or not span
                if not s or span > 12:
                    continue
                models = [folded.with_passes(block, max(span, 1) + i) for i in range(4)]
                assert [m.num_detectors - models[0].num_detectors for m in models] == [0, s, 2 * s, 3 * s]
                assert _passes_that_repeat(models, s)
                checked += 1
    assert checked >= 30


def _chain(seed, q, nested):
    """
    Rounds that move the qudits along a chain, so that an error is measured several rounds after it happens. Returns the
    circuit with `rounds` rounds, some of which have a first and a last round that differ from the others.
    """
    rng = random.Random(seed)
    n = rng.randint(3, 9)
    chain = rng.sample(range(n), rng.randint(2, n))
    head, body, inner, first, last, tail = (Circuit(n, q) for _ in range(6))
    # SWAPs in the order of the chain take a value to its end in one round, and then back by one place a round. So where
    # the noise and the measurement are decides how many rounds pass between them: none in half of the circuits.
    far = rng.random() < 0.5
    if far:
        chain = rng.sample(range(n), n)
    source, probe = (rng.choice(chain), rng.choice(chain)) if far else (chain[0], chain[-1])

    def noisy(circuit, qudit):
        if far:
            circuit.add_gate("N1", source, prob=0.01, channel="f")
            return
        pick = rng.randrange(3)
        if pick == 0:
            circuit.add_gate("N1", qudit, prob=0.01, channel="f")
        elif pick == 1:
            circuit.add_gate("N1", qudit, prob=0.02, channel="d")
        else:
            circuit.add_gate("N2", qudit, (qudit + 1) % n, prob=0.015)

    def round_(circuit, extra=0):
        for a, b in zip(chain, chain[1:]):
            circuit.add_gate("SWAP" if far or rng.random() < 0.85 else "CNOT", a, b)
        for _ in range(rng.randint(1, 2) + extra):
            noisy(circuit, chain[0] if rng.random() < 0.7 else rng.randrange(n))
        circuit.add_gate("M", probe)
        if far or rng.random() < 0.7:
            circuit.add_gate("RESET", probe)
        back = rng.randint(1, 2)
        circuit.add_gate("DETECTOR", expr=f"rec[-1] + {rng.randrange(1, q)}*rec[-{1 + back}]")

    # An error from in front of the loop that arrives rounds later has the detectors of a line of a later round.
    for qudit in rng.sample(chain, rng.randint(1, len(chain))):
        head.add_gate("N1", qudit, prob=0.2, channel="f")
    for i in range(4):
        head.add_gate("M", i % n)
    round_(body)
    if nested:
        round_(inner)
    round_(first, 1)
    round_(last, 1)
    # Without a measurement behind the loop, what is still on its way at the end is never seen.
    if rng.random() < 0.5:
        for qudit in chain:
            tail.add_gate("M", qudit)
        tail.add_gate("DETECTOR", expr="rec[-1]")
        tail.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-{rng.randint(1, len(chain))}]")
    times, ends = rng.choice((2, 9, 12)), rng.random() < 0.3

    def made(rounds):
        loop = body + inner * times if nested else body
        out = head + first if ends else head
        out = out + loop * rounds
        return (out + last if ends else out) + tail

    return made


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_line_sections_of_every_number_of_rounds(q, nested):
    """From one round to well past where the walk starts to skip, errors reaching up to eight rounds ahead."""
    _held(Circuit(1, 2))     # skips without the extension
    far = folded_at_all = 0
    for seed in range(24 if nested else 40):
        made = _chain(seed, q, nested)
        for rounds in range(1, 25 if nested else 41):
            folded, repeats = _check_sections(made(rounds))
            folded_at_all += repeats
            far = max(far, *folded.spans, 0)
    assert far >= 5 and folded_at_all >= 20


def test_line_sections_of_errors_that_travel_for_many_rounds():
    """Eight written passes don't show that a line repeats where an error is measured seven rounds later."""
    _held(Circuit(1, 2))     # skips before the loop is built, which without the extension is a list of all its rounds
    head, body = Circuit(20, 2), Circuit(20, 2)
    head.add_gate("N2", 13, 17, prob=0.01)
    head.add_gate("N1", 18, prob=0.2, channel="f")
    for qudit in (1, 18, 0, 16, 3, 16, 9):
        head.add_gate("M", qudit)
    for qudit in (14, 15, 16, 17):
        body.add_gate("SWAP", qudit, qudit + 1)
    body.add_gate("N1", 14, prob=0.001, channel="f")
    body.add_gate("M", 14)
    body.add_gate("RESET", 14)
    body.add_gate("DETECTOR", expr="rec[-3] + rec[-1]")
    folded, _ = _check_sections(head + body * 200)
    assert folded.spans == (7,) and folded.line_sections()[1].count == 186
    assert len(folded.line_sections()[1].lines.mechanisms) > 0


@pytest.mark.parametrize("q", [2, 3])
def test_passes_repeat_beyond_a_span_of_twelve(q):
    """Sixteen qudits in a chain, so an error reaches further than the passes a folded decoder takes by itself."""
    _held(Circuit(1, 2))     # skips without the extension
    head, body, tail = Circuit(16, q), Circuit(16, q), Circuit(16, q)
    head.add_gate("N1", 7, prob=0.2, channel="f")
    head.add_gate("M", 0)
    for qudit in range(15):
        body.add_gate("SWAP", qudit, qudit + 1)
    body.add_gate("N1", 0, prob=0.01, channel="f")
    body.add_gate("M", 0)
    body.add_gate("RESET", 0)
    body.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    tail.add_gate("M", 1)
    folded, repeats = _check_sections(head + body * 100 + tail)
    span = folded.spans[0]
    assert repeats and span > 12
    assert _passes_that_repeat([folded.with_passes(0, span + i) for i in range(4)], folded.blocks[0][1])


def _needs_part(part):
    """A loop of 20 rounds that the walk folds wrongly, or refuses, if it leaves `part` of a state uncompared."""
    q = 5
    head, body, tail = Circuit(2, q), Circuit(2, q), Circuit(2, q)

    def noise(qudit):
        body.add_gate("N1", qudit, prob=0.01, channel="f")

    def detector(expr):
        tail.add_gate("DETECTOR", expr=expr)

    if part in (1, 2):              # two qudits change places
        body.add_gate("SWAP", 0, 1)
        noise(0)
        tail.add_gate("M", 0)
        tail.add_gate("M", 1)
        add = "DETECTOR" if part == 1 else "LOGICAL_OBSERVABLE"
        tail.add_gate(add, expr="rec[-2]")
        tail.add_gate(add, expr="rec[-1]")
    elif part == 4:                 # one coefficient of a mechanism of two qudits doubles from round to round
        body.add_gate("MUL", 0, a=2)
        body.add_gate("N2", 0, 1, prob=0.01)
        tail.add_gate("M", 0)
        tail.add_gate("M", 1)
        tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
        tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    elif part == 8:                 # a record that waits lies further back after each round
        noise(0)
        body.add_gate("M", 0)
        detector("rec[-3]")
    else:                           # the detector behind that reads the last round's record breaks the pattern
        head.add_gate("M", 0)
        body.add_gate("RESET", 0)
        if part == 16:
            noise(0)
        else:                       # of rank 2, so that the coefficient of its detector stays in the mechanism
            body.add_gate("N2", 0, 1, prob=0.01)
        body.add_gate("M", 0)
        body.add_gate("DETECTOR", expr="rec[-2]")
        if part == 16:              # without the reset, errors on qudit 1 reach a detector behind the loop for ever
            tail.add_gate("RESET", 1)
        tail.add_gate("M", 1)
        if part == 16:
            detector("rec[-1]")
            detector("rec[-2]")
        else:
            tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
            detector("2*rec[-2]")
    return head + body * 20 + tail


@pytest.mark.parametrize("part", [1, 2, 4, 8, 16, 32])
def test_every_part_of_a_state_is_needed(part):
    _held(Circuit(1, 2))     # skips before the loop is built, which without the extension is a list of all its rounds
    circuit = _needs_part(part)
    held = _held(circuit)
    expected = str(DetectorErrorModel.from_circuit(circuit))
    folded = FoldedErrorModel.from_core(held.core, held.objects)
    assert folded.walked < 20 and str(folded.unroll()) == expected
    broken = FoldedErrorModel.from_core(held.core, held.objects, uncompared=part)
    assert broken is None or str(broken.unroll()) != expected


@pytest.mark.parametrize("q", [2, 3, 2147483629])
def test_sections_of_2_to_40_rounds(q):
    """Against the sections at 200 rounds: the same lines, more passes, and the lines behind moved along."""
    found = 0
    for seed in range(20):
        made, counts = _memory_blocks(seed, q)
        if len(counts) != 1:
            continue
        _held(Circuit(1, 2))
        short = FoldedErrorModel.from_circuit(made([200]))
        if len(short.blocks) != 1:
            continue
        long = FoldedErrorModel.from_circuit(made([2 ** 40]))
        a, b = short.line_sections(), long.line_sections()
        period = (2 ** 40 - 200) // (b[1].count - a[1].count)
        assert (b[1].count - a[1].count) * period == 2 ** 40 - 200 and b[1].shift == a[1].shift
        moved = (b[1].count - a[1].count) * a[1].shift
        assert b[0].num_detectors == a[0].num_detectors + moved
        for before, after, shift in ((a[0], b[0], 0), (a[1].lines, b[1].lines, 0), (a[2], b[2], moved)):
            n = before.num_detectors
            expected = collections.Counter(
                (tuple(tuple((t + shift if t < n else t - n + after.num_detectors, c) for t, c in g) for g in gens), p, tb)
                for gens, p, tb in _lines(before))
            got = collections.Counter(_lines(after))
            # A line of observables alone carries the errors of every round, so its probability moves with their number.

            def alone(lines):
                return collections.Counter((g, tb) for (g, _, tb), count in lines.items() for _ in range(count))

            assert alone(got) == alone(expected)
            assert all(p == q_ for (g, p, _), (_, q_, _) in zip(sorted(got), sorted(expected))
                       if any(t < after.num_detectors for gen in g for t, _ in gen))
        found += 1
    assert found >= 8


def test_errors_of_every_round_on_one_observable():
    """An error that only the observable sees, in each of 2**40 rounds, is one line that has mixed fully."""
    circuit, body, tail = Circuit(2, 2), Circuit(2, 2), Circuit(2, 2)
    circuit.add_gate("M", 0)
    body.add_gate("N1", 1, prob=0.001, noise_channel="f")
    body.add_gate("N1", 0, prob=0.001, noise_channel="f")
    body.add_gate("M", 0)
    body.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    tail.add_gate("M", 1)
    tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    _held(Circuit(1, 2))
    for rounds in (50, 2 ** 40):
        sections = FoldedErrorModel.from_circuit(circuit + body * rounds + tail).line_sections()
        alone = [m for part in sections[::2] for m in part.mechanisms
                 if all(t >= part.num_detectors for g in m.generators for t in g)]
        assert len(alone) == 1
        assert alone[0].probability == pytest.approx(1 - 0.998 ** rounds, rel=1e-12)


def _long_stim(task, d, rounds):
    """A generated Stim circuit of many rounds, its loop built here: from_stim writes short loops out and refuses these."""
    stim = pytest.importorskip("stim")
    noise = dict(before_round_data_depolarization=0.001, before_measure_flip_probability=0.002,
                 after_reset_flip_probability=0.0015)
    made = stim.Circuit.generated(task, distance=d, rounds=rounds, **noise)
    short = [from_stim(str(stim.Circuit.generated(task, distance=d, rounds=r, **noise).flattened())) for r in (3, 4)]
    x, y = (list(c.operations) for c in short)
    size = len(y) - len(x)

    def same(u, v):
        return [str(o) for o in u] == [str(o) for o in v]

    at = next(i for i in range(len(x), -1, -1) if same(y, x[:i] + y[i:i + size] + x[i:]))

    def part(ops):
        out = Circuit(short[0].num_qudits, 2)
        for o in ops:
            out.add_gate(short[0].gate_data.get_gate_name(o.gate_id), o.qudit_index, o.target_index, **(o.params or {}))
        return out

    _held(Circuit(1, 2))
    return made, part(x[:at]) + part(y[at:at + size]) * (rounds - 3) + part(x[at:])


def _stim_window(dem, lo, hi):
    """{(detectors, observables): probability} of the errors of a folded Stim model whose first detector is in [lo, hi)."""
    out = {}

    def measure(block):
        """(how far the block shifts the detectors, one past the last detector it names)."""
        at = top = 0
        for i in block:
            if i.type == "repeat":
                step, reach = measure(i.body_copy())
                top = max(top, at + step * (i.repeat_count - 1) + reach)
                at += step * i.repeat_count
            elif i.type == "shift_detectors":
                at += i.targets_copy()[0]
            elif i.type == "error":
                top = max([top] + [at + t.val + 1 for t in i.targets_copy() if t.is_relative_detector_id()])
        return at, top

    def walk(block, at):
        for i in block:
            if i.type == "repeat":
                body = i.body_copy()
                step, reach = measure(body)
                for k in range(max(0, (lo - at - reach) // step), min(i.repeat_count, (hi - at) // step + 1)):
                    walk(body, at + k * step)
                at += step * i.repeat_count
            elif i.type == "shift_detectors":
                at += i.targets_copy()[0]
            elif i.type == "error":
                det = tuple(sorted(at + t.val for t in i.targets_copy() if t.is_relative_detector_id()))
                obs = tuple(sorted(t.val for t in i.targets_copy() if t.is_logical_observable_id()))
                if det and lo <= det[0] < hi:
                    p, before = i.args_copy()[0], out.get((det, obs), 0.0)
                    out[det, obs] = before * (1 - p) + p * (1 - before)
        return at

    walk(dem, 0)
    return out


def _sections_window(sections, lo, hi):
    """The same of line_sections() at q=2, where a mechanism of rank r is 2**r - 1 of Stim's independent errors."""
    out, n = {}, sections[0].num_detectors

    def add(mechanism, shift):
        generators = [({t + shift for t in g if t < n}, {t - n for t in g if t >= n}) for g in mechanism.generators]
        rank = len(generators)
        p = (1 - (1 - mechanism.probability) ** (1 / 2 ** (rank - 1))) / 2
        for mask in range(1, 2 ** rank):
            det, obs = set(), set()
            for k in range(rank):
                if mask >> k & 1:
                    det ^= generators[k][0]
                    obs ^= generators[k][1]
            key = tuple(sorted(det)), tuple(sorted(obs))
            if key[0] and lo <= key[0][0] < hi:
                before = out.get(key, 0.0)
                out[key] = before * (1 - p) + p * (1 - before)

    for part in sections:
        if isinstance(part, DetectorErrorModel):
            for mechanism in part.mechanisms:
                add(mechanism, 0)
            continue
        for mechanism in part.lines.mechanisms:
            det = [t for g in mechanism.generators for t in g if t < n]
            first = max(0, (lo - max(det)) // part.shift)
            for k in range(first, min(part.count, (hi - min(det)) // part.shift + 1)):
                add(mechanism, k * part.shift)
    return out


@pytest.mark.parametrize("rounds", [200, 2 ** 40])
@pytest.mark.parametrize("task, d", [("repetition_code:memory", 3), ("repetition_code:memory", 9),
                                     ("surface_code:rotated_memory_z", 3), ("surface_code:rotated_memory_x", 5)])
def test_sections_of_stim_codes(task, d, rounds):
    made, circuit = _long_stim(task, d, rounds)
    sections = FoldedErrorModel.from_circuit(circuit).line_sections()
    dem = made.detector_error_model()
    n = sections[0].num_detectors
    assert n == dem.num_detectors and sections[1].count > rounds - 20
    for lo in (0, 37, n // 3, n // 2 + 11, n - 80):
        ours, theirs = _sections_window(sections, lo, lo + 60), _stim_window(dem, lo, lo + 60)
        assert set(ours) == set(theirs)
        assert all(ours[key] == pytest.approx(theirs[key], rel=1e-12) for key in ours)


def test_a_long_loop_that_never_repeats_is_given_up():
    """Its sets grow to the square of the rounds, so it is refused long before it has used much memory."""
    _held(Circuit(1, 2))
    made, _ = _memory_blocks(18, 2147483629)
    assert FoldedErrorModel.from_circuit(made([200])).blocks == ()
    assert FoldedErrorModel.from_circuit(made([2 ** 40])) is None
