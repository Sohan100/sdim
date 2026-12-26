"""Records of dense circuits at composite q from frames with fills, on the fixed shot of sdim._prime_powers.least_outcomes."""

import contextlib
import copy
import itertools
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _streams
from sdim import _measurement_records as records
from sdim import _measurement_records_kernel as kernel
from sdim._circuit_core import composite_reference
from sdim._prime_powers import seeded_outcomes
from sdim.program import SimulationOptions
from sdim.tableau._draws import with_chosen_outcomes

from ._statevector import record_law
from .test_composite_records import small_circuit
from .test_measurement_records import assert_close, chi_squared, ladder_circuit, layered_circuit, seeded

NATIVE = _backend._native() is not None


def backend(native):
    return contextlib.nullcontext() if native else _backend._without_native()


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    for name in ("EVENTS", "COMPOSITE", "FRAMES"):
        monkeypatch.setattr(_streams, name, True)


def dense_circuit(q, n, noise=0.05):
    rng, circuit = random.Random(1), Circuit(n, q)
    circuit.add_gates("H", list(range(0, n, 2)))
    for _ in range(5 * n):
        circuit.add_gate("CNOT", *rng.sample(range(n), 2))
    for _ in range(2):
        if noise:
            circuit.add_gates("N1", list(range(n)), noise_channel="d", prob=noise)
        circuit.add_gates("M", list(range(n)))
    for a in range(n):
        circuit.add_gate("DETECTOR", expr=f"rec[{a - n}] - rec[{a - 2 * n}]")
    return circuit


@pytest.mark.parametrize("q", (4, 6, 8, 9, 12, 36))
def test_whole_records_have_the_exact_law(q, monkeypatch):
    monkeypatch.setattr(records, "record_sampler", lambda *args, **kwargs: None)
    shots, total, freedom = 40_000, 0.0, 0
    for seed in range(20):
        circuit, twin = small_circuit(q, seed)
        try:
            law = record_law(twin, max_branches=20_000, any_dimension=True)
        except ValueError:
            continue
        if len(law) > shots // 10:
            continue
        seeded(3000 + seed)
        rows = Program(circuit).sample_measurements(shots)
        place = {record: i for i, record in enumerate(law)}
        found, counts = np.unique(rows, axis=0, return_counts=True)
        full = np.zeros(len(law))
        full[[place[tuple(row)] for row in found.tolist()]] = counts        # every record that comes up is possible
        one, own = chi_squared(full, shots * np.array(list(law.values())))
        assert_close(one, own, seed)
        total, freedom = total + one, freedom + own
    assert freedom > 200
    assert_close(total, freedom)


@pytest.mark.parametrize("native", (True, False) if NATIVE else (False,))
@pytest.mark.parametrize("q", (4, 6, 9, 15, 36, 1000))
def test_all_calls_have_the_same_shots(q, native, monkeypatch):
    n = 150 if native else 80
    circuit = dense_circuit(q, n)
    # A lower limit, so that fewer qudits are enough.
    monkeypatch.setattr(records, "_MOST_FOR_A_RECORD", 1)
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ((1 << 31, 0),))
    with backend(native):
        assert records.plan_of([circuit], n, q, use_native=native, tell=True) is records.STOPPED
        seeded(3)
        program = Program(circuit)
        rows = program.sample_measurements(6)
        wanted = (rows[:, n:] - rows[:, :n]) % q
        seeded(3)
        detectors, _ = Program(circuit).sample_detectors(6)
        assert detectors.any() and np.array_equal(detectors, wanted)
        seeded(3)
        results, values = Program(circuit).simulate(shots=7, raw_detector_output=True)
        assert np.array_equal(np.asarray(values[0]).T[-6:], wanted)
        shots = np.array([[[one.measurement_value for one in shot] for shot in rounds] for rounds in results])
        assert np.array_equal(shots[:, :, 1:].transpose(2, 1, 0).reshape(6, -1), rows)
        for calls in (1, 4, 6):         # a later call, on the kept plan, and a shorter one
            seeded(3)
            assert np.array_equal(program.sample_measurements(calls), rows[:calls])


@pytest.mark.parametrize("q", (6, 9))
def test_every_backend_gives_the_same_rows(q, monkeypatch):
    if not NATIVE:
        pytest.skip("needs the extension")
    monkeypatch.setattr(records, "record_sampler", lambda *args, **kwargs: None)
    circuit, rows = dense_circuit(q, 30), []
    for native in (True, False):
        with backend(native):
            seeded(8)
            rows.append(Program(circuit).sample_measurements(70))
    assert np.array_equal(*rows)


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
@pytest.mark.parametrize("q", (4, 6, 9, 15, 36))
def test_the_reference_of_simulate_is_the_shot_on_the_tableau(q):
    for seed, circuit in enumerate((dense_circuit(q, 12, 0), small_circuit(q, 3, noise=False)[0])):
        n, found = circuit.num_qudits, composite_reference(circuit, seed + 5)
        own = Program(circuit)
        with_chosen_outcomes(seeded_outcomes(q, seed + 5), lambda: own._simulate_tableau(SimulationOptions(shots=1)))
        qudits, values, fixed = found.arrays()[:3]
        rounds = [iter(shots) for shots in own.measurement_results]
        wanted = [next(rounds[a])[0] for a in qudits.tolist()]
        assert values.tolist() == [one.measurement_value for one in wanted]
        assert [bool(x) for x in fixed] == [bool(one.deterministic) for one in wanted]


@pytest.mark.parametrize("p, e", ((2, 2), (3, 2), (2, 3), (5, 2)))
def test_the_search_at_the_prime_comes_first(p, e, monkeypatch):
    """It spares the slow search mod p**e of most dense circuits, and refuses none that this one keeps."""
    q, spared, kept, ran = p ** e, 0, 0, []
    native = _backend._native()
    owner = kernel if native is None else native
    search = owner.power_relations
    monkeypatch.setattr(owner, "power_relations", lambda *args: ran.append(1) or search(*args))
    for n in (40, 100, 300):
        circuits = [layered_circuit(q, n, layers) for layers in (1, 3, 5, 10)] + [ladder_circuit(q, n, 1, 0)]
        for circuit in circuits:
            gates, factors = records._read(None, [circuit], n, q, False, False)[:2]
            most = records.most_terms(q, len(gates) // 3, n, *records._MOST_TERMS)
            whole = search(n, p, e, gates, factors, most, records._MOST_SOLVING[1])
            ran.clear()
            found = records._part_relations(native, n, p, e, gates, factors, most)
            assert (found is None) is (whole is None)
            assert found is None or all(map(np.array_equal, found[:3], whole[:3]))
            assert ran or n >= 64 and found is None
            spared, kept = spared + (not ran), kept + (found is not None)
    assert spared and kept


def first_shots(program, circuits, **options):
    """The first two shots of `simulate`, in the order of the circuits."""
    program.simulate(shots=2, **options)
    rounds = [iter(own) for own in program.measurement_results]
    both = [next(rounds[op.qudit_index]) for circuit in circuits for op in circuit.operations if op.gate_id in (14, 15, 16)]
    return tuple(tuple(int(shots[k].measurement_value) for shots in both) for k in (0, 1))


def first_shot(program, circuits):
    return first_shots(program, circuits)[0]


def small(q, seed):
    """small_circuit, and one of its kind at a prime q."""
    if q != 3:
        return small_circuit(q, seed)
    rng, pair = random.Random(seed), (Circuit(2, q), Circuit(2, q))
    gates = [("H", 0), ("H", 1)]
    for step in range(3):
        gates += [(rng.choice(("CNOT", "CZ")), *rng.sample(range(2), 2)), (rng.choice(("H", "P", "X", "Z")), rng.randrange(2))]
        if step:
            gates.append((rng.choice(("M", "M_X")), rng.randrange(2)))
    for circuit in pair:
        for k, gate in enumerate(gates):
            circuit.add_gate(*gate)
            if k == 4:
                circuit.add_gate("N1", 0, noise_channel="d", prob=0.3)
        circuit.add_gates("M", [0, 1])
    return pair


WAYS = "relations", "frames", "without frames", "tableau"


@pytest.mark.parametrize("native", (True, False) if NATIVE else (False,))
@pytest.mark.parametrize("way, kind", [*itertools.product(WAYS, ("one circuit", "another start")), ("frames", "two circuits")])
@pytest.mark.parametrize("q", (3, 4, 6, 9))
def test_the_first_shots_of_simulate_have_their_law(q, way, kind, native, monkeypatch):
    """
    For each way to the records, in the first call of a program and in a later one. Shot 0 has no noise and is drawn from the seed
    in each call. Shot 1 is the first row of the sampler, at q = 3 with the frames from the log of the phases.
    """
    if way in ("frames", "without frames"):
        monkeypatch.setattr(records, "record_sampler", lambda *args, **kwargs: None)
        monkeypatch.setattr(_streams, "FRAMES", way == "frames")
    options = {"force_tableau": True} if way == "tableau" else {}
    calls, most = 500, 0
    totals = np.zeros((4, 2))
    for seed in range(60):
        (circuit, twin), start = small(q, seed), None
        if kind == "another start":
            ahead = Circuit(2, q)
            for a in (0, 1, 1):
                ahead.add_gate("X", a)
            ready = Program(ahead)
            ready.simulate(shots=1)
            start, twin = ready.stabilizer_tableau, ahead + twin
        circuits = [circuit]
        if kind == "two circuits":
            more = small(q, seed + 100)
            circuits, twin = [circuit, more[0]], twin + more[1]
        try:
            laws = [record_law(twin, with_noise=noise, max_branches=5000, any_dimension=True) for noise in (False, True)]
        except ValueError:
            continue
        if way == "tableau":        # there the first shot has noise too
            laws[0] = laws[1]
        if not 1 < len(laws[0]) <= len(laws[1]) <= calls // 5:
            continue
        found = [dict.fromkeys(laws[k % 2], 0) for k in range(4)]
        with backend(native):
            for k in range(calls):
                seeded(k)
                program = Program(circuit) if start is None else Program(circuit, copy.deepcopy(start))
                for other in circuits[1:]:
                    program.append_circuit(other)
                for place, shot in enumerate((*first_shots(program, circuits, **options), *first_shots(program, circuits, **options))):
                    found[place][shot] += 1       # a KeyError is an impossible shot
        for place, counts in enumerate(found):
            law = laws[place % 2]
            own = chi_squared(np.array(list(counts.values()), dtype=float), calls * np.array(list(law.values())))
            assert_close(*own, (seed, place))
            totals[place] += own
        most = totals[:, 1].min()
        if most >= 8:
            break
    assert most >= 8
    for place in range(4):
        assert_close(*totals[place], place)


@pytest.mark.parametrize("q", (6, 36))
@pytest.mark.parametrize("moved", (False, True))
def test_the_first_shot_of_a_dense_circuit_follows_the_seed(q, moved, monkeypatch):
    circuit, start = dense_circuit(q, 40), None
    monkeypatch.setattr(records, "_MOST_FOR_A_RECORD", 1)
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ((1 << 31, 0),))
    if moved:
        ahead = Circuit(40, q)
        ahead.add_gate("X", 0)
        ready = Program(ahead)
        ready.simulate(shots=1)
        start = ready.stabilizer_tableau
    shots = []
    for native in (True, False) if NATIVE else (False,):
        with backend(native):
            program = Program(circuit, copy.deepcopy(start))
            for seed in (1, 2, 1):      # the first call and later ones
                seeded(seed)
                shots.append(first_shot(program, [circuit]))
    assert shots[0] != shots[1] and any(shots[0]) and shots[0] == shots[2]
    assert shots[:3] == shots[-3:]
