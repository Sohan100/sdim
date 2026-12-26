"""Records of dense circuits at composite q from frames with fills, on the fixed shot of sdim._prime_powers.least_outcomes."""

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
    if not native:
        monkeypatch.setenv("SDIM_NO_NATIVE", "1")
    n = 150 if native else 80
    circuit = dense_circuit(q, n)
    # A lower limit, so that fewer qudits are enough.
    monkeypatch.setattr(records, "_MOST_FOR_A_RECORD", 1)
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ((1 << 31, 0),))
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
    for off in (False, True):
        with monkeypatch.context() as patch:
            if off:
                patch.setenv("SDIM_NO_NATIVE", "1")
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
