"""The record sampler at composite q (sdim._composite_records): exact laws, the default sampler, and the two sets of kernels."""

import copy
import random
from itertools import product
from math import gcd, prod

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, program
from sdim import _form_shots
from sdim import _measurement_records as records
from sdim import _measurement_records_kernel as kernels
from sdim._prime_powers import prime_powers
from sdim.tableau.tableau_composite import WeylTableau

from ._statevector import record_law
from .test_frame_draws import random_circuit
from .test_frame_forward import surface_like
from .test_measurement_records import assert_close, chi_squared, seeded
from .test_reset_columns import check

NATIVE = _backend._native() is not None
LARGE = 2147483645, 2147483646      # 5 * 19 * 22605091 and 2 * 3**2 * 7 * 11 * 31 * 151 * 331
DIMENSIONS = 4, 6, 8, 9, 12, 15, 16, 30, 36, 1000, 1000006, 2 ** 30, 46337 ** 2, *LARGE


@pytest.fixture(autouse=True)
def composite_fills(monkeypatch):
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    monkeypatch.setattr("sdim._streams.COMPOSITE", True)


def divisors(q):
    return sorted(prod(p ** k for (p, _), k in zip(prime_powers(q), ks)) for ks in product(*(range(e + 1) for _, e in prime_powers(q))))


def small_circuit(q, seed, noise=True):
    """
    Two qudits with few records and few faults, for exact laws, and a twin that measures right before each reset. Powers of X, Z
    and CNOT by divisors of q leave measurements that are random in part.
    """
    rng = random.Random(seed)
    pair = Circuit(2, q), Circuit(2, q)
    own = [d for d in divisors(q) if 1 < d < q]
    faults = [{"pauli_probs": {(1, 0): .3}}, {"pauli_probs": {(own[0], 0): .2, (0, own[-1]): .3}}, {"pauli_probs": {(1, 1): .25}}]

    def add(gate, *qudits, **params):
        for circuit in pair:
            circuit.add_gate(gate, *qudits, **params)

    add("H", 0)
    if rng.random() < .5:
        add("H", 1)
    measured, left = 2, 2 if noise else 0
    for step in range(12):
        a, b = rng.sample(range(2), 2)
        kind = rng.random()
        if kind < .25:
            add(rng.choice(("H", "H_INV", "P", "P_INV", "X", "Z")), a)
        elif kind < .6:
            for _ in range(rng.choice([1, *own])):
                add(rng.choice(("CNOT", "CZ")), a, b)
        elif kind < .65:
            add("MUL", a, a=next(k for k in range(q - 1, 0, -1) if gcd(k, q) == 1))
        elif kind < .8 and left:
            left -= 1
            add("N1", a, **rng.choice(faults))
        elif measured:
            measured -= 1
            gate = rng.choice(("M", "M_X", "RESET"))
            if gate == "RESET":
                pair[1].add_gate("M", a)
            add(gate, a)
    add("M", 0)
    add("M", 1)
    return pair


@pytest.mark.parametrize("q, k", ((4, 2), (6, 2), (6, 3), (8, 2), (8, 4), (9, 3), (12, 2), (12, 4), (12, 6), (16, 4), (36, 6), (36, 12)))
def test_a_record_that_is_random_in_part(q, k):
    """After CNOT**k from a uniform control the target has a multiple of k, and leaves k values to the control."""
    c = Circuit(2, q)
    c.add_gate("H", 0)
    for _ in range(k):
        c.add_gate("CNOT", 0, 1)
    c.add_gate("M", 1)
    c.add_gate("N1", 0, pauli_probs={(1, 0): .25})
    c.add_gate("M", 0)
    seeded(3)
    p = Program(c)
    rows = p.sample_measurements(20_000)
    assert p._record_plan[1].radix.tolist() == [q // k, k]
    counts = np.bincount(q * rows[:, 0] + rows[:, 1], minlength=q * q)
    law = np.zeros(q * q)
    for m in range(q):
        law[q * (k * m % q) + m] += .75 / q
        law[q * (k * m % q) + (m + 1) % q] += .25 / q
    assert not counts[law == 0].any()
    assert_close(*chi_squared(counts, 20_000 * law))


@pytest.mark.parametrize("q, forms", (*((q, False) for q in (4, 6, 8, 9, 10, 12, 16, 36)), (6, True), (10, True)))
def test_whole_records_have_the_exact_law(q, forms, monkeypatch):
    """
    With noise and resets. With `forms` the part for 2 comes from the symbolic run.
    At composite q no gate of a circuit depends on a record.
    """
    runs = []
    if forms:
        monkeypatch.setattr(records, "_MOST_CLEARING", (0, 0))
        made = _form_shots.relations_of_gates
        monkeypatch.setattr(_form_shots, "relations_of_gates", lambda *own: runs.append(made(*own)) or runs[-1])
    shots, total, freedom, parts, noisy = 20_000, 0.0, 0, 0, 0
    for seed in range(60):
        circuit, twin = small_circuit(q, seed)
        try:
            law = record_law(twin, max_branches=20_000, any_dimension=True)
        except ValueError:
            continue
        seeded(1000 + seed)
        p = Program(circuit)
        rows = p.sample_measurements(shots)
        radix = p._record_plan[1].radix
        place = {record: i for i, record in enumerate(law)}
        found, counts = np.unique(rows, axis=0, return_counts=True)
        # Every record that comes up is possible.
        full = np.zeros(len(law))
        full[[place[tuple(row)] for row in found.tolist()]] = counts
        if len(law) > shots // 10:
            continue
        one, own = chi_squared(full, shots * np.array(list(law.values())))
        assert_close(one, own, seed)
        total, freedom = total + one, freedom + own
        parts += bool(((radix > 1) & (radix < q)).any())
        noisy += any(op.name == "N1" for op in circuit.operations)
    assert sum(run is not None for run in runs) >= (5 if forms else 0)
    assert freedom > 200 and parts >= 5 and noisy >= 5, (freedom, parts, noisy)
    assert_close(total, freedom)


@pytest.mark.parametrize("q", (4, 6, 9, 12, 30))
def test_records_have_the_law_of_the_default_sampler(q, monkeypatch):
    """Single records and all pairs mod each divisor of q that leaves at most 50 values, on circuits that are too large for the exact law."""
    shots = 40_000
    for circuit in (random_circuit(q, 1, n=5, length=60), random_circuit(q, 2, n=5, length=60), surface_like(q, 5, 3, 0.03)):
        seeded(5)
        rows = Program(circuit).sample_measurements(shots)
        with monkeypatch.context() as patch:
            patch.setattr("sdim._streams.EVENTS", False)
            patch.setattr("sdim._streams.COMPOSITE", False)
            seeded(6)
            other = Program(circuit).sample_measurements(shots)

        def compare(a, b, size, where):
            a, b = (np.bincount(v, minlength=size).astype(float) for v in (a, b))
            both = a + b
            keep = both > 20
            assert_close(float(((a - b)[keep] ** 2 / both[keep]).sum()), max(int(keep.sum()) - 1, 1), where)

        for d in divisors(q)[1:]:
            mine, theirs = rows % d, other % d
            for i in range(rows.shape[1]):
                compare(mine[:, i], theirs[:, i], d, (d, i))
                for j in range(i if d * d <= 50 else 0):
                    compare(d * mine[:, i] + mine[:, j], d * theirs[:, i] + theirs[:, j], d * d, (d, i, j))


@pytest.mark.parametrize("q", DIMENSIONS)
def test_relations_hold_and_free_parts_are_uniform(q):
    """The relations and the free parts of a shot of the default tableau, and the values that the sampler gives to the free parts."""
    parts = 0
    for seed in range(20):
        c = random_circuit(q, seed)
        plan = records.plan_of([c], c.num_qudits, q)
        ends, rows, factors, constants = plan.relations
        for draws in range(3):
            random.seed(draws)
            values, fixed = records._shot([c], None)
            assert np.array_equal(plan.radix == 1, fixed)
            for i in range(len(constants)):
                at = slice(ends[i], ends[i + 1])
                assert sum(int(f) * int(values[r]) for f, r in zip(factors[at], rows[at])) % q == constants[i]
        parts += int(((plan.radix > 1) & (plan.radix < q)).sum())
    assert parts or q in (9, 15, 46337 ** 2, *LARGE)


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_both_sets_of_kernels_give_the_same_rows(q):
    for seed in range(8):
        c = random_circuit(q, seed, length=60)
        one, two = (records.plan_of([c], c.num_qudits, q, use_native=native) for native in (True, False))
        assert all(np.array_equal(a, b) for a, b in zip(one.relations, two.relations))
        want = np.empty((300, one.records), dtype=np.int64)
        two.fill((3, 5), 64, want, False)
        for isa in _backend.native_supported_isas():
            for dtype in (np.uint32, np.uint64, np.int64):
                got = np.empty(want.shape, dtype=dtype)
                one.fill((3, 5), 64, got, False, isa=isa)
                assert np.array_equal(got, want), (seed, isa)


@pytest.mark.parametrize("q", (4, 6, 30))
def test_a_call_leaves_a_possible_shot_and_one_draw_from_each_generator(q):
    c = random_circuit(q, 3)
    p = Program(c)
    seeded(1)
    p.sample_measurements(3)
    after = random.random(), np.random.random()
    seeded(1)
    random.getrandbits(64), np.random.randint(0, 2 ** 64, dtype=np.uint64)
    assert after == (random.random(), np.random.random())
    results = [m[0].measurement_value for own in p.measurement_results for m in own]
    assert len(results) == sum(op.gate_id in (14, 15, 16) for op in c.operations) and p.stabilizer_tableau.dimension == q


@pytest.mark.parametrize("q", (6, 9, 12))
def test_calls_do_not_depend_on_chunks_or_earlier_calls(q):
    c = random_circuit(q, 4, length=80)
    seeded(2)
    want = Program(c).sample_measurements(3000)
    p = Program(c)
    p.sample_measurements(1)
    for shots in (1, 9, 600, 3000):
        seeded(2)
        assert np.array_equal(p.sample_measurements(shots), want[:shots])
    seeded(2)
    assert np.array_equal(np.concatenate(list(p.iter_measurements(3000, chunk_size=700))), want)


@pytest.mark.parametrize("q", (4, 6, 9))
def test_initial_tableaus_and_several_circuits(q, monkeypatch):
    whole, noisy = random_circuit(q, 5), small_circuit(q, 3)[0]
    first, second = Circuit(whole.num_qudits, q), Circuit(whole.num_qudits, q)
    for i, op in enumerate(whole.operations):
        (first if i < 25 else second).operations.append(op)
    rows = []
    joined = Program(first)
    joined.append_circuit(second)
    for program_ in (Program(whole), joined, Program(whole, WeylTableau(whole.num_qudits, q))):
        seeded(3)
        rows.append(program_.sample_measurements(100))
        assert program_._record_plan is not None
    assert np.array_equal(rows[0], rows[1]) and np.array_equal(rows[0], rows[2])
    # Another basis state moves the records without noise.
    taken, sampler = [], records.record_sampler

    def noted(*args):
        taken.append(sampler(*args))
        return taken[-1]

    monkeypatch.setattr(records, "record_sampler", noted)
    ready = Circuit(1, q)
    ready.add_gate("X", 0)
    start = Program(ready)
    start.simulate()
    c = Circuit(1, q)
    c.add_gate("M", 0)
    p = Program(c, start.stabilizer_tableau)
    assert (p.sample_measurements(5) == 1).all() and taken[-1] is not None
    # One that is not keeps the tableau.
    ready.add_gate("H", 0)
    start = Program(ready)
    start.simulate()
    p = Program(c, start.stabilizer_tableau)
    p.sample_measurements(5)
    assert len(taken) == 2 and taken[-1] is None
    # A copy makes its own plan.
    p = Program(noisy)
    p.sample_measurements(3)
    twin = copy.deepcopy(p)
    seeded(2)
    want = p.sample_measurements(9)
    seeded(2)
    assert np.array_equal(twin.sample_measurements(9), want)


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
@pytest.mark.parametrize("p, e", ((2, 1), (3, 1), (257, 1), (2, 2), (3, 2), (2, 4), (257, 2), (3, 11), (2, 30), (46337, 2)))
@pytest.mark.parametrize("solving", (0, 1 << 22))
def test_both_searches_find_the_same_relations(p, e, solving):
    """And at e = 1 those of the search mod p."""
    q = p ** e
    native = _backend._native()
    for seed in range(20):
        n, ops = 3 + seed % 6, []
        rng = random.Random(seed)
        for _ in range(60 + 12 * seed):
            a, b = rng.sample(range(n), 2)
            kind = rng.random()
            if kind < .3:
                ops.append((rng.choice((5, 6, 7, 8)), a, 0))
            elif kind < .75:
                gate = rng.choice((9, 10, 11, 12, 13))
                ops += [(gate, a, b)] * (1 if gate == 13 or e == 1 else p if p < 4 and rng.random() < .3 else 1)
            elif kind < .8 and q > 2:
                ops.append((22, a, 0))
            else:
                ops.append((rng.choice((14, 15, 16)), a, 0))
        gates = np.array(ops, dtype=np.int64).ravel()
        factors = np.array([q - 1, q - 1], dtype=np.int64)
        for most in (1 << 30, 40):
            one = native.power_relations(n, p, e, gates, factors, most, solving)
            two = kernels.power_relations(n, p, e, gates, factors, most, solving)
            found = [one, two]
            if e == 1:
                three = native.record_relations(n, p, gates, factors, most, solving)
                found.append(three and three[:3])
            for other in found[1:]:
                assert (one is None) == (other is None)
                assert one is None or all(np.array_equal(a, b) for a, b in zip(one, other)), seed


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
def test_wrong_arguments_are_refused():
    native = _backend._native()
    gates, none = np.array([14, 0, 0], dtype=np.int64), np.empty(0, dtype=np.int64)
    for n, p, e, g in ((1, 2, 31, gates), (1, 1, 2, gates), (1, 2, 0, gates), (0, 2, 2, gates), (1, 46341, 2, gates), (1, 2, 2, gates[:2])):
        with pytest.raises(ValueError, match="power_relations"):
            native.power_relations(n, p, e, g, none, 9, 9)
    columns = np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64)
    for factor, good in ((1, True), (2, True), (6, True), (0, False), (5, False), (12, False)):
        args = 12, 1, 16, *columns, np.array([factor], dtype=np.int64), np.array([0], dtype=np.int64)
        if good:
            assert native.RecordRows(*args).fills() == (factor > 1)
        else:
            with pytest.raises(ValueError, match="RecordRows"):
                native.RecordRows(*args)


def test_the_switch_of_composite_dimensions(monkeypatch):
    """Without it sdim._streams.EVENTS changes nothing at composite q."""
    c = random_circuit(6, 1)
    monkeypatch.setattr("sdim._streams.COMPOSITE", False)
    rows = []
    for switch in "01":
        monkeypatch.setattr("sdim._streams.EVENTS", switch == "1")
        seeded(4)
        p = Program(c)
        rows.append(p.sample_measurements(50))
        assert p.__dict__.get("_record_plan") is None
    assert np.array_equal(*rows)


@pytest.mark.parametrize("fills", ("0", "1"))
@pytest.mark.parametrize("q", (4, 6, 9, 12))
def test_detectors_are_those_of_simulate(q, fills, monkeypatch):
    """
    simulate(shots=n + 1) has the detectors of sample_detectors(n) under the same seeds, on a new program and on a kept one.
    With the noise events a detector that is random without noise has other values, at a prime q too.
    """
    monkeypatch.setattr("sdim._streams.EVENTS", fills == "1")
    compared = 0
    for seed, circuit in enumerate([*(random_circuit(q, s) for s in range(20)), surface_like(q, 4, 3)]):
        clean = Circuit(circuit.num_qudits, q)
        clean.operations = [op for op in circuit.operations if op.gate_id not in (17, 18)]
        same = [np.ones(rows.shape[1], bool) if fills == "0" else (rows == rows[0]).all(0)
                for rows in Program(clean).sample_detectors(200)]
        compared += sum(int(kept.sum()) for kept in same)
        kept = Program(circuit)
        kept.sample_measurements(5)
        kept.sample_detectors(5)
        for n in (1, 100):
            seeded(seed)
            _, (detectors, observables) = Program(circuit).simulate(shots=n + 1, raw_detector_output=True)
            for p in (Program(circuit), kept):
                seeded(seed)
                got = p.sample_detectors(n)
                for rows, want, columns in zip(got, (detectors, observables), same, strict=True):
                    assert rows.shape == want.T.shape and np.array_equal(rows[:, columns], want.T[:, columns])
    assert compared > 10


@pytest.mark.parametrize("q", (4, 6, 9, 12))
def test_the_first_shot_of_simulate_is_drawn(q, monkeypatch):
    """It is one of the results, so it can't be the shot with fixed outcomes that the array calls leave."""
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    c = Circuit(1, q)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    seeded(0)
    seen = np.zeros(q, dtype=int)
    for _ in range(100 * q):
        seen[Program(c).simulate(shots=2)[0][0][0][0].measurement_value] += 1
    assert (abs(seen - 100) < 60).all()


@pytest.mark.parametrize("native", (True, False))
@pytest.mark.parametrize("q", (4, 6, 9, 12, 36))
def test_the_other_columns_are_the_same_without_those_of_resets(q, native, monkeypatch):
    """Also where a relation leaves a RESET record random in part, which then has a fill."""
    if native and not NATIVE:
        pytest.skip("needs the extension")
    if not native:
        monkeypatch.setattr(_backend, "_native", lambda: None)
    dropped = 0
    for seed in range(12):
        part = Circuit(2, q)            # k times the outcome of the RESET is known, and nothing reads it
        part.add_gate("H", 1)
        for _ in range(divisors(q)[1]):
            part.add_gate("CNOT", 1, 0)
        for gate, qudit in (("RESET", 0), ("H", 0), ("M", 0), ("H", 0), ("M", 0)):
            part.add_gate(gate, qudit)
        for circuit in (*small_circuit(q, seed), *([part] if seed == 0 else [])):
            check(circuit, (1, 3, 8, 9, 100, 700))
            check([circuit, circuit], (1, 100), dtype="auto")
            check(circuit, (1, 3), method="tableau")
            plans = [records.plan_of([circuit], 2, q, reset_columns=on) for on in (True, False)]
            if plans[1].slots is not None:
                dropped += int(((plans[0].radix < q) & (plans[0].radix > 1) & (plans[1].slots == -1)).sum())
    assert dropped


@pytest.mark.parametrize("q", (4, 6, 9, 12, 36))
def test_calls_of_a_few_shots_have_the_first_rows(q):
    """Up to 8 shots compute 1 or 8 columns, also of the records that are random in part."""
    for seed in range(12):
        plan = records.plan_of([small_circuit(q, seed)[0]], 2, q)
        rows = []
        for shots in (100, 9, 8, 5, 1):
            out = np.empty((shots, plan.columns), dtype=np.int64)
            records.RecordShots(plan, (77, 99), shots).fill((0, shots), out, False)
            rows.append(out)
        assert all((out == rows[0][:len(out)]).all() for out in rows)


@pytest.mark.skipif(not NATIVE, reason="needs the extension")
@pytest.mark.parametrize("q", (4, 6, 9, 36, 1000006))
def test_long_rows_are_written_in_blocks(q):
    """With records that are random in part, and with RESET records that have no column, in all types."""
    rounds = 130 if q < 128 else 60         # 256 shots of all records take more than 2**20 bytes
    rng, n, own = random.Random(q), 24, 2 if q % 2 == 0 else 3
    c = Circuit(n, q)
    for _ in range(rounds):
        for a in range(0, n, 2):
            c.add_gate("H", a)
            for _ in range(own):
                c.add_gate("CNOT", a, a + 1)
            c.add_gate("N1", a + 1, prob=.1)
            c.add_gate(rng.choice(("M", "RESET")), a + 1)
            c.add_gate(rng.choice(("M", "M_X", "RESET")), a)
            c.add_gate("RESET", a + 1)
            c.add_gate("CNOT", a, (a + 3) % n)
    for on in (True, False):
        plans = [records.plan_of([c], n, q, use_native=native, reset_columns=on) for native in (True, False)]
        assert not on or plans[0].records * 256 * (1 if q < 128 else 4) > 1 << 20
        assert (plans[0].radix == plans[1].radix).all() and ((plans[0].radix > 1) & (plans[0].radix < q)).any()
        want = np.empty((300, plans[1].columns), dtype=np.int64)
        plans[1].fill((77, 99), 0, want, False)
        for dtype in (np.int64, np.int32):
            out = np.empty_like(want, dtype=dtype)
            plans[0].fill((77, 99), 0, out, False)
            assert (out == want).all()
        for shots in (1, 7):
            out = np.empty((shots, want.shape[1]), dtype=np.int64)
            plans[0].fill((77, 99), 0, out, False)
            assert (out == want[:shots]).all()
