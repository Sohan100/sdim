"""The fixed reference shot of the frame sampler at composite q (Program._composite_frame_shots)."""
import copy
import math
import pickle
import random
from collections import Counter

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _frame_forward, program, _streams
from sdim._circuit_core import composite_reference
from sdim._prime_powers import least_outcomes, outcome_by_parts
from sdim.tableau._draws import with_chosen_outcomes
from sdim.tableau.tableau_composite import PendingWeyl, WeylTableau


@pytest.fixture(autouse=True)
def fixed(monkeypatch):
    monkeypatch.setattr("sdim._streams.COMPOSITE", True)
    monkeypatch.setattr(program, "_SHARED_FRAME_CACHE", [None])


def random_circuit(q, n, gates, rng, detectors=False):
    c, m = Circuit(n, q), 0
    copies = [1, 2, 3] if q < 100 else [1]
    for _ in range(gates):
        g, a = rng.choice(["H", "P", "CNOT", "CNOT", "X", "M", "RESET", "M_X", "N1"]), rng.randrange(n)
        if g == "CNOT":
            if n > 1:
                b = rng.choice([i for i in range(n) if i != a])
                for _ in range(rng.choice(copies)):
                    c.add_gate(g, a, b)
        elif g == "N1":
            c.add_gate(g, a, prob=.2)
        else:
            c.add_gate(g, a)
            m += g in ("M", "M_X")
    c.add_gate("M", list(range(n)))
    if detectors:
        c.add_gate("DETECTOR", dits=["rec[-1]"])
    return c


def outcomes(p, c):
    """The outcomes of the program's results, in the order of the circuit."""
    rounds = [iter(own) for own in p.measurement_results]
    return [int(next(rounds[op.qudit_index])[0].measurement_value) for op in c.operations if op.gate_id in (14, 15, 16)]


@pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")
@pytest.mark.parametrize("q", [4, 6, 8, 9, 12, 36, 1000006, 2147483646])
def test_the_reference_is_that_of_the_tableau(q, monkeypatch):
    monkeypatch.setattr("sdim._streams.EVENTS", False)      # with noise events a program runs no reference shot of this kind
    rng = random.Random(q)
    for k in range(12):
        c = random_circuit(q, 1 + k % 5, 30, rng)
        quick, slow = Program(c), Program(c)
        np.random.seed(k)
        one = quick.sample_measurements(7, method="frame")
        assert quick._pending_reference is not None
        with monkeypatch.context() as patch:
            patch.setattr(program, "_SHARED_FRAME_CACHE", [None])
            patch.setattr("sdim._circuit_core.composite_reference", lambda circuit: None)
            np.random.seed(k)
            two = slow.sample_measurements(7, method="frame")
        assert slow._pending_reference is None
        assert np.array_equal(one, two)
        assert outcomes(quick, c) == outcomes(slow, c) == composite_reference(c).arrays()[1].tolist()
        assert quick.measurement_results == slow.measurement_results
        assert type(quick.stabilizer_tableau) is WeylTableau and not np.shares_memory(
            quick.stabilizer_tableau.z_block, quick.initial_tableau.z_block)
        for name in ("x_block", "z_block", "phase_vector"):
            assert np.array_equal(getattr(quick.stabilizer_tableau, name), getattr(slow.stabilizer_tableau, name))


def test_no_part_has_its_least_outcome_mod_q():
    assert least_outcomes(12)(2, 3) == 9 == outcome_by_parts(12, 2, 3, lambda i, part: 0)


@pytest.mark.parametrize("detectors", [False, True])
def test_calls_draw_nothing_from_random_and_use_the_cache(detectors, monkeypatch):
    monkeypatch.setattr("sdim._streams.EVENTS", False)      # the noise events have another cache and draw once from random
    c = random_circuit(12, 4, 40, random.Random(2), detectors=True)
    call = (lambda p: p.sample_detectors(9)[0]) if detectors else (lambda p: p.sample_measurements(9, method="frame"))
    p, before = Program(c), random.getstate()
    np.random.seed(1)
    first = call(p)
    call(Program(c))        # the cache for all programs takes a small circuit at its second call, as at prime q
    runs = []
    monkeypatch.setattr(Program, "_composite_frame_shots", lambda *a: runs.append(a))
    np.random.seed(1)
    again = call(p)
    np.random.seed(1)
    # The cache of the circuit, which it has while its instructions are not listed.
    other = call(Program(c) if program._open_store(c) is not None else p)
    assert not runs and random.getstate() == before
    assert np.array_equal(first, again) and np.array_equal(first, other)
    kept = outcomes(p, c)
    assert random.getstate() == before and kept == outcomes(pickle.loads(pickle.dumps(p)), c)


def test_a_changed_circuit_gets_a_new_reference():
    c = Circuit(1, 4)
    c.add_gate("M", 0)
    p = Program(c)
    assert not p.sample_measurements(5, method="frame").any()
    pending = copy.deepcopy(p)
    c.add_gate("X", 0)
    c.add_gate("M", 0)
    assert outcomes(p, pending.circuits[0]) == [0]
    assert p.sample_measurements(5, method="frame").tolist() == [[0, 1]] * 5


def test_a_cache_goes_with_its_flag(monkeypatch):
    c = random_circuit(6, 3, 30, random.Random(5))
    p = Program(c)
    p.sample_measurements(2, method="frame")
    monkeypatch.setattr("sdim._streams.COMPOSITE", False)
    rows = []
    for one in (p, Program(c)):
        random.seed(3)
        np.random.seed(3)
        before = random.getstate()
        rows.append((one.sample_measurements(20, method="frame").tolist(), random.getstate()))
        assert rows[-1][1] != before        # today's reference shot draws its outcomes
    assert rows[0] == rows[1]


def test_a_start_in_another_basis_state():
    tableau = WeylTableau(2, 6)
    tableau.phase_vector[:] = [2, 5]
    c = Circuit(2, 6)
    c.add_gate("M", [0, 1])
    want = with_chosen_outcomes(
        least_outcomes(6), lambda: Program(c, copy.deepcopy(tableau)).sample_measurements(1, method="tableau").tolist())
    assert Program(c, tableau).sample_measurements(3, method="frame").tolist() == want * 3 and any(want[0])


def law(c, most=20000):
    """The exact law of the records, from dense states. Each outcome and each error is a branch."""
    n, q, left, found = c.num_qudits, c.dimension, [most], {}
    j = np.arange(q)
    fourier = np.exp(2j * np.pi / q * (np.outer(j, j) % q)) / math.sqrt(q)
    phase = np.exp(1j * np.pi * (q * q + 1) / q * (j * j % (2 * q)))
    shift = [np.exp(2j * np.pi / q * (j * z % q)) for z in range(q)]
    ops = [(op.gate_id, op.qudit_index, op.target_index, op.params) for op in c.operations]

    def one(v, u, a):
        return np.moveaxis(np.tensordot(u, v, (1, a)), 0, a)

    def times(v, d, a):
        return v * d.reshape([q if i == a else 1 for i in range(n)])

    def run(v, i, share, record):
        while i < len(ops):
            g, a, b, params = ops[i]
            i += 1
            if g == 1:
                v = np.roll(v, 1, a)
            elif g == 5:
                v = one(v, fourier, a)
            elif g == 7:
                v = times(v, phase, a)
            elif g == 9:
                v = np.stack([np.roll(np.take(v, k, a), k, b - (b > a)) for k in range(q)], a)
            elif g == 17:
                run(v, i, share * (1 - params["prob"]), record)
                for x in range(q):
                    for z in range(q):
                        if x or z:
                            run(np.roll(times(v, shift[z], a), x, a), i, share * params["prob"] / (q * q - 1), record)
                return
            else:
                assert g in (14, 15, 16)
                if g == 15:
                    v = one(v, fourier.conj(), a)
                p = (abs(v) ** 2).sum(axis=tuple(k for k in range(n) if k != a))
                for m in np.flatnonzero(p > 1e-9).tolist():
                    u, at = np.zeros_like(v), [slice(None)] * n
                    at[a], to = m, list(at)
                    to[a] = 0 if g == 16 else m
                    u[tuple(to)] = v[tuple(at)] / math.sqrt(p[m])
                    run(one(u, fourier, a) if g == 15 else u, i, share * p[m], (*record, m))
                return
        left[0] -= 1
        if left[0] < 0:
            raise OverflowError
        found[record] = found.get(record, 0) + share

    v = np.zeros((q,) * n, complex)
    v[(0,) * n] = 1
    run(v, 0, 1.0, ())
    return found


def tail(count, law, total):
    """The chance of a chi square this large, None where there is one cell."""
    assert all(law.get(k, 0) > 1e-12 for k in count)
    big = [k for k, v in law.items() if v * total >= 8]
    rest = 1 - sum(law[k] for k in big)
    chi, d = sum((count[k] - law[k] * total) ** 2 / (law[k] * total) for k in big), len(big) - 1
    if rest * total >= 8:
        chi, d = chi + (total - sum(count[k] for k in big) - rest * total) ** 2 / (rest * total), d + 1
    if d < 1:
        return None
    z = ((chi / d) ** (1 / 3) - (1 - 2 / (9 * d))) / math.sqrt(2 / (9 * d))
    return .5 * math.erfc(z / math.sqrt(2))


def partly_random(q, rng):
    """1 < s < q on purpose: qudit 1 is t times a uniform number, with t a divisor of q, and has gates and noise after it."""
    t = rng.choice([k for k in range(2, q) if q % k == 0])
    c = Circuit(2, q)
    if rng.random() < .5:
        c.add_gate("N1", rng.randrange(2), prob=.3)
    c.add_gate("H", 0)
    for _ in range(t):
        c.add_gate("CNOT", 0, 1)
    if rng.random() < .5:
        c.add_gate("P", 1)
    if rng.random() < .5:
        c.add_gate("X", 1)
    if q < 9 and rng.random() < .5:
        c.add_gate("N1", 1, prob=.2)
    c.add_gate(rng.choice(["M", "M", "RESET"]), 1)
    c.add_gate("M", 0)
    if rng.random() < .5:
        c.add_gate(rng.choice(["M_X", "M"]), 1)
    return c


@pytest.mark.parametrize("events", ["0", "1"])
@pytest.mark.parametrize("q", [4, 6, 8, 9, 12])
def test_the_records_have_the_exact_law(q, events, monkeypatch):
    """Also the pairs of shots of one call, which share the reference. Every outcome has to be an allowed one."""
    monkeypatch.setattr(_streams, "EVENTS", events == "1")
    rng, tails, pairs, shots, part, k = random.Random(q), [], [], 20000, 0, 0
    while k < 24:
        c = partly_random(q, rng) if k % 2 else random_circuit(q, rng.randint(1, 3 if q < 8 else 2), 8, rng)
        try:
            exact = law(c)
        except OverflowError:
            continue
        k += 1
        asked, least = [], least_outcomes(q)
        one = Program(c)
        with_chosen_outcomes(lambda s, kappa: asked.append(s) or least(s, kappa),
                             lambda: one._simulate_tableau(program.SimulationOptions(shots=1)))
        part += any(1 < s < q for s in asked)
        np.random.seed(k)
        rows = list(map(tuple, Program(c).sample_measurements(shots, method="frame").tolist()))
        tails.append(tail(Counter(rows), exact, shots))
        if len(exact) <= 40:
            both = {a + b: v * w for a, v in exact.items() for b, w in exact.items()}
            pairs.append(tail(Counter(a + b for a, b in zip(rows[::2], rows[1::2])), both, shots // 2))
    tails, pairs = ([t for t in some if t is not None] for some in (tails, pairs))
    assert part >= 12 and len(tails) >= 12 and len(pairs) >= 3
    assert min(tails + pairs) > 1e-5 and sum(t < .05 for t in tails + pairs) <= 7


def two_samples(one, two):
    """The chance of a chi square this large for two samples of one law, None where there is one cell."""
    cells, rest = [], [0, 0]
    for k in one.keys() | two.keys():
        pair = one.get(k, 0), two.get(k, 0)
        if sum(pair) >= 16:
            cells.append(pair)
        else:
            rest = [rest[0] + pair[0], rest[1] + pair[1]]
    cells += [tuple(rest)] if sum(rest) >= 16 else []
    a, b, d = sum(one.values()), sum(two.values()), len(cells) - 1
    if d < 1:
        return None
    chi = sum((math.sqrt(b / a) * x - math.sqrt(a / b) * y) ** 2 / (x + y) for x, y in cells)
    z = ((chi / d) ** (1 / 3) - (1 - 2 / (9 * d))) / math.sqrt(2 / (9 * d))
    return .5 * math.erfc(z / math.sqrt(2))


@pytest.mark.parametrize("events", ["0", "1"])
@pytest.mark.parametrize("q", [4, 6, 9, 12])
def test_the_records_have_the_law_of_the_default_sampler(q, events, monkeypatch):
    rng, tails = random.Random(100 + q), []
    for k in range(24):
        c = partly_random(q, rng) if k % 2 else random_circuit(q, 3, 25, rng)
        count = []
        for fixed, switch, seed in ((False, "0", 1), (True, events, 2)):
            monkeypatch.setattr(_streams, "COMPOSITE", fixed)
            monkeypatch.setattr(_streams, "EVENTS", switch == "1")
            np.random.seed(1000 * k + seed)
            random.seed(1000 * k + seed)
            rows = Program(c).sample_measurements(20000, method="frame")
            # Of a long row the last three records, which come after every gate.
            count.append(Counter(map(tuple, rows[:, -3:].tolist())))
        tails.append(two_samples(*count))
    tails = [t for t in tails if t is not None]
    assert len(tails) >= 15 and min(tails) > 1e-5 and sum(t < .05 for t in tails) <= 6


@pytest.mark.parametrize("q", [4, 6, 9, 12, 36, 1000006, 2147483646])
@pytest.mark.parametrize("native", [True, False])
def test_the_event_sampler_has_the_reference_of_the_tableau(q, native, monkeypatch):
    if native and not _backend.native_available():
        pytest.skip("needs the extension")
    monkeypatch.setattr(_streams, "EVENTS", True)
    if not native:
        monkeypatch.setattr("sdim._circuit_core.composite_reference", lambda circuit: None)
    rng = random.Random(q)
    for k in range(8):
        c = random_circuit(q, 1 + k % 5, 30, rng, detectors=True)
        want = Program(c)
        want._run_fixed_reference()
        p = Program(c)
        for _ in range(2):
            random.seed(k)
            p.sample_detectors(7)
            state = random.getstate()
            random.seed(k)
            random.getrandbits(64)
            assert random.getstate() == state       # one draw, as without the fixed reference
            assert type(p._pending_reference) is _frame_forward.FixedFrame
            assert outcomes(p, c) == outcomes(want, c)
            assert p.measurement_results == want.measurement_results
            # The results leave the tableau for later.
            assert (p._pending_reference is not None) == native
            for name in ("x_block", "z_block", "phase_vector"):
                assert np.array_equal(getattr(p.stabilizer_tableau, name), getattr(want.stabilizer_tableau, name))
            assert p._pending_reference is None and random.getstate() == state


def test_the_event_sampler_leaves_records_to_the_other_one(monkeypatch):
    """Without FRAMES. Without the record fills the rows and the reference are the same with its switch on and off."""
    monkeypatch.setattr(program, "_record_fills", lambda program: None)
    monkeypatch.setattr(_streams, "FRAMES", False)
    for k, q in enumerate((4, 6, 9, 12)):
        c, seen = random_circuit(q, 4, 30, random.Random(k)), []
        for events in "01":
            monkeypatch.setattr(_streams, "EVENTS", events == "1")
            np.random.seed(k)
            p = Program(c)
            seen.append((p.sample_measurements(40).tolist(), outcomes(p, c), np.random.get_state()[1].tolist()))
        assert seen[0] == seen[1]


@pytest.mark.parametrize("events", ["0", "1"])
def test_results_do_not_make_the_tableau(events, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the extension")
    monkeypatch.setattr(_streams, "EVENTS", events == "1")
    c = random_circuit(6, 4, 40, random.Random(1))
    p = Program(c)
    p.sample_measurements(3)
    results = p.measurement_results
    assert p._pending_reference.tableau and not p._pending_reference.results
    assert p.measurement_results is results
    copied = pickle.loads(pickle.dumps(p))
    assert copied.measurement_results == results and copied.stabilizer_tableau.x_block.any()
    p.measurement_results = []
    assert p.stabilizer_tableau.x_block.any() and p.measurement_results == [] and p._pending_reference is None


def test_a_basis_state_for_the_event_sampler(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    tableau = WeylTableau(2, 6)
    tableau.phase_vector[:] = [2, 5]
    c = Circuit(2, 6)
    c.add_gate("M", [0, 1])
    want = with_chosen_outcomes(
        least_outcomes(6), lambda: Program(c, copy.deepcopy(tableau)).sample_measurements(1, method="tableau").tolist())
    p = Program(c, tableau)
    assert p.sample_measurements(3).tolist() == want * 3 and any(want[0])
    p.sample_detectors(3)
    assert type(p._pending_reference) is _frame_forward.FixedFrame
    tableau.phase_vector[:] = 0
    assert outcomes(p, c) == want[0]


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("events", ["0", "1"])
def test_the_default_tableau_waits_until_it_is_read(events, fixed, monkeypatch):
    """Rows, generators and tableaus are those of a program that got its default tableau as an object."""
    monkeypatch.setattr(_streams, "COMPOSITE", fixed)
    monkeypatch.setattr(_streams, "EVENTS", events == "1")
    for k, q in enumerate((4, 6, 9, 12)):
        c = random_circuit(q, 4, 40, random.Random(k), detectors=True)
        for call in (lambda p: np.concatenate(p.sample_detectors(5), axis=1), lambda p: p.sample_detectors(700)[0],
                     lambda p: p.sample_measurements(5), lambda p: p.simulate(shots=3), lambda p: p.simulate()):
            seen = []
            for tableau in (None, WeylTableau(4, q)):
                p = Program(c, tableau)
                assert (type(p.__dict__["initial_tableau"]) is PendingWeyl) == (tableau is None)
                for _ in range(2):
                    np.random.seed(k)
                    random.seed(k)
                    out = call(p)
                    out = out.tolist() if isinstance(out, np.ndarray) else repr(out)
                    seen.append((out, random.getstate(), np.random.get_state()[1].tolist(), outcomes(p, c),
                                 *(getattr(t, name).tolist() for t in (p.stabilizer_tableau, p.initial_tableau)
                                   for name in ("z_block", "x_block", "phase_vector"))))
            assert all(one == seen[0] for one in seen)
    p = Program(Circuit(3, 6))
    assert p._tableau_size() == (3, 6) and p._starts_in_basis_state() and type(p.__dict__["initial_tableau"]) is PendingWeyl
    other = pickle.loads(pickle.dumps(p))
    for one in (p, other, copy.deepcopy(p)):
        assert type(one.initial_tableau) is type(one.stabilizer_tableau) is WeylTableau
        assert np.array_equal(one.initial_tableau.z_block, np.eye(3))
    assert p.initial_tableau is p.initial_tableau is not p.stabilizer_tableau
    assert np.shares_memory(p.initial_tableau.z_block, p.stabilizer_tableau.z_block)      # as before
