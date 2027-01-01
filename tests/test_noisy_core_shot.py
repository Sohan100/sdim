"""The noisy shot of the circuit object: today's rows, and both generators left where today's shot leaves them."""
import math
import random
import threading
import time
from fractions import Fraction

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _object_shot
from sdim._circuit_core import core_of_text, held_of, new_core, noisy_records, noisy_shot
from sdim.program import MeasurementResult, _fast_result_class
from sdim.stim_io import from_stim
from sdim.tableau.tableau_prime import PendingIdentity
from sdim.tableau.tableau_runner import LazyTableau

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")

PRIMES = 2, 3, 5, 131, 32771, 2147483629


@pytest.fixture(autouse=True)
def older_way(monkeypatch):
    """Program runs its shots without the object here, so that there is something to compare with."""
    monkeypatch.setattr(_object_shot, "tableau_shot", lambda *_: None)


def states():
    key = np.random.get_state()
    return random.getstate(), key[1].tolist(), key[2:]


def seed(value):
    random.seed(value)
    np.random.seed(value)


def tableau_of(core, records):
    lazy = LazyTableau.after(PendingIdentity(core.num_qudits, core.dimension))
    lazy.records = records
    return lazy.materialize()


def bytes_of(tableau):
    return [(key, value.dtype, value.shape, value.tobytes()) if isinstance(value, np.ndarray) else (key, value)
            for key, value in tableau.__getstate__().items()]


def compare(circuit, core, seeds, objects=()):
    """The row, the tableau, the results and both generators. The first shot's tableau is read after the other shots."""
    kept = []
    for value in seeds:
        seed(value)
        program = Program(circuit)
        want = program.sample_measurements(1, method="tableau")
        after = states()
        seed(value)
        records = noisy_records(core, objects)
        assert records is not None
        got = records.row()
        assert got.dtype == want.dtype and got.shape == want.shape
        np.testing.assert_array_equal(got, want)
        assert states() == after
        groups = [[] for _ in range(core.num_qudits)]
        records.results(MeasurementResult, _fast_result_class(MeasurementResult), groups, False)
        assert groups == program.measurement_results
        kept.append((records, bytes_of(program.stabilizer_tableau)))
        assert states() == after
    for records, want in kept:
        for _ in range(2):
            assert bytes_of(tableau_of(core, records)) == want


def add_table(c, rng, q, a, b):
    kind = rng.randrange(6 if q < 4 else 5)
    if kind == 0:
        c.add_gate("N1", a, pauli_probs={(1, 0): 0.2, (q - 1, 1): 0.3, (0, 1): 0.1})
    elif kind == 1:
        c.add_gate("N2", a, b, pauli_probs={(1, 0, 0, q - 1): 0.4, (0, 0, 1, 1): 0.3})
    elif kind == 2:
        c.add_gate("N1", a, pauli_probs={"X*": 0.4, "Z*": 0.3})
    elif kind == 3:
        c.add_gate("N2", a, b, pauli_probs={"X*,Z*": 0.4, "Z*,X*": 0.2, "X*Z*,X*": 0.1} if q > 2 else {"X*,Z*": 0.4})
    elif kind == 4:
        c.add_gate("N1", a, pauli_probs={(1, 0): 1.0} if rng.random() < 0.5 else {})
    else:
        dist = [rng.random() for _ in range(q ** 4)]
        c.add_gate("N2", a, b, prob_dist=[x / sum(dist) for x in dist])


def random_circuit(rng, q, n, size, tables=False):
    """Gates, noise and measurements in any order, so that outcomes come behind errors and records depend on them."""
    c = Circuit(n, q)
    rates = 0.0, 0.03, 0.3, 0.75, 1.0
    for _ in range(size):
        a, b = rng.sample(range(n), 2)
        kind = rng.randrange(8)
        if kind < 2:
            c.add_gate(rng.choice(["H", "H_INV", "P", "P_INV", "X", "Z", "X_INV", "Z_INV"]), a)
        elif kind < 4:
            c.add_gate(rng.choice(["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]), a, b)
        elif kind == 4 and tables:
            add_table(c, rng, q, a, b)
        elif kind == 4:
            c.add_gate("N1", a, prob=rng.choice(rates), noise_channel=rng.choice("dfp"))
        elif kind == 5:
            c.add_gate("N2", a, b, prob=rng.choice(rates))
        elif kind == 6 and q > 2 and rng.random() < 0.3:
            c.add_gate("MUL", a, scalar=rng.randrange(1, q))
        else:
            c.add_gate(rng.choice(["M", "M", "M_X", "RESET"]), a)
    for a in range(n):
        c.add_gate("M", a)
    return c


@pytest.mark.parametrize("q", PRIMES)
def test_random_circuits_give_the_rows_and_generators_of_today(q):
    rng = random.Random(q)
    for k in range(40):
        circuit = random_circuit(rng, q, rng.choice([2, 3, 6]), rng.choice([10, 60, 200]))
        compare(circuit, held_of(circuit).core, [k, k + 1000])


@pytest.mark.parametrize("q", PRIMES)
def test_noise_with_tables(q):
    rng = random.Random(q + 1)
    for k in range(40):
        circuit = random_circuit(rng, q, rng.choice([2, 3, 6]), rng.choice([10, 60, 200]), True)
        held = held_of(circuit)
        compare(circuit, held.core, [k, k + 1000], held.objects)


@pytest.mark.parametrize("q", PRIMES)
def test_a_record_that_depends_on_a_random_outcome_behind_an_error(q):
    circuit = Circuit(2, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("N1", 0, prob=1.0, noise_channel="f")
    circuit.add_gate("M", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 1, prob=0.5, noise_channel="d")
    circuit.add_gate("M", 1)
    circuit.add_gate("M", 0)
    compare(circuit, held_of(circuit).core, range(20))


def test_the_tableau_after_the_circuit_has_changed():
    circuit = random_circuit(random.Random(8), 3, 4, 100)
    held = held_of(circuit)
    seed(3)
    program = Program(circuit)
    program.sample_measurements(1, method="tableau")
    want = bytes_of(program.stabilizer_tableau)
    seed(3)
    records = noisy_records(held.core)
    core, rows = held.core, held.core.rows()
    core.append_row(5, 1, [0], "", 0.0, 0, 0, -1, -1, False, "")
    core.append_row(16, 1, [1, 2], "", 0.0, 0, 0, -1, -1, False, "")
    assert core.rows() > rows
    assert bytes_of(tableau_of(core, records)) == want


def test_surface_code():
    stim = pytest.importorskip("stim")
    for d in (3, 5):
        text = str(stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=2 * d, after_clifford_depolarization=0.01,
                                          before_measure_flip_probability=0.02, after_reset_flip_probability=0.03))
        compare(from_stim(text), core_of_text(text), range(5))


LONG = "R 0 1 2 3\nREPEAT 2500 {\n    H 0\n    DEPOLARIZE1(0.001) 0 1\n    CX 0 1 2 3\n    DEPOLARIZE2(0.002) 0 1 2 3\n    M 1\n    R 1\n}\nM 0 1 2 3\n"


@pytest.mark.parametrize("q", [2, 3, 32771])
@pytest.mark.parametrize("long", [False, True])
def test_every_place_of_the_generators(q, long):
    """A shot draws only the words it needs, a long one in several blocks."""
    circuit = from_stim(LONG, q) if long else random_circuit(random.Random(3), q, 5, 400)
    core = held_of(circuit).core
    for words in (0, 1, 311, 621, 622, 623):
        rows = []
        for shot in (lambda: Program(circuit).sample_measurements(1, method="tableau"), lambda: noisy_shot(core)):
            seed(5)
            random.gauss(0, 1)          # leaves a second number for the next call
            np.random.normal()
            for _ in range(words):
                random.getrandbits(32)
                np.random.randint(0, 2**32, dtype=np.uint32)
            rows.append((shot().tolist(), states()))
        assert rows[0] == rows[1]


def test_generators_that_somebody_replaced(monkeypatch):
    core = core_of_text("X_ERROR(0.5) 0\nDEPOLARIZE2(0.5) 0 1\nM 0 1\n")
    assert noisy_shot(core) is not None
    for module, name in ((random, "uniform"), (random, "choice"), (np.random, "uniform"), (np.random, "randint")):
        with monkeypatch.context() as patch:
            old = getattr(module, name)
            patch.setattr(module, name, lambda *a, **k: old(*a, **k))
            assert noisy_shot(core) is None
    if hasattr(np.random, "set_bit_generator"):
        own = np.random.get_bit_generator()
        np.random.set_bit_generator(np.random.PCG64(1))
        try:
            assert noisy_shot(core) is None
        finally:
            np.random.set_bit_generator(own)


def test_circuits_of_the_older_ways_draw_nothing():
    circuit = Circuit(2, 3)
    circuit.add_gate("N1", 0, pauli_probs={(1, 0): 0.5})
    circuit.add_gate("M", 0)
    held = held_of(circuit)
    seed(1)
    before = states()
    assert noisy_shot(held.core) is None            # without the table
    assert noisy_shot(new_core(2, 6)) is None
    for params in ({"pauli_probs": {(1, 0): 1.5}}, {"pauli_probs": {(3, 0, 1): 0.5}}, {"prob_dist": [1.0]}):
        held.objects[0] = params
        assert noisy_shot(held.core, held.objects) is None
    assert states() == before


def test_a_long_shot_beside_another_thread():
    """No number comes twice, and none is lost, when somebody else draws in between."""
    core = core_of_text("REPEAT 60000 {\n    X_ERROR(0.001) 0 1 2 3\n}\nM 0 1 2 3\n")
    seed(4)
    drawn = [random.getrandbits(32) for _ in range(3_000_000)]
    seed(4)
    seen, stop = [], threading.Event()

    def other():
        while not stop.is_set() and len(seen) < 500_000:
            seen.append(random.getrandbits(32))

    thread = threading.Thread(target=other)
    thread.start()
    try:
        for _ in range(3):
            noisy_shot(core)
    finally:
        stop.set()
        thread.join()
    used = len(seen) + 3 * 2 * 4 * 60000
    follow = iter(drawn[:used + 2 * 1000])      # an error can draw a little more
    assert all(value in follow for value in seen)
    after = random.getrandbits(32)
    assert after in drawn[used:used + 2000]


def rounds_text(rng):
    """
    Loops whose rounds the kernel may leave out. Some qudits are entangled and never used again, others come back at the end, and
    errors fall inside of rounds that repeat and go through their gates.
    """
    n = rng.randint(3, 8)
    kept, *dropped = rng.sample(range(n - 1), n - 1)
    lines = []

    def some(most, among):
        for _ in range(rng.randint(0, most)):
            a, b = rng.sample(among, 2)
            lines.append(rng.choice((f"{rng.choice(['H', 'S', 'X', 'Z'])} {a}", f"{rng.choice(['CX', 'CZ', 'SWAP'])} {a} {b}")))

    some(3 * n, range(n - 1))
    for a in dropped:
        lines.append(rng.choice((f"CX {kept} {a}", f"CX {a} {kept}", f"CZ {a} {kept}")))
        if rng.random() < 0.4:
            lines.append(f"{rng.choice(['MX', 'M', 'H', 'R'])} {a}")
    lines += [rng.choice(("H", "S", "I")) + f" {kept}", f"M {kept}"]
    for _ in range(rng.randint(1, 2)):
        lines.append(f"REPEAT {rng.choice((5, 8, 21, 40))} {{")
        lines.append(rng.choice((f"X {kept}", f"S {kept}", f"Z {kept}", f"CX {kept} {n - 1}", "TICK")))
        if rng.random() < 0.3:
            some(3, [kept, n - 1, *dropped[:1]])
        for _ in range(rng.randint(0, 2)):
            a, b = rng.sample(range(n), 2)
            p = rng.choice((0.01, 0.1))
            lines.append(rng.choice((f"X_ERROR({p}) {a}", f"Z_ERROR({p}) {a}", f"DEPOLARIZE1({p}) {a}", f"DEPOLARIZE2({p}) {a} {b}")))
        lines += [f"{rng.choice(['M', 'M', 'MR', 'R'])} {n - 1}", "}"]
    lines.append(rng.choice((f"M {kept}", "M " + " ".join(map(str, range(n))), f"MX {kept}")))
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("q", PRIMES)
def test_rounds_that_are_left_out(q):
    for k in range(150):
        text = rounds_text(random.Random(1000 * q + k))
        core = core_of_text(text, q)
        assert core is not None
        compare(from_stim(text, q), core, (k,))


def coins_text(rng):
    """Loops with a RESET whose random outcome only its record shows, next to others whose outcome changes other qudits."""
    n = rng.randint(3, 7)
    lines = []

    def some(most, among):
        for _ in range(rng.randint(0, most)):
            a, b = rng.sample(among, 2)
            lines.append(rng.choice((f"{rng.choice(['H', 'S', 'X', 'Z'])} {a}", f"{rng.choice(['CX', 'CZ', 'SWAP'])} {a} {b}")))

    some(4 * n, range(n))
    if rng.random() < 0.7:
        lines.append("M " + " ".join(map(str, rng.sample(range(n), rng.randint(1, n)))))
    for _ in range(rng.randint(1, 2)):
        a, *others = rng.sample(range(n), n)
        lines.append(f"REPEAT {rng.choice((5, 7, 8, 21, 30))} {{")
        lines.append(rng.choice((f"H {a}", "TICK", f"S {a}")))
        for b in rng.sample(others, rng.randint(0, 2)):
            lines.append(rng.choice((f"CX {a} {b}", f"CX {b} {a}", f"CZ {a} {b}")))
        if rng.random() < 0.3:
            some(2, others)
        for _ in range(rng.randint(0, 2)):
            b, c = rng.sample(range(n), 2)
            lines.append(rng.choice((f"X_ERROR(0.05) {b}", f"Z_ERROR(0.05) {b}", f"DEPOLARIZE2(0.05) {b} {c}")))
        lines += rng.choice(([f"MX {a}", f"R {a}"], [f"MX {a}", f"S {a}", f"R {a}"], [f"R {a}"], [f"H {a}", f"R {a}"], [f"MX {a}", f"MR {a}"]))
        if rng.random() < 0.4:
            lines.append(f"M {rng.choice(others)}")
        lines.append("}")
        some(2, range(n))
    lines.append(f"{rng.choice(['M', 'MX'])} " + " ".join(map(str, range(n))))
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("q", PRIMES)
def test_rounds_with_coins_are_left_out(q):
    for k in range(200):
        text = coins_text(random.Random(1000 * q + k))
        compare(from_stim(text, q), core_of_text(text, q), (k,))


@pytest.mark.parametrize("q, text", [
    (3, "X 0\nSWAP 0 3\nREPEAT 30 {\nCX 3 0\nCX 0 1\nH 0\nR 0\n}\nM 0 1 2 3 4 5 6\n"),
    (5, "X 1\nREPEAT 30 {\nCX 1 2\nCX 2 0\nH 2\nR 2\n}\nM 0 1 2\n"),
])
def test_a_coin_waits_when_the_rounds_are_compared(q, text):
    """A qudit counts up from round to round. The columns are only those of the state once the last coin has gone into them."""
    compare(from_stim(text, q), core_of_text(text, q), range(5))


def untemper(y):
    """The word of the state that the Mersenne Twister gives out as y."""
    y ^= y >> 18
    y ^= (y << 15) & 0xefc60000
    x = y
    for _ in range(5):
        x = y ^ ((x << 7) & 0x9d2c5680)
    y = x & 0xffffffff
    x = y
    for _ in range(3):
        x = y ^ (x >> 11)
    return x & 0xffffffff


def set_first_fraction(k, rng, before=0):
    """Both generators give u = k / 2**53 as fraction number `before` (below 300)."""
    out = [rng.getrandbits(32) for _ in range(624)]
    out[2 * before] = (k >> 26) << 5 | rng.getrandbits(5)
    out[2 * before + 1] = (k & (1 << 26) - 1) << 6 | rng.getrandbits(6)
    key = [untemper(y) for y in out]
    random.setstate((3, (*key, 0), None))
    np.random.set_state(("MT19937", np.array(key, np.uint32), 0, 0, 0.0))


@pytest.mark.parametrize("q", (2, 3, 5, 2147483629))
@pytest.mark.parametrize("kind", ("N1", "N2", "table of N1", "table of N2"))
def test_fractions_on_a_bound(q, kind):
    rng = random.Random(q)
    rates = [0.5, 0.25, 0.1, 0.3, 1 / 3, 0.001, 0.75, 2.0 ** -53, 3 * 2.0 ** -53, 2.0 ** -30, 1 - 2.0 ** -53]
    for p in rates + [rng.random() * 1e-6 for _ in range(4)]:
        for before in 0, 3, 20:             # 20 is more than one group of 16 pairs
            c = Circuit(2, q)
            for _ in range(before):         # reads a fraction, never has an error here
                if kind.endswith("N2"):
                    c.add_gate("N2", 0, 1, prob=1e-300)
                else:
                    c.add_gate("N1", 0, prob=1e-300, noise_channel="f")
            bounds = [p * 0.5, p * 0.5 + p * 0.25]
            if kind == "N1":
                c.add_gate("N1", 0, prob=p, noise_channel=rng.choice("dfp"))
                bounds = [1.0 - p, p]
            elif kind == "N2":
                c.add_gate("N2", 0, 1, prob=p)
                bounds = [p]
            elif kind == "table of N1":
                c.add_gate("N1", 0, pauli_probs={(1, 0): p * 0.5, (1, 1): p * 0.25})
            else:
                c.add_gate("N2", 0, 1, pauli_probs={(1, 0, 0, 1): p * 0.5, (0, 1, 1, 0): p * 0.25})
            c.add_gate("M", [0, 1])
            c.add_gate("H", [0, 1])
            c.add_gate("M", [0, 1])
            held = held_of(c)
            for bound in bounds:
                edge = math.ceil(Fraction(bound) * 2 ** 53)
                for k in sorted({min(max(edge + step, 0), 2 ** 53 - 1) for step in (-2, -1, 0, 1)}):
                    state = rng.getstate()
                    set_first_fraction(k, rng, before)
                    want, after = Program(c).sample_measurements(1, method="tableau"), states()
                    rng.setstate(state)
                    set_first_fraction(k, rng, before)
                    assert np.array_equal(noisy_shot(held.core, held.objects), want) and states() == after


# Ancilla 1 reads Z of qudit 0, ancilla 2 the X of qudit 3.
CHECK_ROUNDS = """R 0 1 2 3
REPEAT 60 {
    DEPOLARIZE1(0.01) 0 3
    H 2
    CX 0 1 2 3
    H 2
    M 1 2
    R 1 2
}
M 0 3
"""


@pytest.mark.parametrize("q", [2, 3])
def test_how_many_operations_are_left_out(q):
    """Each pass of an inner loop leaves out as much as the first one, and so do rounds with errors or with coins."""
    inner = "REPEAT 40 {\n" + q * "X 0\n" + "M 2\nR 2\n}\n"

    def left_out(text):
        return noisy_records(core_of_text(text, q)).left_out()

    once = left_out("H 1\nM 1\n" + inner + "M 0\n")
    assert once > 100
    assert left_out("REPEAT 3 {\nH 1\nM 1\n" + inner + "M 0\n}\n") == 3 * once
    assert "MX 2" in CHECK_ROUNDS.replace("    H 2\n    M 1 2", "    M 1\n    MX 2")
    for text in CHECK_ROUNDS, CHECK_ROUNDS.replace("    H 2\n    M 1 2", "    M 1\n    MX 2"):
        assert left_out(text) > 300
        compare(from_stim(text, q), core_of_text(text, q), (1, 2))


@pytest.mark.parametrize("q", (3, 5, 257, 2147483629))
def test_one_round_with_another_scalar(q):
    for rounds in 7, 12, 24:
        for odd in range(rounds):
            for factor in q - 1, 2:
                c = Circuit(2, q)
                c.add_gate("X", 0)
                for r in range(rounds):
                    c.add_gate("MUL", 0, a=factor if r == odd else 1)
                    c.add_gate("M", 1)
                c.add_gate("M", 0)
                compare(c, held_of(c).core, (1,))


def test_many_equal_loops_in_a_row():
    """A loop looks back at the rounds before it, but not at those of the loop before, or this would take 14 s instead of 0.1."""
    core = core_of_text("REPEAT 8 {\nX 0 1 2 3\nM 1\n}\n" * 20000)
    start = time.perf_counter()
    assert noisy_shot(core).shape == (1, 160000)
    assert time.perf_counter() - start < 5
