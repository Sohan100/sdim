"""Program.simulate() for one shot without noise while sdim._streams.EVENTS is set: the shot of sdim._symbol_run.one_shot."""

import copy
import os
import pickle
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_object, _streams
from sdim._frame_forward import _runs_objects
from sdim._symbol_run import SymbolRun, one_shot
from sdim.stim_io import from_stim
from sdim._symbol_tableau import SymbolTableau

PRIMES = (2, 3, 5, 131, 65537, 2147483629)
SINGLES = ("H", "H_INV", "P", "P_INV", "X", "X_INV", "Z", "Z_INV")
PAIRS = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)


def random_circuit(rng, n, q, operations, scale=False):
    circuit = Circuit(n, q)
    for _ in range(operations):
        a, kind = rng.randrange(n), rng.random()
        if kind < 0.3:
            circuit.add_gate(rng.choice(("M", "M_X", "RESET")), a)
        elif kind < 0.6 and n > 1:
            circuit.add_gate(rng.choice(PAIRS), a, (a + rng.randrange(1, n)) % n)
        elif kind < 0.65 and scale:
            circuit.add_gate("MUL", a, a=rng.randrange(1, q))
        else:
            circuit.add_gate(rng.choice(SINGLES), a)
    circuit.add_gate("M", list(range(n)))
    return circuit


def in_order(circuit, results):
    """The results that a program keeps, in the order of the circuit."""
    rounds = [iter(own) for own in results]
    return [next(rounds[op.qudit_index])[0] for op in circuit.operations if op.gate_id in (14, 15, 16)]


def seed_of(state: int) -> int:
    """The seed that a call draws after random.seed(state)."""
    return random.Random(state).getrandbits(64)


def check(circuit, program, state, reference=None):
    """One call against one_shot, the flags of the forms and a tableau with the same outcomes."""
    random.seed(state)
    before = np.random.get_state()[2]
    flat = program.simulate(shots=1)
    after = random.Random(state)
    after.getrandbits(64)
    assert random.getstate() == after.getstate() and np.random.get_state()[2] == before
    kept = program.measurement_results
    assert [r for own in kept for (r,) in own] == flat and [r.qudit_index for r in flat] == sorted(r.qudit_index for r in flat)
    ordered = in_order(circuit, kept)
    assert [r.measurement_value for r in ordered] == one_shot(copy.deepcopy(circuit), seed_of(state))[0].tolist()
    assert [r.deterministic for r in ordered] == (SymbolRun(circuit).random < 0).tolist()
    return kept, program.stabilizer_tableau


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("scale", (False, True))
def test_random_circuits(q, scale):
    rng = random.Random(q)
    for case in range(25):
        n = rng.choice((1, 2, 5, 12, 40))
        circuit = random_circuit(rng, n, q, rng.randrange(1, 6 * n + 10), scale)
        kept, tableau = check(circuit, Program(circuit), case)
        # The gate loop in Python with the same outcomes.
        random.seed(case)
        slow = Program(circuit)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("sdim.tableau.tableau_runner._NATIVE_RUN", False)
            slow.simulate(shots=1)
        assert slow.measurement_results == kept
        for name in ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector"):
            assert np.array_equal(getattr(slow.stabilizer_tableau, name), getattr(tableau, name)), name


@pytest.mark.parametrize("q", (2, 3, 131, 65537))
def test_later_calls_take_the_same_shots(q):
    """The forms of the fourth call and the frame of the eighth, on one program and on new ones, and after a change."""
    rng = random.Random(q)
    for n, operations in ((6, 60), (300, 4000)):
        circuit = random_circuit(rng, n, q, operations)
        program = Program(circuit)
        for state in range(12):
            random.seed(state)
            program.simulate()
            found = in_order(circuit, program.measurement_results)
            assert [r.measurement_value for r in found] == SymbolRun(circuit).sample(1, seed_of(state))[0].tolist()
            assert [r.deterministic for r in found] == (SymbolRun(circuit).random < 0).tolist()
        circuit.add_gate("H", 0)
        circuit.add_gate("M", 0)
        check(circuit, program, 99)


def test_a_frame_that_is_kept():
    """Outcomes with long forms, so that call 8 keeps a frame."""
    circuit = Circuit(400, 2)
    rng = random.Random(4)
    for _ in range(3):
        circuit.add_gates("H", list(range(400)))
        for a in range(400):
            circuit.add_gate("CNOT", a, (a + rng.randrange(1, 400)) % 400)
        circuit.add_gates("M", list(range(0, 400, 2)))
        circuit.add_gates("RESET", list(range(1, 400, 5)))
    circuit.add_gates("M", list(range(400)))
    program = Program(circuit)
    for state in range(12):
        check(circuit, program, state)


@pytest.mark.parametrize("q", (2, 3, 5, 131))
def test_a_circuit_from_text_with_loops(q):
    """A text that nobody has read, whose rounds repeat, and the same circuit without its loops."""
    text = "R 0 1 2\nH 0\nREPEAT 50 {\nCX 0 2\nM 2\nR 2\nMX 1\nM 1\nDETECTOR rec[-1]\n}\nM 0 1 2\n"
    made = from_stim(text, dimension=q)
    plain = Circuit(3, q)
    for op in made.operations:
        if op.gate_id <= 16:
            plain.add_gate(op.name, op.qudit_index, op.target_index)
    fresh = from_stim(text, dimension=q)
    for state in range(5):
        random.seed(state)
        program = Program(fresh)
        program.simulate()
        kept, tableau = check(plain, Program(plain), state)
        assert program.measurement_results == kept
        for name in ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector"):
            assert np.array_equal(getattr(program.stabilizer_tableau, name), getattr(tableau, name)), name


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_the_row_of_the_record_sampler(q, monkeypatch):
    """The same seed gives the row of sample_measurements, also with more than 1,024 random outcomes."""
    circuit = random_circuit(random.Random(q), 5, q, 60)
    long = Circuit(2, q)
    for _ in range(1100):
        long.add_gates("H", [0, 1])
        long.add_gates("M", [0, 1])
    monkeypatch.setattr("sdim._frame_forward._draw_seed", lambda: seed_of(8))
    for one in (circuit, long):
        rows = Program(one).sample_measurements(3)
        kept, _ = check(one, Program(one), 8)
        assert [r.measurement_value for r in in_order(one, kept)] == rows[0].tolist()


@pytest.mark.parametrize("option", ("show_gate", "verbose", "show_measurement"))
def test_printing_changes_no_value(option, capsys):
    circuit = random_circuit(random.Random(1), 3, 3, 30)
    random.seed(5)
    plain = Program(circuit).simulate()
    random.seed(5)
    assert Program(circuit).simulate(**{option: True}) == plain
    assert capsys.readouterr().out


@pytest.mark.parametrize("q", (2, 3))
def test_a_copied_program_gives_the_same_shot(q):
    """A copy has its start as a tableau, as the program has after somebody has read it."""
    circuit = random_circuit(random.Random(2), 5, q, 60)
    kept, tableau = check(circuit, Program(circuit), 4)
    program = Program(circuit)
    for one in (copy.deepcopy(program), pickle.loads(pickle.dumps(program)), program):
        again, same = check(circuit, one, 4)
        assert again == kept and np.array_equal(same.phase_vector, tableau.phase_vector)
    random.seed(4)
    program.simulate(shots=np.int64(1))
    assert program.measurement_results == kept


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_a_circuit_in_two_parts(q):
    """Two circuits, and a start that a first circuit has prepared, give the shot of the joined circuit."""
    rng = random.Random(q)
    first, second, joined = Circuit(4, q), Circuit(4, q), Circuit(4, q)
    for part in (first, second):
        for _ in range(30):
            a, b = rng.sample(range(4), 2)
            calls = [(rng.choice(SINGLES), a), (rng.choice(PAIRS), a, b)] + ([("M", b), ("RESET", a)] if part is second else [])
            for call in calls:
                part.add_gate(*call)
                joined.add_gate(*call)
    kept, _ = check(joined, Program(joined), 6)
    two = Program(first)
    two.append_circuit(second)
    prepared = Program(first)
    prepared.simulate()
    for program in (two, Program(second, prepared.stabilizer_tableau)):
        random.seed(6)
        program.simulate()
        assert program.measurement_results == kept


@pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")
@pytest.mark.parametrize("q", (2, 3, 65537))
def test_a_circuit_whose_operations_were_read(q):
    """It still runs in C++, with a tableau that is made when it is read."""
    circuit = random_circuit(random.Random(q), 6, q, 80)
    expected, _ = check(circuit, Program(copy.deepcopy(circuit)), 2)
    circuit.operations[0]
    program = Program(circuit)
    random.seed(2)
    program.simulate()
    assert program.measurement_results == expected
    # With numba's JIT off a single shot runs on the tableau, which is then there at once.
    assert ("_lazy_tableau" in vars(program)) == _runs_objects()


@pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")
@pytest.mark.parametrize("q", PRIMES)
def test_the_column_shot_and_the_run_with_symbols_agree(q, monkeypatch):
    """Both sides of the limit in qudits give the same shot."""
    rng = random.Random(q)
    for case in range(12):
        n = rng.choice((1, 3, 20, 70, 140))
        circuit = random_circuit(rng, n, q, rng.randrange(1, 5 * n + 10))
        found = []
        for limit in (0, n, n + 1):
            monkeypatch.setattr("sdim._symbol_run._SYMBOLS_FROM", limit)
            kept, tableau = check(circuit, Program(copy.deepcopy(circuit)), case)
            found.append((kept, tableau.x_block.tolist(), tableau.z_block.tolist(), tableau.phase_vector.tolist()))
        assert found[0] == found[1] == found[2]


def test_private_draws_stay_private():
    """The tableau with symbols runs a shot with a generator of its own."""
    circuit = random_circuit(random.Random(1), 3, 3, 30)
    before = random.getstate()
    SymbolTableau(circuit)
    assert random.getstate() == before


def old_and_new(make, monkeypatch, **options):
    found = []
    for events in (False, True):
        monkeypatch.setattr(_streams, "EVENTS", events)
        random.seed(3)
        np.random.seed(3)
        program = make()
        made = program.simulate(shots=1, **options)
        found.append((str(made), str(program.measurement_results), random.getstate(), np.random.get_state()[1:3][1]))
    return found


@pytest.mark.parametrize("q", (2, 3, 4, 6))
def test_what_keeps_the_draws(q, monkeypatch):
    """Noise, options that ask for the tableau, a subclass and composite q."""
    class Own(Program):
        def apply_gate(self, *args, **kwargs):
            return super().apply_gate(*args, **kwargs)

    circuit = random_circuit(random.Random(1), 3, q, 40)
    noisy = random_circuit(random.Random(1), 3, q, 40)
    noisy.add_gate("N1", 0, noise_channel="d", prob=0.5)
    noisy.add_gate("M", 0)

    cases = [(lambda: Program(noisy), {}), (lambda: Program(circuit), {"force_tableau": True}),
             (lambda: Program(circuit), {"record_tableau": True}), (lambda: Own(circuit), {})]
    if q in (4, 6):
        cases.append((lambda: Program(circuit), {}))
    for make, options in cases:
        old, new = old_and_new(make, monkeypatch, **options)
        assert old == new, options


def test_errors_draw_nothing():
    circuit = Circuit(2, 3)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    program = Program(circuit)
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    random.seed(1)
    state = random.getstate()
    with pytest.raises(ValueError):
        program.simulate()
    assert random.getstate() == state


@pytest.mark.parametrize("q", (2, 3, 4, 5, 2147483629))
def test_the_law_of_the_outcomes(q):
    """Two equal outcomes of a pair and a free one: every pair of values is equally often, or every pair of quarters at a large q."""
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("H", 2)
    circuit.add_gate("M", 2)
    parts = q if q < 100 else 4
    counts, shots, program = np.zeros((parts, parts)), 400 * parts ** 2, Program(circuit)
    random.seed(12)
    np.random.seed(12)
    for _ in range(shots):
        a, b, c = (r.measurement_value for r in program.simulate())
        assert a == b
        counts[a * parts // q, c * parts // q] += 1
    chi = ((counts - shots / parts ** 2) ** 2 / (shots / parts ** 2)).sum()
    free = parts ** 2 - 1
    assert abs(chi - free) < 5 * (2 * free) ** 0.5


@pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")
@pytest.mark.parametrize("q", (2, 3, 131, 65537))
@pytest.mark.parametrize("gate", ("H", "MUL"))
def test_a_first_call_loads_no_numba(q, gate):
    code = (f"import sys\nfrom sdim import Circuit, Program, _streams\n_streams.EVENTS = True\nfor n in (3, 40, 800):\n"
            f"    c = Circuit(n, {q})\n    c.add_gate('H', 0)\n    c.add_gate('{gate}', 1{', a=1' if gate == 'MUL' else ''})\n"
            f"    c.add_gate('M', [0, 1])\n    c.add_gate('RESET', 1)\n    p = Program(c)\n    p.simulate()\n"
            f"    p.stabilizer_tableau\nassert 'numba' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, env=os.environ)


NAMES = {"X": 1, "Y": 1, "Z": 1, "H": 1, "S": 1, "S_DAG": 1, "I": 1, "SQRT_X": 1, "C_XYZ": 1, "CX": 2, "CZ": 2, "SWAP": 2, "CY": 2,
         "ISWAP": 2, "SQRT_XX": 2, "M": 1, "MX": 1, "MY": 1, "R": 1, "RX": 1, "MR": 1, "MRX": 1}


def random_text(rng, n, lines):
    """Lines of Stim's gates on some of n qubits, with a loop in the middle, and M on all of them."""
    out = []
    for _ in range(lines):
        name = str(rng.choice([a for a in NAMES if n > 1 or NAMES[a] == 1]))
        size = NAMES[name] * int(rng.integers(1, max(n // 3, 1) + 1))
        out.append(f"{name} " + " ".join(map(str, rng.permutation(n)[:max(size // NAMES[name], 1) * NAMES[name]])))
    third, rounds = lines // 3, int(rng.choice([1, 2, 7, 40]))
    out[third:2 * third] = [f"REPEAT {rounds} {{", *out[third:2 * third], "}"]
    return "\n".join(["Y 0", *out, "M " + " ".join(map(str, range(n)))])


def shot(program, state):
    random.seed(state)
    flat = [(r.qudit_index, r.deterministic, r.measurement_value) for r in program.simulate(shots=1)]
    return flat, random.getstate(), program.stabilizer_tableau.x_block.tolist(), program.stabilizer_tableau.phase_vector.tolist()


@pytest.mark.parametrize("n", (1, 2, 7, 63, 64, 65, 128, 129, 192, 193, 255, 256, 257))
def test_a_text_and_its_arrays_give_the_same_shots(n):
    """The object of a text runs on columns or with symbols, by its size and its rounds. The shots are those of the arrays."""
    rng = np.random.default_rng(n)
    for _ in range(4 if n < 100 else 2):
        text = random_text(rng, n, int(rng.integers(6, 40)))
        unread, read = from_stim(text), from_stim(text)
        assert len(read.operations)
        texts, arrays = Program(unread), Program(read)
        for state in range(6):
            assert shot(texts, state) == shot(arrays, state)
            if state == 1:              # the operations that the first shots have read are not those of the circuit any more
                for circuit in (unread, read):
                    circuit.add_gate("H", n - 1)
                    circuit.add_gate("M", n - 1)
                texts, arrays = Program(unread), Program(copy.deepcopy(read))


@pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
def test_threads_share_what_the_shots_have_read():
    text = random_text(np.random.default_rng(5), 200, 30)
    isa = _backend.native_isa()

    def rows(circuits):
        cores = [_circuit_object.held_core(circuit)[0] for circuit in circuits]
        return lambda k: cores[k].noiseless_records(k, isa).row().tolist()

    expected = [rows([from_stim(text) for _ in range(8)])(k) for k in range(8)]
    with ThreadPoolExecutor(8) as pool:
        for _ in range(20):
            assert list(pool.map(rows([from_stim(text)] * 8), range(8))) == expected


def test_tableau_shots_of_a_text_and_its_arrays():
    """The object draws the bits that the arrays draw, before and after it has read its operations, and after an edit."""
    rng = np.random.default_rng(11)
    for n in (1, 5, 64, 200, 300):
        text = random_text(rng, n, 24)
        unread, read = from_stim(text), from_stim(text)
        assert len(read.operations)
        for change in range(2):
            texts, arrays = Program(unread), Program(read)
            for state in range(5):
                got = []
                for program in (texts, arrays):
                    random.seed(state)
                    row = program.sample_measurements(1, method="tableau")
                    kept = [(r.deterministic, r.measurement_value) for own in program.measurement_results for (r,) in own]
                    got.append((row.dtype, row.tolist(), kept, random.getstate(), program.stabilizer_tableau.phase_vector.tolist()))
                assert got[0] == got[1]
            for circuit in (unread, read):
                circuit.add_gate("H", 0)
                circuit.add_gate("M", 0)


@pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
def test_which_tableau_shots_run_on_columns():
    """Columns need n^2 / 2 bytes, so a circuit on many qubits only gets them if it has always had them, as with a Y."""
    def text(n, first, random_ones=0, depth=0):
        qubits = " ".join(map(str, range(n)))
        pairs = f"CX {qubits}\n" * depth
        return f"{first}\nX {qubits}\n" + (f"H {' '.join(map(str, range(random_ones)))}\n" if random_ones else "") + pairs + f"M {qubits}"

    def on_columns(circuit):
        program = Program(circuit)
        for _ in range(2):
            row = program.sample_measurements(1, method="tableau")
        assert row.shape[1] >= circuit.num_qudits
        return _circuit_object.held_core(circuit)[0].tableau_columns()

    assert on_columns(from_stim(text(300, "I 0")))
    assert on_columns(from_stim(text(3000, "I 0", 1500)))
    assert on_columns(from_stim(text(3000, "I 0", depth=10)))
    assert not on_columns(from_stim(text(4000, "I 0")))
    assert not on_columns(from_stim(text(6000, "I 0", 6000)))
    for first in ("Y 0", "SQRT_XX 0 1", "SQRT_Z 0"):
        assert on_columns(from_stim(text(6000, first)))
    assert not on_columns(from_stim("H 0 1\nREPEAT 1000 {\nCX 0 1\nMR 1\n}\nM 0"))


@pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
@pytest.mark.parametrize("rounds, n", ((400, 3), (400, 80), (3, 300)))
def test_the_fourth_shot_needs_no_arrays(rounds, n):
    """The forms come from the object, whether the rounds repeat or not, and so do the shots after them."""
    rng = np.random.default_rng(rounds + n)
    pairs = " ".join(map(str, rng.permutation(n)[:n // 2 * 2]))
    text = f"Y 0\nREPEAT {rounds} {{\nH {' '.join(map(str, range(0, n, 2)))}\nCX {pairs}\nS 1\nMR 0\n}}\nM {' '.join(map(str, range(n)))}"
    unread, read = from_stim(text), from_stim(text)
    assert len(read.operations)

    def refused(*args):
        raise AssertionError("the arrays were made")

    store = unread.__dict__["operations"]
    store.unread = (refused, *store.unread[1:])
    texts, arrays = Program(unread), Program(read)
    for state in range(7):
        random.seed(state)
        got = [r.measurement_value for r in texts.simulate(shots=1)]
        random.seed(state)
        assert got == [r.measurement_value for r in arrays.simulate(shots=1)]
    core = _circuit_object.held_core(unread)[0]
    assert core.wants_forms() == 0 and core.kept_shots(0, "scalar") is None
