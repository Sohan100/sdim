"""Tableau shots of long loops and of circuits with many unused qudits: the same rows as written out, in little memory."""
import copy
import pickle
import random
import signal
import subprocess
import sys
from time import perf_counter

import numpy as np
import pytest

from sdim import Program
from sdim import _backend
from sdim.stim_io import from_stim

LARGE = 2147483647


def _read(text, q):
    return from_stim(text) if q == 2 else from_stim(text, dimension=q)


def _written(lines):
    """The text with its loops written out. Loops are ("REPEAT", times, lines)."""
    out = []
    for line in lines:
        out += _written(line[2]) * line[1] if isinstance(line, tuple) else [line]
    return out


def _folded(lines):
    out = []
    for line in lines:
        out += [f"REPEAT {line[1]} {{", *_folded(line[2]), "}"] if isinstance(line, tuple) else [line]
    return out


def _checks(q, n):
    """Pair checks of a repetition code on n qudits, with ancillas behind them."""
    data, pairs = range(n), range(n - 1)
    if q == 2:
        return ["MXX " + " ".join(f"{i} {i + 1}" for i in range(0, n - 1, 2)), "MXX " + " ".join(f"{i} {i + 1}" for i in range(1, n - 1, 2))]
    return ["CX " + " ".join(f"{i} {n + i}" for i in pairs), "CX " + " ".join(f"{i + 1} {n + i}" for i in pairs),
            "MR " + " ".join(f"{n + i}" for i in pairs), "M " + str(data[0])]


def _texts(q):
    checks, n = _checks(q, 41), 41
    start = "MX " + " ".join(map(str, range(n)))
    yield [start, ("REPEAT", 2000, [*checks, "MX 0"])]                                      # all rounds after a few are the same
    yield [start, ("REPEAT", 700, [*checks, "MX 0", "MX 3", "M 3"])]                       # new coins in each round
    yield [start, ("REPEAT", 30, [*checks, ("REPEAT", 60, ["MX 1 2", "M 2 1"]), "H 4", *checks]), "M 0 1 2 3 4", *checks]
    yield ["H 0", ("REPEAT", 900, ["M " + " ".join(map(str, range(n))), "R 0 1", "H 0", "CX 0 1", "MR 1"]), ("REPEAT", 1500, [start]), "M 5"]
    yield [("REPEAT", 5, [("REPEAT", 7, [start, ("REPEAT", 50, [*checks, "S 7", "MX 7"])])]), "M 7"]


def _shot(circuit, seed):
    random.seed(seed)
    program = Program(circuit)
    row = program.sample_measurements(1, method="tableau")
    return program, row, random.getrandbits(64)


@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_shots_of_loops_are_those_of_the_written_out_circuit(q):
    for seed, lines in enumerate(_texts(q)):
        loops, plain = _read("\n".join(_folded(lines)) + "\n", q), _read("\n".join(_written(lines)) + "\n", q)
        one, row, after = _shot(loops, seed)
        two, want, then = _shot(plain, seed)
        assert row.dtype == want.dtype and np.array_equal(row, want) and after == then
        later = []
        for program in (one, two):
            random.seed(99)
            later.append(program.sample_measurements(1, method="tableau"))
        assert np.array_equal(*later)
        for other in (pickle.loads(pickle.dumps(loops)), copy.deepcopy(loops)):
            assert np.array_equal(_shot(other, seed)[1], want)


@pytest.mark.parametrize("q", [2, 3, LARGE])
@pytest.mark.parametrize("outer", [1, 40])
def test_many_loops_one_after_the_other(q, outer):
    r = random.Random(q)
    bodies = [["M 0 1", "H 1"], ["H 1", "CX 1 2", "M 1 2"], ["X 0 1 2", "M 0 1 2 3 4"], ["MR 1", ("REPEAT", 3, ["H 2", "M 2"])], ["S 1"]]
    loops = [("REPEAT", r.choice([2, 5, 30, 90]), r.choice(bodies)) for _ in range(300)]
    lines = ["H 0", "M 0", ("REPEAT", outer, [*loops, "M 0"]), "M 0 1 2"]
    _, row, left = _shot(_read("\n".join(_folded(lines)), q), 5)
    _, written, left_written = _shot(_read("\n".join(_written(lines)), q), 5)
    assert np.array_equal(row, written) and left == left_written


@pytest.mark.skipif(_backend._native() is None, reason="NumPy and numba write the rounds out")
def test_the_time_of_many_loops_grows_with_their_number():
    def time(loops):
        text = "H 0\nM 0\n" + "REPEAT 40 {\nM 0 1\nH 1\n}\n" * loops
        taken = []
        for _ in range(3):
            program = Program(from_stim(text))
            begin = perf_counter()
            program.sample_measurements(1, method="tableau")
            taken.append(perf_counter() - begin)
        return min(taken)

    time(10)
    assert time(40000) < 40 * time(4000)        # about 10 times, and 100 if each loop looked at all others


@pytest.mark.parametrize("q", [2, 3])
def test_results_and_tableau_after_a_long_loop(q):
    lines = [*_texts(q)][1]
    one = _shot(_read("\n".join(_folded(lines)) + "\n", q), 3)[0]
    two = _shot(_read("\n".join(_written(lines)) + "\n", q), 3)[0]
    for mine, theirs in zip(one.measurement_results, two.measurement_results, strict=True):
        assert repr(mine) == repr(theirs)
    a, b = one.stabilizer_tableau, two.stabilizer_tableau
    assert type(a) is type(b) and np.array_equal(a.x_block, b.x_block) and np.array_equal(a.z_block, b.z_block)
    assert np.array_equal(a.phase_vector, b.phase_vector)


def test_a_loop_that_is_edited_after_the_shot():
    lines = [*_texts(2)][0]
    loops, plain = (_read("\n".join(way(lines)) + "\n", 2) for way in (_folded, _written))
    _shot(loops, 1), _shot(plain, 1)
    for circuit in (loops, plain):
        circuit.add_gate("H", 0)
        circuit.add_gate("M", 0)
    assert np.array_equal(_shot(loops, 2)[1], _shot(plain, 2)[1])


@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_unused_qudits_change_no_result(q):
    text = "H 0\nCX 0 70\nMR 70\nM 0 3 70 {last}\nRX 9\nMX 9 3\nX 9\nM 9 3 {last}\n"
    small, wide = (_shot(_read(text.format(last=last), q), 5) for last in (80, 900))
    assert np.array_equal(small[1], wide[1]) and small[2] == wide[2]
    tableau = wide[0].stabilizer_tableau
    assert tableau.num_qudits == 901
    flags = [[result.deterministic for result in results] for results in _results_of(wide[0], [0, 3, 9, 70])]
    assert flags == [[result.deterministic for result in results] for results in _results_of(small[0], [0, 3, 9, 70])]


def _results_of(program, qudits):
    found = {}
    for qudit in program.measurement_results:
        for rounds in qudit:
            for result in rounds if isinstance(rounds, list) else [rounds]:
                found.setdefault(result.qudit_index, []).append(result)
    return [found[k] for k in qudits]


_PEAK = r"""
import random, sys
import numpy as np
from sdim import Program
from sdim.stim_io import from_stim

def status(key):
    with open("/proc/self/status") as lines:
        return next(int(line.split()[1]) / 1024 for line in lines if line.startswith(key))

def peak(text, q):
    circuit = from_stim(text) if q == 2 else from_stim(text, dimension=q)
    start = status("VmRSS")
    with open("/proc/self/clear_refs", "w") as file:
        file.write("5")
    row = Program(circuit).sample_measurements(1, method="tableau")
    return status("VmHWM") - start - row.nbytes / 2**20

Program(from_stim("H 0\nM 0\n")).sample_measurements(1, method="tableau")
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
@pytest.mark.skipif(_backend._native() is None, reason="NumPy and numba write the rounds out")
@pytest.mark.parametrize("text, q, most", [
    ("MX {all}\nREPEAT 1500 {{\nMXX {all}\nMX 0\n}}\n", 2, 60),
    ("M {all}\nREPEAT 1500 {{\nMZZ {all}\nM 0\n}}\n", 2, 60),
    ("MX {all}\nREPEAT 1500 {{\nMPP X0*X1 X2*X3 X4*X5\nMR {all}\nMX 0\n}}\n", 2, 60),
    ("MX {all}\nREPEAT 1500 {{\nCX 0 399\nMR 399\nMX {all}\n}}\n", 3, 60),
    ("Y 0\nM 20000\n", 2, 60),
    ("X 0\nM 20000\n", 3, 60),
])
def test_the_memory_of_a_shot_does_not_grow_with_the_rounds_or_unused_qudits(text, q, most):
    text = text.format(all=" ".join(map(str, range(400))))
    run = subprocess.run([sys.executable, "-c", f"{_PEAK}\nprint(peak({text!r}, {q}))"], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert float(run.stdout) < most


def _written_layers(n, layers, seed):
    """A text with few random records in each of many layers."""
    draws = random.Random(seed)
    lines = []
    for _ in range(layers):
        a, b = draws.sample(range(n), 2)
        lines += draws.choice([[f"H {a}", f"CX {a} {b}", f"M {a}"], [f"MX {a}", f"M {a}"], [f"R {a}", f"H {a}", f"M {a} {b}"],
                               [f"H {a}", f"M {a} {' '.join(map(str, range(0, n, 7)))}"]])
    return "\n".join([*lines, f"M {' '.join(map(str, range(n)))}", ""])


@pytest.mark.parametrize("n", [8, 40, 64, 192, 200, 256, 400])
def test_many_layers_with_few_random_records(n):
    text = _written_layers(n, 700, n)
    random.seed(1)
    first = Program(from_stim(text)).sample_measurements(1, method="tableau")
    circuit = from_stim(text)
    assert len(circuit.operations) > 700        # which makes the instructions, so the shot runs from them
    random.seed(1)
    assert np.array_equal(first, Program(circuit).sample_measurements(1, method="tableau"))


@pytest.mark.parametrize("last", ["M", "MX"])
def test_wide_texts_with_rewritten_gates(last):
    every = " ".join(map(str, range(8300)))
    text = f"Y {every}\nS 3 5\nH_XY 4\n{last} {every}\nM 7 4 7\n"
    rows = []
    for wide in (False, True):
        circuit = from_stim(text)
        if wide:
            assert len(circuit.operations)
        random.seed(4)
        program = Program(circuit)
        rows.append([program.sample_measurements(1, method="tableau") for _ in range(2)])
    assert np.array_equal(rows[0], rows[1])


def _parity_checks(kind, n, layers):
    """Checks of two qubits with an ancilla, whose outcomes are random (kinds 0 to 2) or the same in each round."""
    last, lines = n - 1, ["H " + " ".join(map(str, range(n)))]
    for i in range(layers):
        a, b = i % last, (5 * i + 2) % last
        b = (b + 1) % last if a == b else b
        if kind == 0:
            lines += [f"R {last}", f"CX {a} {last} {b} {last}", f"M {last}", f"MX {a}"]
        elif kind == 1:
            lines += [f"R {last}", f"H {last}", f"CZ {last} {a} {last} {b}", f"H {last}", f"MR {last}", f"H {a}", f"M {a}", f"H {a}"]
        elif kind == 2:
            lines += [f"SWAP {a} {last}", f"MX {last}", f"S {last}", f"CX {last} {b}", f"M {last} {b}"]
        else:
            lines += [f"R {last}", f"CX {i % 3} {last} {i % 3 + 1} {last}", f"M {last}"]
    return [*lines, "M " + " ".join(map(str, range(n)))]


@pytest.mark.parametrize("kind", range(4))
@pytest.mark.parametrize("n", [6, 64, 192, 256])
def test_written_out_parity_checks(kind, n):
    text = "\n".join(_parity_checks(kind, n, 1100))
    _, row, left = _shot(from_stim(text), 9)
    # With that many rounds a text never goes by columns.
    _, other, left_other = _shot(from_stim("REPEAT 200000 {\nX 0\nX 0\n}\n" + text), 9)
    assert np.array_equal(row, other) and left == left_other


@pytest.mark.parametrize("front", [40, 700])
@pytest.mark.parametrize("n", [8, 64, 192])
def test_random_layers_before_a_written_out_code(n, front):
    code = [f"CX {' '.join(f'{i} {i + 1}' for i in range(0, n - 1, 2))}", f"MR {' '.join(map(str, range(1, n, 2)))}"]
    text = "\n".join([_written_layers(n, front, 3), *code * 900, f"MX {' '.join(map(str, range(n)))}"])
    _, row, left = _shot(from_stim(text), 5)
    _, other, left_other = _shot(from_stim("REPEAT 200000 {\nX 0\nX 0\n}\n" + text), 5)
    assert np.array_equal(row, other) and left == left_other


@pytest.mark.skipif(_backend._native() is None, reason="tests the C++ shot")
def test_unused_qubits_cost_no_time():
    """A coin on one of many qubits goes to the columns of the tableau, where each qubit takes its share of every gate."""
    def seconds(n):
        text, best = "R 0\nH 0\nM 0\n" * 4000 + f"M {' '.join(map(str, range(n)))}\n", 1e9
        for _ in range(5):
            program = Program(from_stim(text))
            start = perf_counter()
            program.sample_measurements(1, method="tableau")
            best = min(best, perf_counter() - start)
        return best
    assert seconds(800) < 6 * seconds(64)


def _random_circuit(n, rounds, pairs=2):
    """Random gates on n qubits, one for each line, as most programs write a circuit. Each round has n * pairs gates of one qubit and as
    many of two, and then a measurement of all."""
    draws, lines = random.Random(n), []
    for _ in range(rounds):
        for _ in range(pairs * n):
            lines += [f"{draws.choice('HS')} {draws.randrange(n)}", "CX {} {}".format(*draws.sample(range(n), 2))]
        lines += [f"M {k}" for k in range(n)]
    return "\n".join([*lines, ""])


@pytest.mark.parametrize("n", [40, 100, 192, 260])
def test_random_circuits_with_one_gate_for_each_line(n):
    text = _random_circuit(n, 12)
    _, row, left = _shot(from_stim(text), 5)
    _, other, left_other = _shot(from_stim("REPEAT 200000 {\nX 0\nX 0\n}\n" + text), 5)
    assert np.array_equal(row, other) and left == left_other


@pytest.mark.skipif(_backend._native() is None, reason="tests the C++ shot")
def test_which_texts_go_to_the_columns_in_their_first_shot():
    native = _backend._native()

    def columns(text):
        return native.first_by_columns(native._CircuitCore.from_text(text, 2, 1 << 26))
    for n in (32, 64, 100, 128, 192):
        # With the longer rounds most places of the text have no measurement nearby.
        for rounds, pairs in ((2, 2), (20, 2), (60, 2), (4, 10), (8, 10), (16, 10), (20, 20)):
            assert columns(_random_circuit(n, rounds, pairs)), (n, rounds, pairs)
        every = "".join(f"{gate} {k}\n" for gate in "RHM" for k in range(n))
        assert all(columns(every * rounds) for rounds in (4, 5, 60))
        # Symbols leave out the rounds that repeat after a random start.
        start = "".join(f"H {k % n}\nM {k % n}\n" for k in range(600))
        assert not columns(start + ("".join(f"CX {k} {n - 1}\n" for k in range(n - 1)) + f"MR {n - 1}\n") * 300)


@pytest.mark.skipif(_backend._native() is None, reason="tests the C++ shot")
def test_short_texts_on_few_qubits_need_many_lines_with_a_measurement():
    native = _backend._native()

    def columns(text):
        return native.first_by_columns(native._CircuitCore.from_text(text, 2, 1 << 26))
    for n in (8, 16, 31):
        assert not columns("".join(f"H {k % n}\nM {k % n}\n" for k in range(512)) + "S 0\n" * 600)
        assert columns("".join(f"H {k % n}\nM {k % n}\n" for k in range(600)))
        # Many records, and few lines with them.
        every = " ".join(map(str, range(n)))
        assert not columns(f"H {every}\nM {every}\n" * 300 + "S 0\n" * 600)


_SHORT = [["X 0"], ["M 0"], ["H 0", "M 0"], ["H 0", "M 0", "H 0"], ["CX 0 1 2 1", "MR 1"], ["H 1", "CX 1 2", "M 1 2"], ["H 0 0", "M 0"],
          ["H 2", "R 2", "CX 2 0"]]


@pytest.mark.parametrize("q", [2, 3, 65537, LARGE])
@pytest.mark.parametrize("rounds", [2, 5, 8, 9, 10, 21, 33, 64, 65])
def test_short_loops_inside_a_loop(q, rounds):
    for body in _SHORT:
        lines = ["H 1", "CX 1 2", ("REPEAT", 40, [("REPEAT", rounds, body), "H 0", "CX 0 2", "M 0"]), ("REPEAT", rounds, body), "M 0 1 2"]
        rows = []
        for form in (_folded, _written):
            text = "\n".join(form(lines)) + "\n"
            rows.append(_shot(_read(text, q), 11)[1:])
        assert np.array_equal(rows[0][0], rows[1][0]) and rows[0][1] == rows[1][1]


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
@pytest.mark.skipif(_backend._native() is None, reason="tests the C++ shot")
@pytest.mark.parametrize("body", ["X 0\nM 0 70", "X 0\nMR 0 70\nX 1\nM 1"])
def test_ctrl_c_ends_a_long_loop_on_few_qudits(body):
    # The idle qudit 70 is left out, and the steps on the few others have to count as work too.
    core = _backend._native()._CircuitCore.from_text(f"REPEAT 8000000 {{\n{body}\n}}\n", 2147483647, 1 << 26)

    def stop(*_):
        raise KeyboardInterrupt

    def seconds(wait):
        before, handler = perf_counter(), signal.signal(signal.SIGALRM, stop)
        try:
            signal.setitimer(signal.ITIMER_REAL, wait)
            core.noiseless_records(1, _backend.native_isa())
        except KeyboardInterrupt:
            assert wait
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
        return perf_counter() - before
    whole = seconds(0)
    assert any(seconds(.02) < whole / 2 for _ in range(3)), whole
