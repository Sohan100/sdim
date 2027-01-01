"""The first shot without noise of a circuit that was read from a Stim text runs the text's own circuit object. It gives what every other way gives."""
import copy
import gc
import os
import pickle
import random
import signal
import subprocess
import sys
import threading
import time
import weakref

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _extension, _first_sample, _object_shot, stim_io
from sdim.__main__ import main
from sdim.program import SimulationOptions
from sdim.stim_io import from_stim

native = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
LOOPS = "R 0 1\nH 0\nREPEAT 5 {\nCX 0 1\nMR 1\nREPEAT 2 {\nMX 0\nM 0\n}\n}\nM 0 1\nDETECTOR rec[-1]\n"
CALLS = {
    "simulate": lambda p: p.simulate(1),
    "tableau": lambda p: p.sample_measurements(1, method="tableau"),
    "frame": lambda p: p.sample_measurements(1),
    "packed": lambda p: p.sample_measurements(1, dtype=np.uint8, bit_packed=p.circuits[0].dimension == 2),
}


def random_text(r: random.Random, q: int, n: int = 0) -> str:
    n, lines, records = n or r.choice([2, 3, 6, 11]), [], 0
    ones = ["H", "S", "X", "Z"] + ["C_XYZ", "SQRT_X", "Y"] * (q == 2)
    twos = ["CX", "CZ", "SWAP"] + ["ISWAP", "CY"] * (q == 2)
    measures = ["M", "MX", "MR"] + ["MY", "MRX"] * (q == 2)

    def block(depth):
        nonlocal records
        for _ in range(r.randint(2, 14)):
            kind, (a, b) = r.random(), r.sample(range(n), 2)
            if kind < .3:
                lines.append(f"{r.choice(ones)} {a}")
            elif kind < .55:
                lines.append(f"{r.choice(twos)} {a} {b}")
            elif kind < .75:
                lines.append(f"{r.choice(measures)} {a}")
                records += 1
            elif kind < .8:
                lines.append(f"R {a}")
            elif kind < .84 and q == 2:
                lines.append(f"MPP X{a}*Z{b}")
                records += 1
            elif kind < .845 and q == 2 and records:
                lines.append(f"CX rec[-1] {a}")
            elif kind < .9 and records:
                lines.append("DETECTOR rec[-1]")
            elif depth < 2:
                lines.append(f"REPEAT {r.choice([1, 2, 9])} {{")
                block(depth + 1)
                lines.append("}")

    block(0)
    return "\n".join([*lines, "M " + " ".join(map(str, range(n)))]) + "\n"


def tidy(made):
    if isinstance(made, np.ndarray):
        return made.dtype.str, made.shape, made.tolist()
    return [tidy(part) for part in made] if isinstance(made, list) else repr(made)


def outcome(call, program, seed: int):
    """What the call gives or raises, and what the generators and the tableau are after it. `program` can be a circuit."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        if not isinstance(program, Program):
            program = Program(program)
            program.__dict__["_first_row"] = True       # the way of the later calls, which makes a plan
        made = tidy(call(program))
    except Exception as error:
        made = type(error), str(error)
    draws = random.random(), np.random.random()
    return made, draws, None if type(made[0]) is type else str(program.stabilizer_tableau)


@pytest.mark.parametrize("name", CALLS)
@pytest.mark.parametrize("q", [2, 3, 7, 2147483647])
def test_the_first_shot_is_that_of_the_built_circuit(q, name):
    r = random.Random(q)
    for seed in range(40):
        text = random_text(r, q)
        try:
            program = Program(from_stim(text, q))
        except ValueError:                              # feedback
            continue
        got = outcome(CALLS[name], program, seed)
        other = from_stim(text, q)
        list(other.operations)                      # reads the text into the store
        assert got == outcome(CALLS[name], other, seed), text


Q = 2147483647
# Qudits 0 and 1 are in the sum of |j, -j>, so their outcomes add up to 0. The rows are those without the extension for the seed 5.
PAIR = ("H 0 3\nCX 0 1\nH 1\nH 1\nS 2\nREPEAT 3 {\nM 0 1\nDETECTOR rec[-1] rec[-2]\nMR 2\nDETECTOR rec[-1]\nMX 3\n}\n"
        "CZ 0 3\nH 3\nM 3 0\nMX 2\n")
PAIR_ROWS = {"simulate": (681167303, 396166112), "tableau": (1337671202, 548563996), "frame": (2146974701, 1513193992)}


def pair_row(first, last, resets=1):
    second = Q - first
    return 3 * [first, second, 0, *[0] * resets, 0] + [second, first, last]


@pytest.mark.parametrize("name", PAIR_ROWS)
def test_the_first_shot_at_the_largest_prime(name):
    built = Circuit(4, Q)
    for gate, *qudits in [("H", 0), ("H", 3), ("CNOT", 0, 1), ("H", 1), ("H", 1), ("P", 2)]:
        built.add_gate(gate, *qudits)
    for _ in range(3):
        for gate, qudit in [("M", 0), ("M", 1), ("M", 2), ("RESET", 2), ("M_X", 3)]:
            built.add_gate(gate, qudit)
    for gate, *qudits in [("CZ", 0, 3), ("H", 3), ("M", 3), ("M", 0), ("M_X", 2)]:
        built.add_gate(gate, *qudits)
    row = pair_row(*PAIR_ROWS[name])
    for circuit in from_stim(PAIR, Q), built:
        random.seed(5)
        np.random.seed(5)
        program = Program(circuit)
        made = CALLS[name](program)
        if name != "simulate":
            assert made.dtype == np.int64 and made.tolist() == [row]
            continue
        values = [[result.measurement_value for result in made if result.qudit_index == k] for k in range(4)]
        assert values[0][:4] == [row[0]] * 4 and values[1] == [row[1]] * 3 and values[2][-1] == row[-1] and values[3][-1] == row[-3]


@pytest.mark.parametrize("name", PAIR_ROWS)
def test_detectors_without_noise_are_0_at_the_largest_prime(name):
    r, texts = random.Random(4), [PAIR]
    for _ in range(12):
        n = r.choice([2, 5, 40])
        lines = ["H " + " ".join(map(str, range(n)))]
        for _ in range(r.randint(1, 3)):
            a, b = r.sample(range(n), 2)
            lines += [f"S {a}", f"CZ {a} {b}", f"MX {b}", f"CX {a} {n}", f"MR {n}", f"MR {n}", "DETECTOR rec[-1]"]
            # A copy of the outcome of `a` on a fresh qudit, turned into its negative by two H.
            lines += [f"M {a}", f"CX {a} {n}", f"H {n}", f"H {n}", f"M {n}", "DETECTOR rec[-1] rec[-2]", f"R {n}"]
        texts.append("\n".join(lines) + "\n")
    for seed, text in enumerate(texts):
        random.seed(seed)
        program = Program(from_stim(text, Q))
        made = CALLS[name](program)
        if name == "simulate":
            values = [result.measurement_value for result in made]
        else:
            values = made[0].tolist()
        assert values and all(0 <= value < Q for value in values)
        if name != "simulate":
            entries, records, sums = iter(values), [], []
            for line in flat_lines(text):
                gate, *targets = line.split()
                if gate == "DETECTOR":
                    sums.append(sum(records[int(target[4:-1])] for target in targets) % Q)
                for _ in targets if gate in ("M", "MX", "MR") else ():
                    records.append(next(entries))
                    if gate == "MR":
                        next(entries)       # that of the reset
                if gate == "R":
                    next(entries)
            assert sums and not any(sums) and next(entries, None) is None
        detectors = Program(from_stim(text, Q)).sample_detectors(1)[0]
        assert detectors.size and not detectors.any()


def flat_lines(text: str) -> list:
    """The lines of a text with loops of one level written out."""
    lines, found = text.splitlines(), []
    while lines:
        line = lines.pop(0)
        if line.startswith("REPEAT"):
            end = lines.index("}")
            lines = lines[:end] * int(line.split()[1]) + lines[end + 1:]
        else:
            found.append(line)
    return found


@pytest.mark.parametrize("way", [_first_sample.sample, main])
def test_the_command_line_at_the_largest_prime(way, tmp_path, capsys):
    path = tmp_path / "a.stim"
    path.write_text(PAIR)
    for shots in "1", "3":
        args = ["sample", "--in", str(path), "--dimension", str(Q), "--shots", shots]
        if way is not main:         # one byte for each record is too little here
            assert way(args) is None
            continue
        assert main(args) == 0
        lines = [line for line in capsys.readouterr().out.splitlines() if not line.startswith("sdim-")]
        rows = [list(map(int, line.split(","))) for line in lines]
        assert len(rows) == int(shots) and all(row == pair_row(row[0], row[-1], 0) for row in rows)


@pytest.mark.parametrize("n", [31, 32, 64, 65, 192, 193, 300])
def test_wide_texts_with_mostly_random_outcomes(n):
    """From 32 qubits on the first tableau shot of such a text runs by columns."""
    r = random.Random(n)
    for seed in range(4):
        order = r.sample(range(n), n)
        lines = ["H " + " ".join(map(str, order[: n - n // 4])), "CX " + " ".join(map(str, order[: n // 2 * 2])),
                 "Y " + " ".join(map(str, order[: n // 3])), "S " + " ".join(map(str, order[n // 2:])),
                 r.choice(["M ", "MX ", "MR ", "MY "]) + " ".join(map(str, r.sample(range(n), n // 2)))]
        text = "\n".join(lines) + "\n" + random_text(r, 2, n).replace("CX rec[-1]", "X")
        for name in ("tableau", "simulate"):
            other = from_stim(text)
            list(other.operations)
            program = Program(from_stim(text))
            assert outcome(CALLS[name], program, seed) == outcome(CALLS[name], other, seed), text
            if name == "tableau":
                random.seed(seed)
                again = tidy(CALLS[name](program))      # the second shot, for the same generator
                assert again == outcome(CALLS[name], other, seed)[0]
                assert [r.deterministic for r in program.simulate(1)] == [r.deterministic for r in Program(other).simulate(1)]


@native
def test_dense_circuits_have_the_row_of_their_later_calls():
    """The first call stops the count of terms early in circuits whose records have no plan."""
    r = random.Random(5)
    for n, layers in ((4, 700), (10, 400), (40, 60)):
        text = ""
        for _ in range(layers):
            order = [str(k) for k in r.sample(range(n), n)]
            text += f"H {' '.join(order[: n // 2])}\nCX {' '.join(order)}\nM {' '.join(order)}\n"
        assert outcome(CALLS["frame"], Program(from_stim(text)), 3) == outcome(CALLS["frame"], from_stim(text), 3)


def test_a_program_is_not_kept_alive_and_may_have_no_hash():
    class Own(Program):
        def __eq__(self, other):
            return self is other

    for kind in (Program, Own):
        program = kind(from_stim(LOOPS))
        assert program.sample_detectors(1)[0].shape == (1, 1)
        gone = weakref.ref(program)
        del program
        gc.collect()
        assert gone() is None


@native
def test_replaced_parts_of_the_program_are_called(monkeypatch):
    seen = []
    options, keep = SimulationOptions, Program._keep_shot
    monkeypatch.setattr("sdim.program.SimulationOptions", lambda *a, **k: seen.append("options") or options(*a, **k))
    Program(from_stim(LOOPS)).simulate(1)
    assert seen == ["options"]
    monkeypatch.undo()
    monkeypatch.setattr(Program, "_keep_shot", lambda self, *a: seen.append("keep") or keep(self, *a))
    CALLS["tableau"](Program(from_stim(LOOPS)))
    assert seen == ["options", "keep"]


@native
def test_other_threads_run_during_a_long_shot():
    r = random.Random(1)
    n, lines = 1500, []
    for _ in range(8):
        order = [str(k) for k in r.sample(range(n), n)]
        lines += ["H " + " ".join(order[: n // 2]), "CX " + " ".join(order), "M " + " ".join(order[: n // 20])]
    text = "\n".join([*lines, *(f"M {k}\nCX {k} {(k + 1) % n}" for k in range(n))])      # few qubits measured after an H
    seen, stop = [], threading.Event()

    def look():
        while not stop.wait(0.001):
            seen.append(time.perf_counter())

    program = Program(from_stim(text))
    thread = threading.Thread(target=look)
    thread.start()
    before = time.perf_counter()
    CALLS["tableau"](program)
    after = time.perf_counter()
    stop.set()
    thread.join()
    if after - before > 0.1:
        assert sum(before < at < after for at in seen) >= 2


def test_a_very_wide_text_with_one_measurement_of_each_qubit():
    n = 1600
    order = " ".join(map(str, random.Random(n).sample(range(n), n)))
    text = f"H {order}\nCX {order}\nY 5 7\nS {order[:900].rpartition(' ')[0]}\nM {order}\n"
    assert outcome(CALLS["tableau"], Program(from_stim(text)), 4) == outcome(CALLS["tableau"], from_stim(text), 4)


_LONG_LOOP = """
import resource, sys, numpy
from sdim import Program
from sdim.stim_io import from_stim
n, random_records, lines = int(sys.argv[1]), sys.argv[2] == "random", 400 if sys.argv[2] == "words" else 1
rounds = 9000 if lines > 1 else 100000
every, some = (" ".join(map(str, range(k))) for k in (n, n // 8))
body = f"CX {every}" + (f"\\nH {some}\\nM {some}" if random_records else "")
program = Program(from_stim(f"H {every}\\n" + f"CX {every}\\n" * lines + f"REPEAT {rounds} {{\\n{body}\\n}}\\nM {every}\\n"))
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
row = program.sample_measurements(1, method="tableau")
assert row.shape == (1, n + rounds * (n // 8) * random_records) and 0 < row.sum() < row.size
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before, row.size)
"""


@native
@pytest.mark.skipif(sys.platform != "linux", reason="needs the memory use in KiB")
@pytest.mark.parametrize("n, records", [(40, "last"), (200, "last"), (1000, "last"), (200, "random"), (256, "random"), (1400, "words")])
def test_a_loop_of_many_rounds_is_not_written_out(n, records):
    """Also when a long text makes the rounds look few. This is about memory alone, whatever first_by_columns does for speed."""
    done = subprocess.run([sys.executable, "-c", _LONG_LOOP, str(n), records], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    added, size = map(int, done.stdout.split())     # KiB and records
    assert added < 32 * 1024 + 32 * size / 1024     # all rounds would take 16 bytes for each operation more


@pytest.mark.parametrize("layers, repeats", [(30, 3), (1, 1)])
def test_wide_texts_that_may_have_no_plan(layers, repeats):
    """From 1,024 qubits on the first call only takes the short way when it is sure of a plan before the shot."""
    r = random.Random(layers)
    n = 1100
    lines = ["H " + " ".join(map(str, range(n)))]
    for _ in range(layers):
        lines.append("CX " + " ".join(map(str, r.sample(range(n), n))))
    lines += ["M " + " ".join(map(str, range(n)))] * repeats
    text = "\n".join(lines) + "\n"
    assert outcome(CALLS["frame"], Program(from_stim(text)), 9) == outcome(CALLS["frame"], from_stim(text), 9)


_FEW_LOADS = """
import sys, numpy
from sdim import Program
from sdim.stim_io import from_stim
program = Program(from_stim("H 0\\nDEPOLARIZE1(0.1) 0 1\\nREPEAT 3 {\\nMR 1\\n}\\nM 0 1\\n"))
eval("program." + sys.argv[1])
assert "numpy.random" not in sys.modules
"""


@native
@pytest.mark.skipif("random" in vars(np) and np.lib.NumpyVersion(np.__version__) < "2.0.0", reason="NumPy loads numpy.random itself")
@pytest.mark.parametrize("call", ["simulate(3, force_tableau=True)", "sample_measurements(3, method='tableau')",
                                  "sample_measurements(1, method='tableau', dtype='auto')", "simulate(1, record_tableau=True)"])
def test_noise_on_one_qudit_needs_no_numpy_random_in_these_calls(call):
    done = subprocess.run([sys.executable, "-c", _FEW_LOADS, call], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


_ODD_OPTIONS = """
import sys, numpy as np
from sdim import Program
from sdim.program import SimulationOptions
from sdim.stim_io import from_stim
text = "H 0\\n" + sys.argv[2] + "M 0 1\\n"
made = eval("Program(from_stim(text)).simulate(" + sys.argv[1] + ")")
print(len(made))
"""


@pytest.mark.parametrize("noise", ["", "DEPOLARIZE1(0.1) 0 1\n"])
@pytest.mark.parametrize("call", ["1, record_tableau=np.True_", "1, record_tableau=1", "1, verbose='yes'", "1, show_measurement=0",
                                  "1, show_gate=None", "options=SimulationOptions(1, record_tableau=np.True_)"])
def test_options_that_are_no_plain_bools_in_the_first_call(call, noise):
    done = subprocess.run([sys.executable, "-c", _ODD_OPTIONS, call, noise], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


@native
def test_the_shot_reads_no_operations():
    for call in CALLS.values():
        circuit = from_stim(LOOPS)
        store = circuit.__dict__["operations"]
        program = Program(circuit)
        call(program)
        assert store.unread is not None
        assert program.simulate(1) and store.unread is not None


@pytest.mark.parametrize("name", CALLS)
@pytest.mark.parametrize("q", [2, 5])
def test_a_circuit_edited_after_the_shot(q, name):
    call = CALLS[name]
    circuit, other = from_stim(LOOPS, q), from_stim(LOOPS, q)
    program = Program(circuit)
    call(program)
    for c in circuit, other:
        c.add_gate("X", 0)
        c.add_gate("M", 0)
    fresh = Program(other)
    for seed in range(4):
        assert outcome(call, program, seed) == outcome(call, fresh, seed)


@pytest.mark.parametrize("copied", [copy.copy, copy.deepcopy, lambda p: pickle.loads(pickle.dumps(p))])
@pytest.mark.parametrize("name", CALLS)
def test_copies_and_pickles(name, copied):
    call = CALLS[name]
    program, plain = Program(from_stim(LOOPS)), Program(from_stim(LOOPS))
    random.seed(3), np.random.seed(3)
    first = tidy(call(program))
    random.seed(3), np.random.seed(3)
    assert tidy(call(plain)) == first
    twin = copied(program)
    assert str(twin.stabilizer_tableau) == str(plain.stabilizer_tableau)
    for seed in range(4):
        assert outcome(call, twin, seed) == outcome(call, program, seed) == outcome(call, plain, seed)


def test_the_first_shot_with_options_and_replaced_draws(monkeypatch):
    for options in ({"record_tableau": True}, {"verbose": False}, {"force_zero": True}):
        try:
            options = SimulationOptions(shots=1, **options)
        except TypeError:
            continue
        assert Program(from_stim(LOOPS)).simulate(options=options)
    monkeypatch.setattr(random, "getrandbits", lambda k: 1)
    monkeypatch.setattr(random, "choice", lambda items: items[1])
    built = from_stim("H 0\nM 0\n")
    list(built.operations)
    assert tidy(Program(from_stim("H 0\nM 0\n")).simulate(1)) == tidy(Program(built).simulate(1))


def test_threads_that_start_with_one_program():
    for call in CALLS.values():
        for _ in range(15):
            program, start, got = Program(from_stim(LOOPS)), threading.Barrier(4), []

            def run():
                start.wait()
                got.append(tidy(call(program)))

            threads = [threading.Thread(target=run) for _ in range(4)]
            [t.start() for t in threads]
            [t.join(30) for t in threads]
            assert len(got) == 4


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
def test_an_interrupt_leaves_the_program_usable():
    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    text, stopped = LOOPS * 40, 0
    old = signal.signal(signal.SIGALRM, stop)
    try:
        for call in CALLS.values():
            for step in range(60):
                program = Program(from_stim(text))
                try:
                    signal.setitimer(signal.ITIMER_REAL, 5e-6 + step * 1e-5)
                    call(program)
                    signal.setitimer(signal.ITIMER_REAL, 0)
                except Stop:
                    stopped += 1
                got = []
                thread = threading.Thread(target=lambda: got.append(call(program)))     # it hangs on a lock that is still held
                thread.start()
                thread.join(30)
                assert got
                program.stabilizer_tableau
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert stopped


@native
@pytest.mark.skipif("random" in vars(np) and np.lib.NumpyVersion(np.__version__) < "2.0.0", reason="NumPy loads numpy.random itself")
@pytest.mark.parametrize("call", ["simulate(1)", "sample_measurements(1)", "sample_measurements(1, method='tableau')"])
def test_a_noiseless_shot_loads_no_numpy_random(call):
    code = (f"import sys, numpy\nfrom sdim import Program\nfrom sdim.stim_io import from_stim\n"
            f"Program(from_stim({LOOPS!r})).{call}\nassert 'numpy.random' not in sys.modules")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


# The command line

@native
def test_the_records_of_the_command_line_are_those_of_the_first_row():
    r, module, compared = random.Random(8), _backend._native(), 0
    for seed in range(60):
        q = r.choice([2, 3, 5])
        text = random_text(r, q)
        core = module._CircuitCore.from_text(text, q, 10 ** 8)
        values = None if core is None else module.text_bytes(core, seed)
        if values is not None:
            want = _circuit_core.noiseless_shot(core, seed, 0, False)[0]
            assert list(values) == want.tolist()
            compared += 1
    assert compared > 30


def test_the_limit_is_that_of_the_reader():
    assert _first_sample._MOST == stim_io.MAX_INSTRUCTIONS


FIXED = "X 0\nM 0 1\nMR 0\nR 1\nREPEAT 3 {\nX 0\nM 0\n}\nM 0 1\n"


@native
@pytest.mark.parametrize("more", [[], ["--dimension", "3"], ["--out_format", "b8"], ["--out_format=dets", "--dimension=5"],
                                  ["--shots", "1", "--stim"], ["--out_format", "r8"]])
def test_the_short_way_writes_what_main_writes(more, tmp_path, capfdbinary):
    path = tmp_path / "a.stim"
    path.write_text(FIXED)
    args = ["sample", "--in", str(path), *more]
    for out in [], ["--out", str(tmp_path / "out")]:
        got = []
        for way in _first_sample.sample, main:
            assert way(args + out) == 0
            sys.stdout.flush()
            got.append((capfdbinary.readouterr(), (tmp_path / "out").read_bytes() if out else None))
        assert got[0] == got[1] and (got[0][0].out or got[0][1])


@pytest.mark.parametrize("args", [
    [], ["detect"], ["sample"], ["sample", "--in"], ["sample", "--in", "NONE"], ["sample", "--in", "HERE", "--shots", "2"],
    ["sample", "--in", "HERE", "--seed", "1"], ["sample", "--in", "HERE", "--dimension", "4"], ["sample", "--in", "HERE", "--dimension", "+3"],
    ["sample", "--in", "HERE", "--out_format", "ptb64"], ["sample", "--in", "HERE", "--out_format", "xx"], ["sample", "--in", "HERE", "-h"],
    ["sample", "--in", "HERE", "--in", "HERE"], ["sample", "--in", "NOISE"], ["sample", "--in", "SWEEP"], ["sample", "--in", "BAD"]])
def test_the_short_way_gives_up_before_it_writes(args, tmp_path, capfdbinary):
    texts = {"HERE": FIXED, "NOISE": "X_ERROR(0.1) 0\nM 0\n", "SWEEP": "CX sweep[0] 0\nM 0\n", "BAD": "FOO 1\n", "NONE": None}
    for name, text in texts.items():
        if text:
            (tmp_path / f"{name}.stim").write_text(text)
    assert _first_sample.sample([str(tmp_path / f"{a}.stim") if a in texts else a for a in args]) is None
    assert capfdbinary.readouterr() == (b"", b"")


def test_the_short_way_needs_the_extension(tmp_path, monkeypatch):
    (tmp_path / "a.stim").write_text(FIXED)
    monkeypatch.setattr(_extension, "load", lambda: False)
    assert _first_sample.sample(["sample", "--in", str(tmp_path / "a.stim")]) is None


@native
def test_the_command_loads_neither_numpy_nor_argparse(tmp_path):
    (tmp_path / "a.stim").write_text(FIXED)
    done = subprocess.run([sys.executable, "-X", "importtime", "-m", "sdim", "sample", "--in", str(tmp_path / "a.stim")],
                          capture_output=True, text=True, timeout=60, env={k: v for k, v in os.environ.items() if k != "SDIM_NATIVE_ISA"})
    assert done.returncode == 0 and done.stdout == "10110110\n"
    loaded = {line.split("|")[-1].strip() for line in done.stderr.splitlines()}
    assert not loaded & {"numpy", "argparse", "sdim.stim_io"}


@native
def test_the_short_exit_leaves_callers_and_handlers_alone(tmp_path):
    (tmp_path / "a.stim").write_text(FIXED)
    (tmp_path / "usercustomize.py").write_text("import atexit, os\nif os.environ.get('HANDLER'):\n    atexit.register(print, 'handler')\n")
    args = ["sample", "--in", str(tmp_path / "a.stim")]
    around = ("import runpy, sys\nsys.argv = ['sdim'] + sys.argv[1:]\ntry:\n    runpy.run_module('sdim', run_name='__main__')\n"
              "except SystemExit as end:\n    print('caught', end.code)")
    paths = os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])
    for start, handler, more in ((["-m", "sdim"], "", ""), (["-c", around], "", "caught 0\n"), (["-m", "sdim"], "1", "handler\n")):
        env = {**os.environ, "PYTHONPATH": paths, "HANDLER": handler}
        code = subprocess.run([sys.executable, "-c", "import usercustomize"], env=env, capture_output=True, text=True).stdout
        if handler and "handler" not in code:
            continue
        done = subprocess.run([sys.executable, *start, *args], capture_output=True, text=True, timeout=60, env=env)
        if handler and "handler" not in done.stdout:        # a virtual environment doesn't load usercustomize
            import site
            assert not site.ENABLE_USER_SITE
            continue
        assert (done.returncode, done.stdout, done.stderr) == (0, "10110110\n" + more, "")


def test_load_random_loads_numpy_random():
    _object_shot.load_random()
    assert not _object_shot.lacks_random()


_NOISE_OF_THE_TABLEAU = """
import random, sys
import numpy as np
from sdim import Circuit, Program
early = sys.argv[2] == "early"
if early:
    import numpy.random
circuit = Circuit(3, 6)
circuit.add_gate("H", 0)
circuit.add_gate("CNOT", 0, 1)
circuit.add_gate("N2", 0, 1, prob=0.8)
circuit.operations[-1].target_index = 0     # the samplers of noise events refuse it, so the tableau draws it from numpy.random
circuit.add_gate("M", 0)
program = Program(circuit)
random.seed(7)
made = eval("program." + sys.argv[1])
assert "random" in vars(np) and "_given_key" not in program.__dict__
print(type(made), random.random())
"""


@pytest.mark.parametrize("call", ["simulate(1)", "simulate(2, force_tableau=True)", "sample_measurements(1, method='tableau')",
                                  "sample_measurements(3, method='tableau')"])
def test_a_shot_that_loads_numpy_random_draws_its_key_once(call):
    made = [subprocess.run([sys.executable, "-c", _NOISE_OF_THE_TABLEAU, call, when], capture_output=True, text=True, timeout=120)
            for when in ("early", "late")]
    assert made[0].returncode == made[1].returncode == 0, made[1].stderr[-1000:]
    assert made[0].stdout == made[1].stdout
