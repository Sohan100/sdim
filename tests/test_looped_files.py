"""Circuits with loops written to .chp files and read back, and files whose text repeats."""
import random
import signal
import threading

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, circuit_io
from sdim.circuit_io import read_circuit, write_circuit

native = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")


def _calls(circuit):
    return [(op.gate_name, op.name, op.gate_id, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


def _loops(circuit):
    store = circuit.__dict__["operations"]
    return type(store) is not list and store.folded


def _line(rng):
    a, b = rng.sample(range(5), 2)
    return rng.choice([
        f"H {a}", f"m {a}", f"X {a - 5}", f"CNOT {a} {b}", f"CZ {a} {b - 5}", f"N1 {a} prob=0.01", f"RESET {a}",
        f'N1 {a} noise_channel="d" prob=0.02', f"N2 {a} {b} prob=0.01", f'N1 {a} pauli_probs="X:0.01 Z:0.02"',
        "TICK", "", "# a note", f"  H   {a} # x", 'DETECTOR expr="rec[-1]-rec[-2]"', 'DETECTOR expr="2*rec[-3]"',
        'DETECTOR expr="rec[1]"', f"CNOT rec[-2] {a}", f"CZ rec[1] {a}", "CCZ 0 1 2", "TPP X0*Z1", f"M {a}",
        'LOGICAL_OBSERVABLE expr="rec[-1]"' if rng.random() < 0.3 else f"P {a}",
        f"OUTPUT_QUBITS out{rng.randrange(9)} 0" if rng.random() < 0.2 else f"H {b}",
        rng.choice(["CNOT 1 1", "NOPE 1", "H 1 2", "N1 0 prob=2", "CNOT rec[-99] 1"]) if rng.random() < 0.4 else f"X {b}"])


def _block(rng, depth):
    lines = []
    for _ in range(rng.randint(1, 5)):
        if depth and rng.random() < 0.4:
            lines += _block(rng, depth - 1) * rng.randint(2, 4)
        elif rng.random() < 0.3:
            name, tail = rng.choice([("H", ""), ("M", ""), ("N1", " prob=0.01")])
            lines += [f"{name} {q}{tail}" for q in rng.sample(range(5), rng.randint(2, 5))]
        else:
            lines.append(_line(rng))
    return lines


def _read(path):
    """What a file reads as, or its error, and whether the circuit holds loops."""
    try:
        circuit = read_circuit(str(path))
    except Exception as error:  # noqa: BLE001
        return (type(error).__name__, str(error)), False
    loops = _loops(circuit)
    calls = _calls(circuit)
    tables = {id(call[5]["pauli_probs"]) for call in calls if call[5] and "pauli_probs" in call[5]}
    params = {id(op.params) for op in circuit.operations}
    return (circuit.num_qudits, circuit.dimension, calls, len(tables), len(params)), loops


@native
@pytest.mark.parametrize("q", (2, 3, 2147483629))
def test_text_that_repeats_is_read_as_the_python_reader_reads_it(q, tmp_path, monkeypatch):
    monkeypatch.setattr(circuit_io, "_LOOPS_FROM", (0, 1))
    path = tmp_path / "a.chp"
    loops = errors = 0
    for seed in range(150):
        rng = random.Random(seed)
        text = f"c\n#\nd {q}{rng.choice(['', ' qudits=5'])}\nM 0\nM 1\nM 2\n" + "\n".join(_block(rng, 3))
        text += rng.choice(["\n", ""])
        if rng.random() < 0.1:
            text = text.replace("\n", "\r\n")
        path.write_text(text, encoding="utf-8", newline="")
        got, has_loops = _read(path)
        with _backend._without_native():
            want, _ = _read(path)
        assert got == want, seed
        loops += has_loops
        errors += len(want) == 2
    assert loops > 20 and errors > 5


def _rounds(q, rounds, size=12):
    circuit = Circuit(2 * size, q)
    circuit.add_gate("RESET", list(range(2 * size)))
    data, checks = list(range(size)), list(range(size, 2 * size))
    first = Circuit(2 * size, q)
    first.add_gate("M", checks)
    circuit += first
    body = Circuit(2 * size, q)
    body.add_gate("N1", data, prob=0.01)
    body.add_gate("CNOT", data, checks)
    body.add_gate("N2", data, checks, prob=0.01)
    body.add_gate("M", checks)
    for k in range(size):
        body.add_gate("DETECTOR", expr=f"rec[{k - size}]-rec[{k - 2 * size}]")
    body.add_gate("CNOT_INV", data, checks)
    body.add_gate("TICK")
    circuit += body * rounds
    circuit.add_gate("M", data)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


@pytest.mark.parametrize("q", (2, 3, 2147483629))
def test_many_rounds_both_ways(q, tmp_path):
    circuit = _rounds(q, 1500)
    path = write_circuit(circuit, "a.chp", directory=str(tmp_path))
    if _backend._native() is not None:
        assert _loops(circuit)
    with open(path, "rb") as file:
        data = file.read()
    assert len(data) > 1 << 20
    again = read_circuit(path)
    assert _loops(again) == (_backend._native() is not None)
    if _loops(again):
        assert len(again.__dict__["operations"].rows) < 32 * 200
    with open(write_circuit(again, "b.chp", directory=str(tmp_path)), "rb") as file:
        assert file.read() == data
    flat = _rounds(q, 1500)
    flat.operations  # noqa: B018  (its list is made)
    with open(write_circuit(flat, "c.chp", directory=str(tmp_path)), "rb") as file:
        assert file.read() == data
    assert _calls(again) == _calls(flat)


def test_a_read_circuit_with_loops_samples_as_the_written_one(tmp_path, monkeypatch):
    monkeypatch.setattr(circuit_io, "_LOOPS_FROM", (0, 1))
    circuit = _rounds(3, 40, 3)
    again = read_circuit(write_circuit(circuit, "a.chp", directory=str(tmp_path)))
    rows = []
    for c in (circuit, again):
        random.seed(7)
        np.random.seed(7)
        rows.append(Program(c).sample_detectors(500))
    assert all(np.array_equal(a, b) for a, b in zip(*rows))


@native
def test_short_files_have_no_loops(tmp_path):
    assert not _loops(read_circuit(write_circuit(_rounds(3, 100, 3), "a.chp", directory=str(tmp_path))))


@native
def test_text_that_differs_late_is_read_in_linear_time(tmp_path):
    """Long texts that repeat but for their ends, which a comparison from every line would read again and again."""
    path = tmp_path / "a.chp"
    lines = [f"{name} {k % 7}" for k in range(60000) for name in ("H", "X")]
    path.write_text("#\n" + "\n".join(lines + ["Z 1"] + lines + ["Z 2"] + lines + ["Z 3"]) + "\n")
    circuit = read_circuit(str(path))
    assert circuit.num_qudits == 7 and circuit.__dict__["operations"].count() == 360003


@native
def test_threads_write_while_one_adds_gates(tmp_path):
    circuit = _rounds(3, 200, 4)
    write_circuit(circuit, "before.chp", directory=str(tmp_path))
    before = (tmp_path / "before.chp").read_bytes()
    done, wrong = threading.Event(), []

    def write(k):
        while not done.is_set():
            data = open(write_circuit(circuit, f"{k}.chp", directory=str(tmp_path)), "rb").read()
            if not data.startswith(before) or data[len(before):].replace(b"SPP X0*Z1\n", b"").replace(b"H 1\n", b""):
                wrong.append(data[len(before):])

    threads = [threading.Thread(target=write, args=(k,)) for k in range(3)]
    for thread in threads:
        thread.start()
    for _ in range(300):
        circuit.add_gate("H", 1)
        circuit.add_gate("SPP", pauli="X0*Z1")
    done.set()
    for thread in threads:
        thread.join()
    assert not wrong


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")    # a file opened when the signal came
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
def test_ctrl_c_while_reading_and_writing(tmp_path):
    class Stop(Exception):
        pass

    def stop(*args):
        raise Stop

    circuit = _rounds(3, 1200)
    path = write_circuit(circuit, "a.chp", directory=str(tmp_path))
    data = open(path, "rb").read()
    old = signal.signal(signal.SIGALRM, stop)
    try:
        for work in (lambda: read_circuit(path), lambda: write_circuit(circuit, "b.chp", directory=str(tmp_path))):
            for delay in np.geomspace(1e-5, 2e-2, 25):
                try:
                    signal.setitimer(signal.ITIMER_REAL, delay)
                    work()
                    signal.setitimer(signal.ITIMER_REAL, 0)
                except Stop:
                    pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert open(write_circuit(circuit, "b.chp", directory=str(tmp_path)), "rb").read() == data


def test_an_error_leaves_the_older_file(tmp_path):
    path = write_circuit(_rounds(3, 2, 3), "a.chp", directory=str(tmp_path))
    data = open(path, "rb").read()
    circuit = _rounds(3, 2, 3)
    circuit.add_gate("DETECTOR", expr="rec[-1]\n+ 0")
    with pytest.raises(ValueError, match="line break"):
        write_circuit(circuit, "a.chp", directory=str(tmp_path))
    assert open(path, "rb").read() == data
