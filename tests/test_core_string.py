"""One Pauli string through a circuit object, native/src/core_string.cpp, against sdim._pauli_run."""
import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._pauli_direct import string_through
from sdim._pauli_run import PauliRun

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="needs the extension")
if native is not None:
    from sdim._circuit_core import held_core, new_core, ready_core

ONE = ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV")
TWO = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
TICK = 21
ID = {name: k for k, name in enumerate(ONE + TWO)}


def isas():
    return ["scalar"] + [isa for isa in ("avx2", "avx512") if isa in native.supported_isas()]


def draw_rows(rng, n, count, most):
    """(gate, qudits, targets or None) of rows with up to `most` operations, and TICKs."""
    rows = []
    for _ in range(count):
        size = int(rng.integers(1, most + 1)) if rng.random() < 0.3 else 1
        if rng.random() < 0.05:
            rows.append(("TICK", None, None))
        elif n > 1 and rng.random() < 0.4:
            a = rng.integers(n, size=size)
            b = (a + rng.integers(1, n, size=size)) % n
            rows.append((TWO[rng.integers(len(TWO))], a.tolist(), b.tolist()))
        else:
            rows.append((ONE[rng.integers(len(ONE))], rng.integers(n, size=size).tolist(), None))
    return rows


def add(core, rows):
    for name, a, b in rows:
        core.append(TICK if name == "TICK" else ID[name], a, b)


def circuit_of(n, rows):
    c = Circuit(n, 2)
    for name, a, b in rows:
        if name != "TICK":
            c.add_gate(name, a, b)
    return c


def check(core, circuit, rng):
    run, n = PauliRun(circuit), circuit.num_qudits
    for isa in isas():
        for inverse in (False, True):
            start = rng.integers(4, size=n).astype(np.uint8)
            expected, state, again = start.copy(), start.copy(), start.copy()
            phase = run.run(expected, inverse=inverse)
            assert core.pauli_string(state, inverse, False, isa) == phase and np.array_equal(state, expected)
            signs = (phase + np.count_nonzero(start == 3) - np.count_nonzero(expected == 3)) % 4
            assert core.pauli_string(again, inverse, True, isa) == signs and np.array_equal(again, expected)


@pytest.mark.parametrize("most", (1, 2, 4, 5, 200))
def test_random_circuits(most):
    rng = np.random.default_rng(most)
    for n in (1, 2, 3, 40, 300):
        for count in (0, 1, 63, 64, 65, 128, 400):
            core, rows = new_core(n, 2), draw_rows(rng, n, count, most)
            add(core, rows)
            check(core, circuit_of(n, rows), rng)


def test_groups_of_long_rows():
    rng = np.random.default_rng(2)
    for size in (3, 4, 5, 7, 8, 9, 100):
        core, rows = new_core(200, 2), []
        for _ in range(130):
            a = rng.integers(200, size=size)
            b = (a + rng.integers(1, 200, size=size)) % 200
            two = rng.random() < 0.5
            rows.append((TWO[rng.integers(5)], a.tolist(), b.tolist()) if two else (ONE[rng.integers(1, 9)], a.tolist(), None))
        add(core, rows)
        check(core, circuit_of(200, rows), rng)


def test_loops():
    rng = np.random.default_rng(3)
    for _ in range(40):
        n, core, rows = 12, new_core(12, 2), []

        def fill(depth):
            made = []
            for _ in range(int(rng.integers(0, 4))):
                part = draw_rows(rng, n, int(rng.integers(0, 90)), 3)
                add(core, part)
                made += part
                if depth < 3 and rng.random() < 0.7:
                    rounds = int(rng.integers(1, 4))
                    core.open_loop(rounds)
                    made += fill(depth + 1) * rounds
                    core.close_loop()
            return made

        rows = fill(0)
        check(core, circuit_of(n, rows), rng)


def test_a_long_loop_around_nothing():
    core = new_core(2, 2)
    core.append(ID["H"], 0)
    core.open_loop(2 ** 40)
    core.append(TICK)
    core.append(ID["I"], [0, 1])
    core.open_loop(2 ** 40)
    core.close_loop()
    core.close_loop()
    state = np.array([1, 3], dtype=np.uint8)
    assert core.pauli_string(state, False, False, "scalar") == 0 and state.tolist() == [2, 3]


def test_more_kinds_than_one_table_holds():
    rng = np.random.default_rng(5)
    core, rows = new_core(9, 2), draw_rows(rng, 9, 500, 3)
    for k, (name, a, b) in enumerate(rows):
        if name == "TICK":
            core.append(TICK)
        else:
            words = a if b is None else [v for pair in zip(a, b) for v in pair]
            core.append_row(ID[name], 1 if b is None else 2, words, tag=f"t{k % 70}")
    check(core, circuit_of(9, rows), rng)


def test_a_wide_circuit():
    # The kernel for the arrays has prefetches from 2^18 qubits on.
    rng = np.random.default_rng(7)
    n = 300000
    core, rows = new_core(n, 2), draw_rows(rng, n, 3000, 40)
    add(core, rows)
    check(core, circuit_of(n, rows), rng)


@pytest.mark.parametrize("place", (0, 70, 199))
@pytest.mark.parametrize("gate", (14, 16, 17, 23))
def test_other_gates_are_left_out(gate, place):
    for isa in isas():
        core = new_core(3, 2)
        for k in range(200):
            noisy = gate == 17 and k == place
            core.append_row(gate if k == place else 5, 1, [k % 3], channel="d" * noisy, p=0.1 * noisy)
        for inverse in (False, True):
            assert core.pauli_string(np.zeros(3, np.uint8), inverse, False, isa) == -1


def test_annotations_do_nothing():
    rng = np.random.default_rng(8)
    rows, core = draw_rows(rng, 4, 300, 1), new_core(4, 2)
    for k in range(0, 300, 10):
        add(core, rows[k:k + 10])
        core.append_sum(bool(k % 20), [], [])
    check(core, circuit_of(4, rows), rng)


def test_wrong_arguments():
    core = new_core(3, 2)
    core.append(ID["H"], 0)
    good = np.zeros(3, np.uint8)
    with pytest.raises(ValueError, match="number of qubits"):
        core.pauli_string(np.zeros(4, np.uint8), False, False, "scalar")
    with pytest.raises(ValueError, match="0, 1, 2 or 3"):
        core.pauli_string(np.array([0, 4, 0], np.uint8), False, False, "scalar")
    with pytest.raises(ValueError, match="instruction set"):
        core.pauli_string(good, False, False, "other")
    with pytest.raises(TypeError):
        core.pauli_string(good.astype(np.int64), False, False, "scalar")
    assert new_core(3, 3).pauli_string(good, False, False, "scalar") == -1
    core.open_loop(2)
    assert core.pauli_string(good, False, False, "scalar") == -1 and not good.any()


def test_a_string_takes_the_object_that_a_circuit_has():
    rng = np.random.default_rng(9)
    c = circuit_of(20, draw_rows(rng, 20, 500, 3))
    assert ready_core(c) is None
    core = held_core(c)[0]
    assert ready_core(c) is core
    check(core, c, rng)
    start = rng.integers(4, size=20).astype(np.uint8)

    def both():
        expected, state = start.copy(), start.copy()
        phase = PauliRun(c).run(expected)
        assert string_through(c, state) == phase and np.array_equal(state, expected)

    both()
    c.add_gate("H", 3)
    assert ready_core(c) is None
    both()
    held_core(c)
    c.num_qudits = 21
    assert ready_core(c) is None
    c.num_qudits = 20
    c.operations.pop()
    assert ready_core(c) is None and string_through(c, start.copy()) is None


def test_one_more_round_of_a_loop_is_seen():
    rng = np.random.default_rng(11)
    body = circuit_of(5, draw_rows(rng, 5, 60, 2))
    c = body * 3
    core = held_core(c)[0]
    rows = len(c.__dict__["operations"].rows)
    c += body
    # The loop has four rounds now, in as many rows as before.
    assert len(c.__dict__["operations"].rows) == rows and ready_core(c) is not core
    start = rng.integers(4, size=5).astype(np.uint8)
    for made in (False, True):
        if made:
            core = held_core(c)[0]
            assert ready_core(c) is core
        for inverse in (False, True):
            state, expected = start.copy(), start.copy()
            phase = string_through(c, state, inverse=inverse)
            assert PauliRun(body * 4).run(expected, inverse=inverse) == phase and np.array_equal(state, expected)


def test_a_circuit_from_a_chp_file_is_not_read_again(tmp_path, monkeypatch):
    from sdim.circuit_io import read_circuit, write_circuit

    # A file of any size gives an object with this option.
    monkeypatch.setenv("SDIM_FRAME_EVENTS", "1")
    rng = np.random.default_rng(10)
    made = circuit_of(6, draw_rows(rng, 6, 300, 1))
    path = write_circuit(made, "string.chp", directory=str(tmp_path))
    c = read_circuit(path or str(tmp_path / "string.chp"))
    core = ready_core(c)
    assert core is not None
    state = rng.integers(4, size=6).astype(np.uint8)
    expected = state.copy()
    phase = PauliRun(made).run(expected)
    assert string_through(c, state) == phase and np.array_equal(state, expected)
    assert c.__dict__["operations"].unread is not None
