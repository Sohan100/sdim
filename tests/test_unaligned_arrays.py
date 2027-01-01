"""
Arrays whose data doesn't start at a multiple of the size of an entry, such as a field of a record or the rest of a buffer
behind a header. They give what aligned ones give, and one that is filled in place still is (native/src/aligned_copy.hpp).
"""
import random
import sys
import threading

import numpy as np
import pytest

from sdim import Circuit, ExtendedTableau, Program, _backend
from sdim._flip_simulator import FlipSimulator
from sdim._matmul_mod import matmul
from sdim._pauli_direct import string_through
from sdim._pauli_rows import _state_type, generators, rows_after, run_rows
from sdim._pauli_run import PauliRun
from sdim._pauli_string import PauliString
from sdim._shots import write_shots
from sdim._sparse_events import sparsify

NATIVE = _backend._native()
needs_native = pytest.mark.skipif(NATIVE is None, reason="calls the extension")
PRIMES = (2, 3, 257, 65537, 2147483647)
SHIFTS = (1, 4)


def shifted(values, by, writeable=True):
    """The same array, `by` bytes behind a multiple of 8."""
    values = np.asarray(values)
    room = np.full(values.nbytes + 24, 0xA5, np.uint8)
    at = -room.ctypes.data % 8 + by
    made = room[at:at + values.nbytes].view(values.dtype).reshape(values.shape)
    made[...] = values
    made.flags.writeable = writeable
    assert values.itemsize == 1 or made.flags.aligned == (by % values.itemsize == 0)
    return made


def around(made):
    """The bytes in front of `shifted` and behind it, which no call may touch."""
    room = made
    while room.base is not None:
        room = room.base
    at = made.ctypes.data - room.ctypes.data
    return np.concatenate([room[:at], room[at + made.nbytes:]])


def outcome(call, arrays):
    try:
        found = call(*arrays)
    except Exception as error:
        found = type(error), str(error)
    return found


def check(call, *values, by, writeable=True, fails=False):
    """`call` gives the same and leaves the same in its arrays, wherever they start. With `fails`, the same
    error, and with None either."""
    plain = [np.array(a) for a in values]
    for a in plain:
        a.flags.writeable = writeable
    moved = [shifted(a, by, writeable) for a in values]
    want, got = outcome(call, plain), outcome(call, moved)
    failed = type(want) is tuple and type(want[0]) is type
    assert fails is None or failed == fails, want
    np.testing.assert_equal(got, want)
    for a, b in zip(plain, moved):
        assert np.array_equal(a, b) and (around(b) == 0xA5).all()
    return want


def layered(n, q):
    c = Circuit(n, q)
    for a in range(n):
        c.add_gate("H", a)
        c.add_gate("P", a)
        c.add_gate("CNOT", a, (a + 1) % n)
        c.add_gate("CZ", a, (a + 2) % n)
    return c


@pytest.mark.parametrize("by", SHIFTS)
@pytest.mark.parametrize("q", PRIMES[1:])
def test_a_string_through_a_circuit(q, by):
    state = np.random.default_rng(q).integers(0, q, (5, 2)).astype(np.uint32)
    c = layered(5, q)
    for inverse in (False, True):
        for through in (lambda s: string_through(c, s, inverse=inverse), lambda s: PauliRun(c).run(s, inverse=inverse)):
            check(through, state, by=by)
            check(through, state, by=by, writeable=False, fails=None)       # refused, or not taken


@pytest.mark.parametrize("by", SHIFTS)
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("q", PRIMES)
def test_many_strings_through_a_circuit(q, threads, by):
    """Four threads write to parts of the same arrays."""
    rng, count = np.random.default_rng(q), 3000
    run, kind = PauliRun(layered(5, q)), _state_type(q)
    x, z = (rng.integers(0, 32 if q == 2 else q, (count, 1 if q == 2 else 5)).astype(kind) for _ in "xz")
    phase, letters = np.zeros(count, np.uint8 if q == 2 else np.int64), np.zeros(count, np.int64)
    for _ in range(5 if threads > 1 else 1):
        check(lambda x, z, phase, letters: run_rows(run, x, z, phase, threads=threads, letters=letters),
              x, z, phase, letters, by=by)
    check(lambda x, z: rows_after(run, x, z, threads=threads), x.astype(np.int64) % q if q > 2 else x[:, [0] * 5] % 2,
          z.astype(np.int64) % q if q > 2 else z[:, [0] * 5] % 2, by=by)


@needs_native
@pytest.mark.parametrize("by", SHIFTS)
@pytest.mark.parametrize("q", PRIMES)
def test_threads_that_fill_the_letters_of_generators(q, by):
    run = PauliRun(layered(600, q))
    for kind in "XZ":
        for _ in range(3):
            check(lambda letters: generators(run, kind, threads=4, letters=letters), np.zeros(600, np.int64), by=by)


@needs_native
def test_an_interrupt_between_any_two_lines_leaves_strings_of_one_state():
    """KeyboardInterrupt at the first, second, ... line that _run_parts runs, where Python would raise Ctrl+C."""
    run, count = PauliRun(layered(5, 3)), 3000
    rng = np.random.default_rng(0)
    old = [rng.integers(0, 3, (count, 5), _state_type(3)) for _ in "xz"] + [np.zeros(count, np.int64) for _ in "pl"]
    new = [array.copy() for array in old]
    run_rows(run, *new[:3], threads=4, letters=new[3])
    assert all((a != b).any() for a, b in zip(old, new))
    ends = []
    for stop in range(1, 200):
        arrays, left = [shifted(array, 1) for array in old], stop

        def trace(frame, event, arg):
            nonlocal left
            if frame.f_code.co_name != "_run_parts":
                return None
            if event == "line":
                left -= 1
                if left == 0:
                    raise KeyboardInterrupt
            return trace

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            run_rows(run, *arrays[:3], threads=4, letters=arrays[3])
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(before)
        whole = [all(np.array_equal(a, b) for a, b in zip(arrays, state)) for state in (old, new)]
        assert any(whole), stop
        ends.append(whole[1])
        if left > 0:
            break
    assert left > 0 and ends[-1] and not ends[0]


@needs_native
@pytest.mark.parametrize("threads", [1, 4])
def test_letters_that_are_read_only_or_strided_leave_the_strings(threads):
    run, count = PauliRun(layered(5, 3)), 3000
    arrays = [shifted(np.ones((count, 5), _state_type(3)), 1) for _ in "xz"] + [shifted(np.zeros(count, np.int64), 1)]
    zeros = np.zeros(2 * count, np.int64)
    for letters in (shifted(zeros[:count], 1, writeable=False), shifted(zeros, 1)[::2]):
        with pytest.raises(TypeError):
            run_rows(run, *arrays, threads=threads, letters=letters)
    assert (arrays[0] == 1).all() and (arrays[1] == 1).all() and (arrays[2] == 0).all()


@pytest.mark.parametrize("by", SHIFTS)
@pytest.mark.parametrize("q", [*PRIMES, 6, 2147483646])
def test_arithmetic_mod_q(q, by):
    rng = np.random.default_rng(q)
    y, x = rng.integers(0, q, (2, 1000))
    check(lambda y, x: _backend.axpy_mod(y, x, q - 1, q), y, x, by=by)
    check(lambda y: _backend.axpy_mod(y, y, q - 1, q), y, by=by)
    check(lambda y, x: _backend.axpy_mod(y, x, q - 1, q), y, x, by=by, writeable=False, fails=True)
    check(lambda a, b: matmul(a, b, q), *rng.integers(0, q, (2, 9, 9)), by=by, writeable=False)
    bad = x.copy()
    bad[-1] = q
    # What a call wrote before it raised is there too.
    error, text = check(lambda y, x: _backend.axpy_mod(y, x, 1, q), y, bad, by=by, fails=True)
    assert error is ValueError and "every entry of x" in text


@pytest.mark.parametrize("by", SHIFTS)
@pytest.mark.parametrize("q", PRIMES)
def test_the_arrays_of_a_state_and_of_a_string(q, by):
    circuit = Circuit(3, q)
    for name, *at in (("H", 0), ("CNOT", 0, 1), ("M", 0), ("M", 1), ("M", 2)):
        circuit.add_gate(name, *at)
    one, zero, none = np.eye(3, dtype=np.int64), np.zeros((3, 3), np.int64), np.zeros(3, np.int64)

    def outcomes(*arrays):
        np.random.seed(3)
        random.seed(4)
        program = Program(circuit, ExtendedTableau(3, q, *arrays))
        return str(program.simulate(shots=4)[0])        # the value of every measurement in words

    for writeable in (True, False):
        check(outcomes, none, one, zero, none, zero, one, by=by, writeable=writeable)
        x, z = np.random.default_rng(q).integers(0, q, (2, 70))
        check(lambda x, z: str(PauliString(x, z, q) * PauliString(z, x, q)), x, z, by=by, writeable=writeable)
        check(lambda x, z: str(PauliString(x[::2], z[::2], q)), x, z, by=by, writeable=writeable)


@pytest.mark.parametrize("by", SHIFTS)
@pytest.mark.parametrize("kind", [np.uint16, np.uint32, np.int64])
@pytest.mark.parametrize("q", [2, 3, 6, 257, 2147483646, 2147483647])
def test_rows_of_shots(tmp_path, q, kind, by):
    if q - 1 > np.iinfo(kind).max:
        pytest.skip("the values do not fit")
    rows = np.random.default_rng(q).integers(0, q, (128, 18)).astype(kind)

    def text(form, step):
        def write(data):
            write_shots(tmp_path / "shots", data[::step, ::step], form, dimension=q)
            return (tmp_path / "shots").read_bytes()
        return write

    def sparse(step):
        def make(data):
            made = sparsify(data[:, ::step], data.dtype)
            return tuple(made)
        return make

    def flips(data):
        batch = FlipSimulator(batch_size=18, num_qubits=2, dimension=q)
        batch.append_measurement_flips(data)
        return batch.get_measurement_flips()

    for writeable in (True, False):
        for step in (1, 2):
            for form in ("01", "b8", "hits"):
                check(text(form, step), rows, by=by, writeable=writeable)
            check(sparse(step), rows, by=by, writeable=writeable)
        check(flips, rows, by=by, writeable=writeable, fails=q in (6, 2147483646))       # q must be prime


# ---------------------------------------------------------------- the arguments of the extension itself


@needs_native
@pytest.mark.parametrize("by", (1, 2, 4, 7))
def test_one_array_as_two_arguments(by):
    """The kernel sees two arrays then, as the values it reads are those from before the call."""
    q = 65537
    y = np.arange(200, dtype=np.int64)
    check(lambda y: NATIVE.axpy_mod(y, y, 3, q, "scalar"), y, by=by)
    error, text = check(lambda y: NATIVE.axpy_mod(y[1:], y[:-1], 3, q, "scalar"), y, by=by, fails=True)
    assert error is ValueError and "overlap" in text


@needs_native
def test_rows_with_gaps_get_only_their_own_entries():
    """An output with a stride: the entries between the rows and the columns stay."""
    lo = np.random.default_rng(1).integers(0, 2 ** 63, (9, 2)).astype(np.uint64)
    flip = np.zeros(9, np.int64)
    for by in (0, 1, 4):
        for kind in (np.uint16, np.uint32, np.int64):
            wide = shifted(np.full((100, 20), 7, kind), by)
            plain = np.full((100, 20), 7, kind)
            for whole in (wide, plain):
                assert NATIVE.packed_write(shifted(lo, by), shifted(lo, by), 2, shifted(flip, by), 90, whole[:, 1:19:2], False)
            assert np.array_equal(wide, plain) and (wide[90:] == 7).all() and (wide[:, ::2] == 7).all()


@needs_native
@pytest.mark.parametrize("by", SHIFTS)
def test_functions_with_a_check_of_their_own_still_refuse(by):
    word, two, one = np.zeros(1, np.uint64), np.zeros((2, 1), np.uint64), np.ones(3, np.int64)
    bits = np.zeros((6, 1), np.uint64)
    square, start = np.ones((3, 3), np.int64), np.zeros(4, np.int64)
    none = np.zeros(0, np.int64)
    calls = [
        (NATIVE.pauli_bits_commutator, [word] * 4), (NATIVE.pauli_bits_pack, [one, one, two]),
        (NATIVE.pauli_bits_unpack, [word, one]), (NATIVE.clifford_then_qubits, [bits, bits, bits]),
        (NATIVE.scatter_rows, [start, none, none, square]),
        (lambda a, b, out: NATIVE.matmul_mod(a, b, 5, out, 1, "scalar"), [square] * 3),
    ]
    for call, arrays in calls:
        call(*[a.copy() for a in arrays])       # taken when they are aligned
        for bad in range(len(arrays)):
            if arrays[bad].size == 0:
                continue
            given = [shifted(a, by) if k == bad else a.copy() for k, a in enumerate(arrays)]
            with pytest.raises((ValueError, TypeError)):
                call(*given)
            assert all(np.array_equal(a, b) for a, b in zip(given, arrays))


@needs_native
def test_the_array_is_let_go():
    y = shifted(np.arange(50, dtype=np.int64), 1)
    x = shifted(np.arange(50, dtype=np.int64), 1, writeable=False)
    before = sys.getrefcount(y), sys.getrefcount(x)
    for c in range(200):
        NATIVE.axpy_mod(y, x, 1, 101, "scalar")
        with pytest.raises(ValueError):
            NATIVE.axpy_mod(y, x, 1, 101, "no such set")
    assert (sys.getrefcount(y), sys.getrefcount(x)) == before


def test_threads_with_arrays_of_their_own():
    q, run = 65537, PauliRun(layered(6, 65537))
    states = np.random.default_rng(0).integers(0, q, (4, 6, 2)).astype(np.uint32)
    wanted = [state.copy() for state in states]
    for state in wanted:
        for _ in range(300):
            run.run(state)
    given = [shifted(state, 1) for state in states]
    # One buffer for all of them, so that neighbours share words.
    room = np.zeros(1 + states.nbytes, np.uint8)
    parts = room[1:].view(np.uint32).reshape(states.shape)
    parts[...] = states

    def work(state):
        for _ in range(300):
            run.run(state)

    for arrays in (given, parts):
        threads = [threading.Thread(target=work, args=(state,)) for state in arrays]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert np.array_equal(np.array([np.array(a) for a in arrays]), np.array(wanted))
