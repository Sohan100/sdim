"""
A read in the middle of a write, and a write in the middle of a read, must leave a PauliString and a CliffordString as
the write alone does: one run for every line of sdim at which the other can come, and runs with threads.
"""

import subprocess
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim._clifford_string import CliffordString
from sdim._clifford_tableau import CliffordTableau
from sdim._expectation import expectation_phases
from sdim._pauli_string import PauliString


def at_line(run, k, between):
    """Calls run(), and between() once before the k-th line of sdim that it runs.  False if it runs fewer lines."""
    lines = 0
    called = False

    def trace(frame, event, argument):
        nonlocal lines, called
        if "sdim" not in frame.f_code.co_filename:
            return None
        if event == "line" and not called:
            lines += 1
            if lines == k:
                called = True
                sys.settrace(None)
                between()
                sys.settrace(trace)
        return trace

    before = sys.gettrace()
    sys.settrace(trace)
    try:
        run()
    finally:
        sys.settrace(before)
    return called


def state(string):
    """What the string says of itself, and what its product with the identity says."""
    if isinstance(string, PauliString):
        other = string * PauliString.identity(len(string), string.dimension)
        return [(s.x.tolist(), s.z.tolist(), int(s.phase), len(s), s.dimension) for s in (string, other)]
    other = string * CliffordString(len(string), string.dimension)
    return [(s._parts().tolist(), len(s), s.dimension) for s in (string, other)]


PAULI = (
    {"imul": lambda p, o: p.__imul__(o), "item": lambda p, o: p.__setitem__(1, "X"),
     "slice": lambda p, o: p.__setitem__(slice(0, 2), "Z"),
     "divide": lambda p, o: p.__itruediv__(-1 if p.dimension == 2 else 1)},
    {"x": lambda p, o: p.x, "sign": lambda p, o: p.weyl_phase, "phase": lambda p, o: p.phase, "mul": lambda p, o: p * o,
     "get": lambda p, o: p[1], "slice": lambda p, o: p[1:3], "repr": lambda p, o: repr(p),
     "times": lambda p, o: p.times_phase(1), "state": lambda p, o: p.__reduce__()},
)
CLIFFORD = (
    {"imul": lambda p, o: p.__imul__(o), "item": lambda p, o: p.__setitem__(1, "X"),
     "slice": lambda p, o: p.__setitem__(slice(0, 2), "H"), "power": lambda p, o: p.__ipow__(3),
     "add": lambda p, o: p.__iadd__(o)},
    {"images": lambda p, o: p.x_outputs(), "get": lambda p, o: p[1], "mul": lambda p, o: p * o,
     "slice": lambda p, o: p[1:3], "inverse": lambda p, o: p.inverse(), "repr": lambda p, o: repr(p),
     "state": lambda p, o: p.__reduce__()},
)


def pair(kind, q, held):
    if kind == "Pauli":
        p, o = PauliString([1, 1, 0, 1], [0, 1, 1, 0], q, 1), PauliString([1, 0, 1, 1], [1, 1, 0, 1], q)
    else:
        p, o = CliffordString.random(4, q, rng=1), CliffordString.random(4, q, rng=2)
    if held:        # by the extension, where it is there
        p = p * o
        p *= o
    return p, o


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("kind", ("Pauli", "Clifford"))
def test_one_read_or_write_at_every_line_of_the_other(kind, q):
    writes, reads = PAULI if kind == "Pauli" else CLIFFORD
    for held in (False, True):
        for write_name, write in writes.items():
            want, other = pair(kind, q, held)
            write(want, other)
            want = state(want)
            for read_name, read in reads.items():
                for write_is_between in (True, False):
                    for k in range(1, 400):
                        p, o = pair(kind, q, held)
                        first, second = (read, write) if write_is_between else (write, read)
                        try:
                            came = at_line(lambda: first(p, o), k, lambda: second(p, o))
                        except ValueError:
                            # The read between a `+=` that is done and its return: the lengths differ by then.
                            assert write_name == "add" and read_name == "mul"
                            came = True
                        if not came:
                            break
                        assert state(p) == want, (held, write_name, read_name, write_is_between, k)


THREADS = """if True:
    import sys, threading
    import numpy as np
    from sdim._clifford_string import CliffordString
    from sdim._pauli_string import PauliString
    sys.setswitchinterval(1e-6)
    kind, q, n = %r, %d, 130

    def new():
        if kind == "Pauli":
            x = np.ones(n, dtype=np.int64)
            return PauliString(x, x, q), PauliString(x, 0 * x, q)
        return CliffordString.random(n, q, rng=1), CliffordString.random(n, q, rng=2)

    def write(p, other):
        for k in range(3000):
            if kind == "Pauli":
                p /= -1 if q == 2 else 1
                p[k %% n] = "Y" if k %% 3 else "Z"
            else:
                p[0:2] = other[k %% n:k %% n + 2] if k %% n < n - 1 else "H"
                p[k %% n] = "H"
            p *= other

    def read(p, other, done):
        while not done.is_set():
            p * other, p * p, p == other, p[5], p[1:3], p * CliffordString(n, q) if kind != "Pauli" else p.x
            repr(p)

    want, other = new()
    write(want, other)
    p, other = new()
    done = threading.Event()
    failed = []
    threading.excepthook = lambda error: failed.append(error.exc_value)
    readers = [threading.Thread(target=read, args=(p, other, done)) for _ in range(2)]
    for thread in readers:
        thread.start()
    write(p, other)
    done.set()
    for thread in readers:
        thread.join()
    assert not failed, failed
    assert p == want
    if kind == "Pauli":
        same = p * PauliString.identity(n, q)
        assert same == want and np.array_equal(p.x, want.x) and np.array_equal(p.z, want.z) and p.phase == want.phase
    else:
        assert np.array_equal(p._parts(), want._parts()) and p * CliffordString(n, q) == want
"""


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("kind", ("Pauli", "Clifford"))
def test_threads_read_a_string_while_one_writes_it(kind, q):
    """In a process of its own.  The reads hold the string while it is written, and none of them may fail."""
    done = subprocess.run([sys.executable, "-c", THREADS % (kind, q)], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_an_array_that_was_read_is_read_only_and_keeps_its_content(q):
    for held in (False, True):
        p, o = pair("Pauli", q, held)
        arrays = [p.x, p.z, p.phase]
        c, d = pair("Clifford", q, held)
        arrays.append(c._data)
        before = [array.copy() for array in arrays]
        for array in arrays:
            with pytest.raises(ValueError):
                array[...] = 0
        for string, other in ((p, o), (c, d)):
            string[1] = "X"
            string *= other
        p /= -1 if q == 2 else 1
        for array, was in zip(arrays, before):
            assert array.tolist() == was.tolist()


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("kind", ("Pauli", "Clifford"))
def test_a_write_from_the_string_itself_is_as_from_a_copy(kind, q):
    for held in (False, True):
        for write in (lambda s, by: s.__imul__(by), lambda s, by: s.__setitem__(slice(0, 3), by[1:4]),
                      lambda s, by: s.__setitem__(slice(None), by), lambda s, by: s.__iadd__(by),
                      lambda s, by: s.__setitem__(slice(0, 2), by[::-1][:2])):
            string, want = pair(kind, q, held)[0], pair(kind, q, held)[0]
            write(want, pair(kind, q, held)[0])
            write(string, string)
            assert state(string) == state(want)


TWO_WRITERS = """if True:
    import sys, threading
    import numpy as np
    from sdim._clifford_string import CliffordString
    from sdim._pauli_string import PauliString
    sys.setswitchinterval(1e-6)
    kind, q, n = %r, %d, 70

    def new():
        if kind == "Pauli":
            x = np.ones(n, dtype=np.int64)
            return PauliString(x, x, q)
        return CliffordString.random(n, q, rng=1)

    # The two writers change different qudits, or the phase, so that there is one answer.  Some of the writes are
    # one call of the extension and some put a new value made in Python in place of the old one.
    def first(s):
        for k in range(1500):
            if kind == "Pauli":
                s /= -1 if q == 2 else np.exp(2j * np.pi / q)
                s[k %% 30] = "Y" if k %% 3 else "Z"
            else:
                s[k %% 30] = "H" if k %% 3 else "X"

    def second(s):
        for k in range(1500):
            a = 30 + k %% 30
            s[a:a + 2] = "X" if k %% 2 else "Z"
            s[65] = "Z"

    def read(s, done):
        while not done.is_set():
            s * s, s == s, s[5], s[1:3], repr(s), len(s)

    want = new()
    first(want)
    second(want)
    s = new()
    done = threading.Event()
    failed = []
    threading.excepthook = lambda error: failed.append(error.exc_value)
    readers = [threading.Thread(target=read, args=(s, done)) for _ in range(2)]
    writers = [threading.Thread(target=write, args=(s,)) for write in (first, second)]
    for thread in readers + writers:
        thread.start()
    for thread in writers:
        thread.join()
    done.set()
    for thread in readers:
        thread.join()
    assert not failed, failed
    assert s == want, (s, want)
"""


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("kind", ("Pauli", "Clifford"))
def test_two_threads_write_a_string_while_two_read_it(kind, q):
    """Without the extension a write may be lost, so only that nothing fails is asked."""
    script = TWO_WRITERS % (kind, q)
    if _backend._native() is None:
        script = script.replace("    assert s == want, (s, want)\n", "")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr


def shown(result):
    """What a read gave, in a form that can be compared."""
    if isinstance(result, PauliString):
        return result.shape, result.x.tolist(), result.z.tolist(), result.phase.tolist()
    if isinstance(result, CliffordString):
        return result._parts().tolist()
    if isinstance(result, CliffordTableau):
        return shown(result.xs), shown(result.zs)
    if isinstance(result, (tuple, list)):
        return [shown(one) for one in result]
    if isinstance(result, np.ndarray):
        return result.tolist()
    return result


def results(kind, q):
    """(the two strings, {name: a read of them}, {name: a write to either})."""
    if kind == "Pauli":
        def new():
            return PauliString([1, 0, 1], [0, 1, 1], q), PauliString([1, 1, 0], [1, 0, 1], q)

        tableau = CliffordTableau.random(3, q, rng=1)
        reads = {"p*o": lambda p, o: p * o, "o*p": lambda p, o: o * p, "p*p": lambda p, o: p * p,
                 "p+o": lambda p, o: p + o, "p+p": lambda p, o: p + p, "p*2": lambda p, o: p * 2,
                 "p*1": lambda p, o: p * 1, "-": lambda p, o: p.times_phase(1), "p**3": lambda p, o: p ** 3,
                 "==": lambda p, o: (p == o, p == p), "commutes": lambda p, o: p.commutes(o),
                 "commutator": lambda p, o: p.commutator(o), "extended": lambda p, o: p.extended_product(o),
                 "factors": lambda p, o: p.factors, "indices": lambda p, o: p.pauli_indices(),
                 "sign": lambda p, o: p.sign, "hermitian": lambda p, o: p.is_hermitian, "weight": lambda p, o: p.weight,
                 "hash": lambda p, o: hash(p), "repr": lambda p, o: repr(p), "str": lambda p, o: str(p),
                 "stack": lambda p, o: PauliString.stack([p, o]), "slice": lambda p, o: p[0:2],
                 "o[:]=p": lambda p, o: (o.__setitem__(slice(None), p), o)[1].x,
                 "clifford": lambda p, o: CliffordString(p), "c(p)": lambda p, o: CliffordString.random(3, q, rng=1)(p),
                 "tableau(p)": lambda p, o: tableau(p), "matrix": lambda p, o: p.to_unitary_matrix(endian="big"),
                 "expectation": lambda p, o: expectation_phases(tableau, p),
                 "state": lambda p, o: p.__reduce__()[1]}
        writes = {"item": lambda s: s.__setitem__(0, "Z"), "slice": lambda s: s.__setitem__(slice(0, 2), "Y")}
    else:
        def new():
            return CliffordString("H,P,I", q), CliffordString.random(3, q, rng=2)

        reads = {"p*o": lambda p, o: p * o, "o*p": lambda p, o: o * p, "p*p": lambda p, o: p * p,
                 "p+o": lambda p, o: p + o, "p*2": lambda p, o: p * 2, "==": lambda p, o: (p == o, p == p),
                 "p**3": lambda p, o: p ** 3, "inverse": lambda p, o: p.inverse(), "get": lambda p, o: p[0],
                 "slice": lambda p, o: p[0:2], "repr": lambda p, o: repr(p), "outputs": lambda p, o: p.x_outputs(),
                 "tableau": lambda p, o: p.to_tableau(), "o[:]=p": lambda p, o: (o.__setitem__(slice(None), p), o)[1],
                 "copy": lambda p, o: CliffordString(p)}
        writes = {"item": lambda s: s.__setitem__(0, "X"), "slice": lambda s: s.__setitem__(slice(0, 2), "H")}
    return new, reads, writes


@pytest.mark.parametrize("q", (2, 5))
@pytest.mark.parametrize("kind", ("Pauli", "Clifford"))
def test_a_read_gives_what_it_gives_before_the_write_or_after_it(kind, q):
    new, reads, writes = results(kind, q)
    for held in (False, True):
        def pair_of():
            p, o = new()
            if held:        # by the extension, where it is there
                p * o
                p == o
            return p, o

        for read_name, read in reads.items():
            for write_name, write in writes.items():
                # A write to o may come between o[:] = p and the read of o, and then o has it.
                for which in (0,) if read_name == "o[:]=p" else (0, 1):
                    before = shown(read(*pair_of()))
                    strings = pair_of()
                    write(strings[which])
                    after = shown(read(*strings))
                    for k in range(1, 600):
                        strings = pair_of()
                        got = []
                        if not at_line(lambda: got.append(read(*strings)), k, lambda: write(strings[which])):
                            break
                        assert shown(got[0]) in (before, after), (held, read_name, write_name, which, k)
