"""
The operators of CliffordString that the extension's base class takes, against the methods of the Python class, and
with the data read and written from either side.
"""

import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim._clifford_string import CliffordString
from sdim._clifford_tableau import CliffordTableau

PRIMES = (2, 3, 5, 65537, 2147483629)


@pytest.mark.parametrize("n", (0, 1, 63, 64, 65, 200))
@pytest.mark.parametrize("q", PRIMES)
def test_operators_are_those_of_the_python_class(q, n):
    a, b = CliffordString.random(n, q, rng=n + 1), CliffordString.random(n, q, rng=n + 2)
    made = a * b
    assert type(made) is CliffordString and made == a._mul_python(b) and b.then(a) == made
    assert made.inverse() == made._inverse_python() and len(made) == n and made.dimension == q
    for exponent in (0, 1, 2, 5, 13, 100, -1, -7, 10 ** 30):
        assert made ** exponent == made._pow_python(exponent), exponent
    assert eval(repr(made), {"CliffordString": CliffordString}) == made


@pytest.mark.parametrize("n", (1, 64, 65))
@pytest.mark.parametrize("q", PRIMES)
def test_changing_a_string_leaves_what_was_read_and_copied(q, n):
    a, b = CliffordString.random(n, q, rng=n + 3), CliffordString.random(n, q, rng=n + 4)
    start = a * b
    others = [start.copy(), copy.copy(start), pickle.loads(pickle.dumps(start)), CliffordString(start), start[:]]
    read = start._data
    before = read.copy()
    changed = start
    changed *= b
    assert changed is start and np.array_equal(read, before)
    for other in others:
        assert other == a * b
    changed[0] = "H"
    changed[-1] = "X"
    want = (a * b)._mul_python(b)
    want._setitem_python(0, "H")
    want._setitem_python(-1, "X")
    assert changed == want and changed._data.tobytes() == want._data.tobytes()
    assert changed[0] == want[0] and isinstance(changed[0], CliffordTableau)
    for index, value, error in ((n, "H", IndexError), (-n - 1, "H", IndexError), (10 ** 30, "H", IndexError),
                                (0, "no such gate", ValueError)):
        with pytest.raises(error):
            changed[index] = value
    assert changed == want


class Named(CliffordString):
    pass


@pytest.mark.parametrize("q", (2, 3, 5))
def test_a_subclass_keeps_its_own_attributes_and_the_dimension_stays(q):
    string = Named(70, q)
    string.name = "mine"
    string *= string
    string[0] = "H"
    for made in (string, copy.copy(string), copy.deepcopy(string), pickle.loads(pickle.dumps(string))):
        assert type(made) is Named and made.name == "mine" and made == string
    for one in (string, string * string):
        with pytest.raises(AttributeError, match="cannot be assigned"):
            one.dimension = 7


@pytest.mark.parametrize("q", PRIMES)
def test_the_product_in_place_writes_over_memory_that_nothing_else_reads(q):
    a, b = CliffordString.random(100, q, rng=1), CliffordString.random(100, q, rng=2)
    held = a * b
    address = held._data.ctypes.data
    held *= b
    assert held == (a * b)._mul_python(b)
    in_place = _backend._native() is not None          # only the extension holds the memory
    assert not held._data.flags.writeable
    assert not in_place or held._data.ctypes.data == address
    read = held._data[..., ::2]          # a part of the memory, which now stays as it is
    before = read.copy()
    held *= held
    assert np.array_equal(read, before)
    assert not in_place or held._data.ctypes.data != address


@pytest.mark.parametrize("q", (2, 3, 5))
def test_threads_on_one_string_do_not_crash(q):
    script = """if True:
        import sys, threading
        from sdim._clifford_string import CliffordString
        sys.setswitchinterval(1e-6)
        q = %d
        p = CliffordString.random(300, q, rng=1)
        other = CliffordString.random(300, q, rng=2)

        def write():
            for k in range(20000):
                try:
                    p[0:2] = other[0:2]
                    p[k %% 300] = "H"
                    p.__imul__(other)
                except Exception:
                    pass

        thread = threading.Thread(target=write)
        thread.start()
        while thread.is_alive():
            b = CliffordString(other)
            try:
                b * (p * b), p * p, p == b, p[5], p.inverse(), p ** 3, p.copy()
                b *= p
            except Exception:
                pass
        """ % q
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr


class Asking(CliffordString):
    """A subclass whose __new__ needs an argument, and with a slot."""

    __slots__ = ("tag",)

    def __new__(cls, operations, dimension=2, tag="here"):
        return super().__new__(cls)

    def __init__(self, operations, dimension=2, tag="here"):
        super().__init__(operations, dimension)
        self.tag = tag


@pytest.mark.parametrize("q", (2, 3, 5))
def test_a_subclass_with_a_new_of_its_own_and_slots(q):
    string = Asking(70, q, "mine")
    for made in (string[:1], string * 2, string + string, string * string, string.copy(), string ** 3):
        assert isinstance(made, CliffordString)
    for made in (copy.copy(string), copy.deepcopy(string), pickle.loads(pickle.dumps(string))):
        assert type(made) is Asking and made.tag == "mine" and made == string
    with pytest.raises(AttributeError, match="not made"):
        Asking.__new__(Asking, 0).dimension
