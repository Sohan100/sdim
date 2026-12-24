"""
The operators of one PauliString that the extension's base class takes: against the methods of the Python class,
which arrays of strings still go through, and with the attributes made from either side.
"""

import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim._pauli_string import PauliString

# Both sides of each limit of the words' type, 2**16 where the kernel reduces each product, and the largest prime.
PRIMES = (2, 3, 127, 131, 32749, 32771, 65521, 65537, 2147483629)
SIZES = (0, 1, 63, 64, 65, 200)


def labels(string):
    return string.dimension, string.x.tolist(), string.z.tolist(), int(string.phase)


def pair_of(q, n):
    rng = np.random.default_rng(1000 * n + q % 997)
    made = []
    for _ in range(2):
        x, z = rng.integers(q, size=(2, n))
        if n:
            x[-1] = z[-1] = q - 1
        made.append(PauliString(x, z, q, int(rng.integers(4 if q == 2 else q))))
    return made


def as_rows(string):
    """The same string as an array of one, which takes the way of arrays."""
    return PauliString(string.x[None], string.z[None], string.dimension, string.phase[None])


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("q", PRIMES)
def test_products_and_commutation_are_those_of_arrays(q, n):
    a, b = pair_of(q, n)
    want = (as_rows(a) * as_rows(b)).row(0)
    made = a * b
    assert type(made) is PauliString and labels(made) == labels(want)
    assert made == want and want == made and len(made) == n and made.shape == ()
    assert a.commutes(b) == bool(as_rows(a).commutes(as_rows(b))[0])
    assert labels(made * b) == labels((as_rows(want) * as_rows(b)).row(0))        # of a product that is not read
    twice = a * b
    twice *= twice
    assert labels(twice) == labels((as_rows(want) * as_rows(want)).row(0))
    for x, y in zip(made._as_words(), want._as_words()):
        assert x.dtype == y.dtype and np.array_equal(x, y) and not x.flags.writeable
    assert made.phase.dtype == np.int64 and not made.phase.flags.writeable


@pytest.mark.parametrize("q", PRIMES)
def test_changing_a_string_leaves_those_made_from_it(q):
    a, b = pair_of(q, 70)
    a = a * b                   # held by the extension only, where it is there
    before = labels(a)
    others = [a.times_phase(0), copy.copy(a), copy.deepcopy(a), pickle.loads(pickle.dumps(a)), a * PauliString.identity(70, q)]
    words = a._as_words()
    a *= b
    a[0] = "Y"
    a[-1] = (0, 1)
    a /= np.exp(2j * np.pi / (4 if q == 2 else q))
    for other in others:
        assert labels(other) == before
    assert np.array_equal(words[0], others[0]._as_words()[0])
    want = (as_rows(others[0]) * as_rows(b)).row(0)
    want._setitem_python(0, "Y")
    want._setitem_python(-1, (0, 1))
    assert labels(a) == labels(want.times_phase(-1))
    assert hash(a) == hash(want.times_phase(-1))


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_one_qudit_at_a_time(q):
    a, _ = pair_of(q, 66)
    values = ["I", "_", "X", "Y", "Z", (1, q - 1), np.array([0, 1])] + ([0, 1, 2, 3, np.int64(2)] if q == 2 else [])
    for k in (0, 63, 64, 65, -1, -66, np.int64(5)):
        for value in values:
            mine, theirs = a * a, a * a
            mine[k] = value
            theirs._setitem_python(k, value)
            assert labels(mine) == labels(theirs), (k, value)
    for k, value, error in ((66, "X", IndexError), (-67, "X", IndexError), (10 ** 30, "X", IndexError),
                            (0, "W", ValueError), (0, 4, ValueError), (0, "XX", ValueError)):
        with pytest.raises(error):
            a[k] = value


@pytest.mark.parametrize("text", ("", "X", "+XYZ_I", "-YY", "iZ", "+iXXXY", "-i" + "Y" * 65, "_" * 64 + "Y"))
def test_the_dense_form_is_read_as_with_a_number_of_qubits(text):
    made = PauliString.from_text(text)
    want = PauliString.from_text(text, num_qudits=len(made))      # this goes through the general reading
    assert type(made) is PauliString and labels(made) == labels(want) and str(made) == str(want)


def test_strings_that_do_not_go_together():
    a, b, c = PauliString.from_text("XZ"), PauliString.from_text("X"), PauliString([1, 0], [0, 1], 3)
    for other in (b, c):
        assert a != other
        with pytest.raises(ValueError, match="do not go together"):
            a * other
        with pytest.raises(ValueError, match="do not go together"):
            a.commutes(other)
        with pytest.raises(ValueError, match="do not go together"):
            a *= other
    assert a != "XZ" and a * 1j == 1j * a
    with pytest.raises(TypeError):
        a * "XZ"


@pytest.mark.parametrize("q", (2, 5))
def test_a_string_refuses_to_have_its_parts_assigned(q):
    p, _ = pair_of(q, 3)
    before = labels(p * p)
    for name, way in (("x", "p[k] = v"), ("z", "p[k] = v"), ("phase", "times_phase"), ("dimension", "new string")):
        for string in (p, p * p, p.times_phase(1)):
            with pytest.raises(AttributeError, match="cannot be assigned") as error:
                setattr(string, name, getattr(string, name))
            assert way in str(error.value)
    assert labels(p * p) == before


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_a_string_made_again_forgets_what_it_held(q):
    p, _ = pair_of(q, 5)
    p * p
    p.__init__([1, 0], [0, 1], q, 1)
    assert p == PauliString([1, 0], [0, 1], q, 1) and labels(p * PauliString.identity(2, q)) == labels(p)


@pytest.mark.parametrize("q", (2, 3))
def test_a_bool_is_no_qudit(q):
    p, _ = pair_of(q, 3)
    for string in (p, p * p):
        for index in (True, False, np.bool_(True)):
            with pytest.raises(TypeError):
                string[index]
            with pytest.raises(TypeError):
                string[index] = "X"


class Named(PauliString):
    pass


@pytest.mark.parametrize("q", (2, 3))
def test_a_subclass_keeps_its_own_attributes(q):
    p = Named([1, 0, 1], [0, 1, 1], q)
    p.name = "mine"
    p * p
    p[0] = "Z"
    p *= p
    p /= 1
    p[1:] = "X"
    for made in (p, copy.copy(p), copy.deepcopy(p), pickle.loads(pickle.dumps(p))):
        assert type(made) is Named and made.name == "mine" and made == p


def test_threads_on_one_string_do_not_crash():
    """In a process of its own.  A read while another thread writes may raise."""
    script = """if True:
        import sys, threading, numpy as np
        from sdim._pauli_string import PauliString
        sys.setswitchinterval(1e-6)
        x = np.ones(300, dtype=np.int64)
        p = PauliString(x, x)

        def write():
            for k in range(30000):
                try:
                    p.__itruediv__(-1)
                    p[k % 300] = "Y"
                except Exception:
                    pass

        thread = threading.Thread(target=write)
        thread.start()
        while thread.is_alive():
            b = PauliString(x, x)
            try:
                b * (p * b), p * p, p.commutes(b), p == b, p[5]
                b *= p
            except Exception:
                pass
        """
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr


def test_the_kernels_refuse_arrays_of_the_wrong_type_or_alignment():
    native = _backend._native()
    if native is None:
        pytest.skip("sdim._native is not in use")
    bits, phases = np.zeros((2, 4, 2), dtype=np.uint64), np.zeros(4, dtype=np.uint8)
    assert native.pauli_sign_of_row(bits, phases, 1) == 0

    def shifted(like):
        room = np.zeros(like.nbytes + 1, dtype=np.uint8)
        return np.ndarray(like.shape, like.dtype, room, 1)

    for wrong in ((bits.astype(np.float64), phases, 1), (bits.astype(">u8"), phases, 1), (shifted(bits), phases, 1),
                  (bits, phases.astype(np.int8), 1), (bits, phases, 4), (bits[:, :, ::2], phases, 1)):
        with pytest.raises((ValueError, BufferError)):
            native.pauli_sign_of_row(*wrong)
    row = np.zeros(2, dtype=np.uint64)
    with pytest.raises((ValueError, TypeError)):
        native.pauli_bits_commutator(shifted(row), row, row, row)
    with pytest.raises((ValueError, TypeError)):
        native.pauli_bits_commutator(row.astype(">u8"), row, row, row)
    planes = np.zeros((6, 2), dtype=np.uint64)
    with pytest.raises((ValueError, TypeError)):
        native.clifford_then_qubits(shifted(planes), planes, planes.copy())


class Asking(PauliString):
    """A subclass whose __new__ needs an argument, and with a slot."""

    __slots__ = ("tag",)

    def __new__(cls, x, z, dimension=2, tag="here"):
        return super().__new__(cls)

    def __init__(self, x, z, dimension=2, tag="here"):
        super().__init__(x, z, dimension)
        self.tag = tag


@pytest.mark.parametrize("q", (2, 3))
def test_a_subclass_with_a_new_of_its_own_and_slots(q):
    p = Asking([1, 0, 1], [0, 1, 1], q, "mine")
    for made in (p[0:2], p * 1, p + p, p.times_phase(1), p * p):
        assert isinstance(made, PauliString)
    for made in (copy.copy(p), copy.deepcopy(p), pickle.loads(pickle.dumps(p))):
        assert type(made) is Asking and made.tag == "mine" and made == p
    empty = Asking.__new__(Asking, [], [])
    with pytest.raises(AttributeError, match="not made"):
        empty.x
