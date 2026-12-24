"""
The operators of CliffordString that the extension's base class takes, against the methods of the Python class, and
with the data read and written from either side.
"""

import copy
import pickle

import numpy as np
import pytest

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
