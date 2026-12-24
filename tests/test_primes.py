"""sdim._primes.isprime keeps its answers and errors, whatever was asked before."""

import numpy as np
import pytest
import sympy

from sdim._primes import _BASES, isprime


def answer(f, n):
    try:
        got = f(n)
    except Exception as error:
        return type(error), str(error)
    return type(got), got


def test_answers_are_those_of_sympy():
    numbers = [*range(-3, 3000), 4093, 65537, 2147483629, 2147483647, 2 ** 61 - 1, 3215031751, 3825123056546413051]
    numbers += [p * p for p in _BASES] + [318665857834031151167461, 318665857834031151167461 + 2]
    for _ in range(2):
        assert [isprime(n) for n in numbers] == [sympy.isprime(n) for n in numbers]


@pytest.mark.parametrize("first", (True, False))
def test_an_int_that_was_asked_before_does_not_answer_for_an_equal_value_of_another_type(first):
    others = [True, False, 2.0, 7.0, 1.0, np.int64(7), np.uint8(1), np.float64(7), np.bool_(True), None, "7", sympy.Integer(7),
              [7], 7.5]
    if first:
        for n in (0, 1, 2, 7):
            isprime(n)
    for n in others:
        assert answer(isprime, n) == answer(sympy.isprime, n)
    assert [isprime(n) for n in (0, 1, 2, 7)] == [False, False, True, True]
