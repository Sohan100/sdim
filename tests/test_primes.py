"""sdim._primes.isprime keeps its answers and errors, whatever was asked before, and so do the other tests whether q is prime."""

import random

import numpy as np
import pytest
import sympy

from sdim._dem_primality import _is_prime
from sdim._primes import _BASES, isprime
from sdim.gatedata import _is_odd_prime, _is_prime_dimension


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


TESTS = [_is_prime_dimension, isprime, _is_prime]
LIMIT = 20_000


@pytest.fixture(scope="module")
def primes():
    sieve = np.ones(LIMIT, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(LIMIT ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return sieve


@pytest.mark.parametrize("test", TESTS)
def test_small_numbers(test, primes):
    assert [n for n in range(-5, LIMIT) if test(n) != (n > 0 and bool(primes[n]))] == []


@pytest.mark.parametrize("test", TESTS)
def test_large_numbers(test, primes):
    draws = random.Random(4)
    # Trial division by the primes below 20,000 is enough below 4 * 10^8.
    divisors = np.flatnonzero(primes)
    for n in [draws.randrange(LIMIT, LIMIT ** 2) | 1 for _ in range(500)]:
        assert test(n) == bool((n % divisors[divisors * divisors <= n]).all())
    for n in (2147483647, 2147483629, 3215031749, 2 ** 61 - 1):
        assert test(n)


@pytest.mark.parametrize("test", TESTS)
@pytest.mark.parametrize("n", [
    2047, 1373653, 25326001, 3215031751,        # the first that pass the bases 2, 2 and 3, 2 to 5 and 2 to 7
    2152302898747, 3474749660383, 341550071728321, 3825123056546413051, 561, 1729, 2147483646, 3215031750, 46337 * 46327])
def test_composite_numbers_that_pass_some_bases(test, n):
    assert not test(n)


def test_odd_primes_leave_out_two():
    assert not _is_odd_prime(2) and _is_prime_dimension(2) and _is_odd_prime(3) and not _is_odd_prime(3215031751)
