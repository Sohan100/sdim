"""
The prime powers of a composite dimension q, and the outcomes of its measurements by parts.

Z/q is the product of the Z/p^e over the prime powers p^e of q.  A measurement gives s m = kappa s
mod q, with eta = q / s and 0 <= kappa < eta, and m is uniform over kappa + eta k.  Mod p^e that is
m = kappa mod eta_p with s_p = gcd(s, p^e) and eta_p = p^e / s_p, so the parts are independent: each
one with s_p > 1 takes a number of its own.
"""
from functools import lru_cache
from math import gcd
from typing import Callable, Tuple


@lru_cache(maxsize=256)
def prime_powers(q: int) -> Tuple[Tuple[int, int], ...]:
    """The (p, e) of q in increasing order of p.  O(sqrt(q)) divisions."""
    left, p, found = q, 2, []
    while p * p <= left:
        e = 0
        while left % p == 0:
            left //= p
            e += 1
        if e:
            found.append((p, e))
        p += 1 if p == 2 else 2
    if left > 1:
        found.append((left, 1))
    return tuple(found)


@lru_cache(maxsize=256)
def _units(q: int) -> Tuple[Tuple[int, int], ...]:
    """(p^e, u) for each part, where u is 1 mod p^e and 0 mod the other parts."""
    units = []
    for p, e in prime_powers(q):
        part = p ** e
        rest = q // part
        units.append((part, rest * pow(rest, -1, part) % q))
    return tuple(units)


def outcome_by_parts(q: int, s: int, kappa: int, draw: Callable[[int, int], int]) -> int:
    """
    The outcome of a random measurement whose parts draw on their own.

    `draw(i, part)` is a number in [0, part) for part i.  It is only asked where the outcome is random
    in that part, and m = kappa_p + eta_p (draw mod s_p) there.  If s_p = p^e this is the number itself.
    """
    m = 0
    for i, (part, unit) in enumerate(_units(q)):
        s_p = gcd(s, part)
        eta = part // s_p
        value = kappa % eta
        if s_p > 1:
            value += eta * (draw(i, part) % s_p)
        m += value * unit
    return m % q
