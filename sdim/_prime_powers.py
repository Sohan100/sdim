"""
The prime powers of a composite dimension q, and the outcomes of its measurements by parts.

Z/q is the product of the Z/p^e over the prime powers p^e of q.  A measurement gives s m = kappa s
mod q, with eta = q / s and 0 <= kappa < eta, and m is uniform over kappa + eta k.  Mod p^e that is
m = kappa mod eta_p with s_p = gcd(s, p^e) and eta_p = p^e / s_p, so the parts are independent: each
one with s_p > 1 takes a number of its own.
"""
from functools import lru_cache
from math import gcd
from typing import Callable, Iterator, List, Tuple

from ._primes import isprime


@lru_cache(maxsize=256)
def prime_powers(q: int) -> Tuple[Tuple[int, int], ...]:
    """
    The (p, e) of q in increasing order of p.

    It divides by 2, 3, 5, 7, 9, ... and ends early if the rest is prime. So it takes O(sqrt(q)) divisions only if q has two
    large prime factors.
    """
    left, p, found = q, 2, []
    ask = True                  # whether the rest may be prime
    while p * p <= left:
        if ask and p > 200:     # a few divisions take less time than the test
            if isprime(int(left)):
                break
            ask = False
        e = 0
        while left % p == 0:
            left //= p
            e += 1
        if e:
            found.append((p, e))
            ask = True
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


def least_outcomes(q: int) -> Callable[[int, int], int]:
    """
    A chooser for sdim.tableau._draws.with_chosen_outcomes that draws nothing.  Each part has its least allowed outcome, which is
    not always the least one mod q: kappa = 3 with eta = 6 at q = 12 gives 9.
    """
    return lambda s, kappa: outcome_by_parts(q, s, kappa, lambda i, part: 0)


_MASK = (1 << 64) - 1
_BLOCK = 1024


def _mix(z: int) -> int:
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & _MASK
    z = (z ^ z >> 27) * 0x94D049BB133111EB & _MASK
    return z ^ z >> 31


def part_seeds(q: int, seed: int) -> List[int]:
    """The 64-bit seed of each part, which is `seed` itself if there is only one."""
    count = len(prime_powers(q))
    return [seed] if count == 1 else [_mix(seed + (i + 1) * 0x9E3779B97F4A7C15 & _MASK) for i in range(count)]


def _fills(part: int, seed: int) -> Iterator[int]:
    """
    Shot 0 of the fills of docs/design/measurement-records.md at q = part: a number for each random outcome.

    At odd q it is floor(w q / 2^64) for a uniform word w.  So a value has a probability within
    2^-64 of 1 / q, and within q / 2^64 < 2^-33 of it relative to 1 / q.  At q = 2^e it is exact.
    """
    from ._frame_forward import _digits
    from .dem import _stream_key

    start, gamma = map(int, _stream_key(seed))
    steps = _digits(part)[1] // 8
    block = 0
    while True:
        first = (6 << 61) + 32 * block
        lanes = [[_mix(start + (first + 4 * lane + k + 1) * gamma & _MASK) for k in range(4)]
                 for lane in range(8 if part == 2 else 1)]
        for f in range(_BLOCK):
            s = lanes[f % len(lanes)]
            word = _step(s)
            for _ in range(1, 1 if part == 2 else steps):
                _step(s)
            yield word & 1 if part == 2 else word * part >> 64
        block += 1


def _step(s: List[int]) -> int:
    """The next word of a xoshiro256++ generator."""
    x = s[0] + s[3] & _MASK
    word = ((x << 23 | x >> 41) & _MASK) + s[0] & _MASK
    t = s[1] << 17 & _MASK
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = (s[3] << 45 | s[3] >> 19) & _MASK
    return word


def seeded_outcomes(q: int, seed: int) -> Callable[[int, int], int]:
    """The chooser of sdim.tableau._draws.with_chosen_outcomes for one shot whose parts have streams of their own."""
    streams = [_fills(p ** e, s) for (p, e), s in zip(prime_powers(q), part_seeds(q, seed))]
    return lambda s, kappa: outcome_by_parts(q, s, kappa, lambda i, part: next(streams[i]))
