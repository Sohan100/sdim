"""
The source of the random measurement outcomes of the tableau simulators.

A random measurement draws its outcome with `random.choice(range(d))` from Python's `random`
module.  `Program` runs a reference shot that a cached frame sampler call left out from a state of
`random` saved at that call (see `sdim.program._FrameCache`).  It does so with a generator of its
own, set for the current thread with `private_draws`, so the module's generator, which other
threads may be drawing from at the same time, is never read or set.  `random.Random.choice` on a
generator in a given state draws exactly what the module's `random.choice` draws in that state.
"""

import contextlib
import random
import threading

from .. import _backend

_local = threading.local()


def measurement_outcome(d: int) -> int:
    """`random.choice(range(d))` from the generator `private_draws` set on this thread, else from `random`."""
    rng = getattr(_local, "rng", None)
    return (random if rng is None else rng).choice(range(d))


def outcome_generator():
    """The generator `measurement_outcome` draws from: the one `private_draws` set on this thread, else `random`."""
    rng = getattr(_local, "rng", None)
    return random if rng is None else rng


@contextlib.contextmanager
def private_draws(rng: random.Random):
    """Makes `measurement_outcome` draw from `rng` on this thread while the block runs."""
    previous = getattr(_local, "rng", None)
    try:
        _local.rng = rng
        yield
    finally:
        _local.rng = previous


def outcome_chooser():
    """What `with_chosen_outcomes` set on this thread, else None."""
    return getattr(_local, "chooser", None)


def with_chosen_outcomes(chooser, work):
    """
    work(), whose random measurements of a WeylTableau take their outcome from `chooser(s, kappa)` on
    this thread and draw nothing.  The allowed outcomes are kappa + eta k mod q with eta = q / s and
    0 <= kappa < eta.  Deterministic measurements don't ask.

    It is no context manager, since a Ctrl+C that comes as a `with` begins could leave the chooser set
    for as long as somebody keeps the traceback.
    """
    previous = outcome_chooser()
    try:
        _local.chooser = chooser
        return work()
    finally:
        _local.chooser = previous


def with_private_draws(rng: random.Random, work):
    """
    work() with `private_draws`. A Ctrl+C that comes as the `with` of private_draws begins can leave the generator
    set for as long as somebody keeps the traceback, and here it can't.
    """
    previous = getattr(_local, "rng", None)
    try:
        _local.rng = rng
        return work()
    finally:
        _local.rng = previous


def zero_outcomes() -> random.Random:
    """A generator for private_draws whose random outcomes are all 0. The Mersenne Twister gives zeros from a state of zeros."""
    made = random.Random(0)
    made.setstate((made.VERSION, (0,) * 624 + (624,), None))
    return made


class SymbolOutcomes:
    """
    The random outcomes of sdim._symbol_run.one_shot(circuit, seed) one after the other, as the generator of private_draws. The
    tableau then runs the same shot. With `less`, an int64 array, each outcome is less by the next of its numbers, modulo q.
    """

    def __init__(self, q: int, seed: int, less=None):
        native = _backend._native()
        if native is None:
            from .._prime_powers import _fills

            fills = _fills(q, seed)
            self._next = (fills if less is None else self._shifted(fills, q, less.tolist())).__next__
        elif less is not None:
            self._next = native._ShiftedDraws(q, seed, less).next
        else:
            # Its argument is the number of bits, so sdim._native can call it in place of getrandbits.
            self._next = native._SymbolDraws(q, seed).next

    @staticmethod
    def _shifted(fills, q: int, less: list):
        for x in less:
            yield (next(fills) - x) % q
        yield from fills

    def choice(self, values) -> int:
        return self._next()


_STOCK = (random.Random, random.Random.choice, random.Random._randbelow_with_getrandbits, random.Random.getrandbits)


def stock_getrandbits(draw):
    """
    The bound `getrandbits` that `draw(d)` reads, when `draw` is `measurement_outcome` and the
    generator it draws from (the module's or the private one) runs random.Random's own `choice`,
    `_randbelow` and `getrandbits`: draw(d) is then `_randbelow_with_getrandbits(d)` on it, whose
    loop of getrandbits(d.bit_length()) calls sdim._native can make itself, with the same outcomes
    and the same generator state.  For SymbolOutcomes it is their next(), whose every value is an outcome.
    None otherwise (the caller then calls draw(d)).
    """
    if draw is not measurement_outcome:
        return None
    native = _backend._native()
    if native is not None:
        found = native.stock_getrandbits(random, _local, _STOCK)
        if found is None and type(rng := getattr(_local, "rng", None)) is SymbolOutcomes:
            return rng._next
        return found
    # The thread's own attributes, as getattr(_local, "rng", None) reads them, without raising and
    # catching an AttributeError when no private generator is set.
    rng = _local.__dict__.get("rng")
    if rng is None:
        choice = random.choice
        rng = getattr(choice, "__self__", None)
        if getattr(choice, "__func__", None) is not random.Random.choice:
            return None
    kind = type(rng)
    if (not isinstance(rng, random.Random) or kind.choice is not _STOCK[1] or kind._randbelow is not _STOCK[2]
            or kind.getrandbits is not _STOCK[3]):
        return None
    attributes = getattr(rng, "__dict__", None)
    if attributes and ("choice" in attributes or "_randbelow" in attributes or "getrandbits" in attributes):
        return None
    return rng.getrandbits
