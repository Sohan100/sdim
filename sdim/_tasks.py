"""
The key of a sampler stream and the threads of a call.

They have a module of their own because the first call of a circuit's sampler needs them, and `sdim.dem` takes several
milliseconds to import.
"""

from __future__ import annotations

import os
import sys
from collections import deque

import numpy as np

from ._locks import load_first
from ._signals import interrupt_behind
from ._workers import run_on_threads


# The most 32-bit words of a seed that are mixed in Python. A longer seed loads `numpy.random`, which is then faster.
_PLAIN_WORDS = 8
_PLAIN_END = 1 << 32 * _PLAIN_WORDS


def _fresh_seed() -> int:
    """An int that stands for seed=None: the 128 bits that a SeedSequence without entropy asks the system for."""
    return int.from_bytes(os.urandom(16), "little")


def _plain_seed(seed):
    """
    The int that seeds the same stream as `seed`, or `seed` itself: None, a SeedSequence, what NumPy refuses and the few
    others. Ints of NumPy and short sequences of ints have one, so that they need no `numpy.random` either. It is loaded
    here for the seeds that need it.
    """
    plain = seed if type(seed) is int else _int_of(seed)
    if (type(plain) is not int or not 0 <= plain < _PLAIN_END) and plain is not None and "random" not in vars(np):
        load_first(_load_numpy_random)
    return plain


def _load_numpy_random() -> None:
    import numpy.random  # noqa: F401


def _int_of(seed):
    """The int for `_plain_seed` if `seed` is one of NumPy or a short sequence, else `seed`."""
    if isinstance(seed, np.integer):
        return int(seed) if seed.dtype.kind in "iu" else seed
    if type(seed) is np.ndarray:
        if seed.ndim != 1 or seed.dtype.kind not in "iu":
            return seed
    elif type(seed) not in (list, tuple, range):
        return seed
    if len(seed) > _PLAIN_WORDS:
        return seed
    words = []
    for entry in seed:
        if isinstance(entry, np.integer) and entry.dtype.kind in "iu":
            entry = int(entry)
        if type(entry) is not int or entry < 0:
            return seed
        words.append(entry & 0xFFFFFFFF)
        while entry := entry >> 32:
            words.append(entry & 0xFFFFFFFF)
    if len(words) > _PLAIN_WORDS or len(words) > 4 and not words[-1]:
        return seed         # a zero word after the fourth counts, and an int has none at its end
    return sum(word << 32 * k for k, word in enumerate(words))


def _is_sequence(seed) -> bool:
    """Whether `seed` is a SeedSequence. There is none while `numpy.random` isn't loaded, and asking doesn't load it."""
    kind = getattr(sys.modules.get("numpy.random"), "SeedSequence", None)
    return kind is not None and isinstance(seed, kind)


def _pool_of(seed: int, *spawn_key: int) -> list:
    """
    The pool of SeedSequence(seed, spawn_key=spawn_key) as four Python ints, without `numpy.random`, which takes
    milliseconds to load. `seed` is an int >= 0 of any size and the words of `spawn_key` are below 2**32.
    """
    const = 0x43B0D7E5

    def hashed(word):
        nonlocal const
        word ^= const
        const = const * 0x931E8875 & 0xFFFFFFFF
        word = word * const & 0xFFFFFFFF
        return word ^ word >> 16

    def mixed(word, other):
        word = 0xCA01F9DD * word - 0x4973F715 * hashed(other) & 0xFFFFFFFF
        return word ^ word >> 16

    words = [seed >> k & 0xFFFFFFFF for k in range(0, max(128, seed.bit_length()), 32)] + list(spawn_key)
    pool = [hashed(word) for word in words[:4]]
    for source in range(4):
        for i in range(4):
            if i != source:
                pool[i] = mixed(pool[i], pool[source])
    for source in words[4:]:        # mixed(old, source) for each, written out because it is faster
        for i in range(4):
            word = source ^ const
            const = const * 0x931E8875 & 0xFFFFFFFF
            word = word * const & 0xFFFFFFFF
            word = 0xCA01F9DD * pool[i] - 0x4973F715 * (word ^ word >> 16) & 0xFFFFFFFF
            pool[i] = word ^ word >> 16
    return pool


def _stream_key(seed, *spawn_key: int) -> tuple:
    """
    The SplitMix64 seed and gamma of a sampler stream, as Python ints below 2**64.

    They come from the first 128 bits of the pool, the hashed entropy, of
    the SeedSequence `seed` (made from `seed` unless it is one already): its
    32-bit words 0 and 1 give the seed, low word first, and words 2 and 3
    the gamma, made odd. As in Java's SplittableRandom, a gamma with fewer
    than 24 changes between neighbouring bits, which mixes poorly, gets
    every other bit flipped.

    `spawn_key` is that of the SeedSequence, for a `seed` that is an int >= 0.
    """
    if "random" in vars(np):        # NumPy is faster once it is loaded
        seq = seed if _is_sequence(seed) else np.random.SeedSequence(seed, spawn_key=spawn_key)
    else:
        seed = _fresh_seed() if seed is None else _plain_seed(seed)
        plain = type(seed) is int and seed >= 0 and seed.bit_length() <= 32 * _PLAIN_WORDS
        seq = None if plain else np.random.SeedSequence(seed, spawn_key=spawn_key)
    if seq is None:
        p0, p1, p2, p3 = _pool_of(seed, *spawn_key)
    else:
        # A SeedSequence with a larger pool_size mixes all its entropy into every pool word.
        p0, p1, p2, p3 = seq.pool.tolist()[:4]
    start, gamma = p0 | p1 << 32, p2 | p3 << 32 | 1
    if (gamma ^ (gamma >> 1)).bit_count() < 24:
        gamma ^= 0xAAAAAAAAAAAAAAAA
    return start, gamma


def _run_tasks(task, n_tasks: int, n_threads: int) -> None:
    """
    Calls task(i) for every i in range(n_tasks), on up to n_threads threads.

    Each task should spend its time in a `nogil` numba kernel so the threads
    run at the same time. Threads take the next task as they finish one, and
    the calling thread works too. Every task writes only its own output, so
    the result does not depend on the number of threads or on scheduling.

    These are plain Python threads, started for this call. It returns or raises
    only when none of them runs a task, also when a signal handler raises (see
    `sdim._workers`). numba's `parallel=True` thread pool is not used: under the GNU
    OpenMP layer it aborts processes forked after it has run, and under the
    workqueue layer it aborts when two Python threads use it at once.

    Raises:
        BaseException: The first exception a task raised, or one raised in the
            calling thread between its tasks, such as a KeyboardInterrupt. The
            other threads stop taking tasks, and all of them are waited for
            first, also after a further interrupt. The wait is at most that of
            one task.
    """
    n_threads = min(n_threads, n_tasks)
    if n_threads <= 1:
        try:
            for i in range(n_tasks):
                task(i)
        except SystemError as caught:
            interrupt = interrupt_behind(caught)
            if interrupt is None:
                raise
            raise interrupt from None
        return
    done = bytearray(n_tasks)
    todo = deque(range(n_tasks))    # popleft and append need no lock, see `sdim._workers`
    failures = []

    # Apart from `work`, whose `try` would not cover the jump back of the loop on Python 3.13.
    def tasks(ended):
        while not ended[0] and not failures:
            try:
                i = todo.popleft()
            except IndexError:
                return
            task(i)
            done[i] = 1

    def work(ended):
        try:
            tasks(ended)
        except BaseException as e:
            failures.append(e)

    run_on_threads(work, n_threads - 1, failures)
    if failures:
        raise interrupt_behind(failures[0]) or failures[0]
    if done.find(0) >= 0:
        raise MemoryError("a task of the call did not run, and there was no memory to keep its error")
