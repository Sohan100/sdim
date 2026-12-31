"""
The key of a sampler stream and the threads of a call.

They have a module of their own because the first call of a circuit's sampler needs them, and `sdim.dem` takes several
milliseconds to import.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ._signals import interrupt_behind
from ._workers import run_on_threads


def _stream_key(seed) -> tuple:
    """
    The SplitMix64 seed and gamma of a sampler stream, as Python ints below 2**64.

    They come from the first 128 bits of the pool, the hashed entropy, of
    the SeedSequence `seed` (made from `seed` unless it is one already): its
    32-bit words 0 and 1 give the seed, low word first, and words 2 and 3
    the gamma, made odd. As in Java's SplittableRandom, a gamma with fewer
    than 24 changes between neighbouring bits, which mixes poorly, gets
    every other bit flipped.
    """
    seq = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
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
