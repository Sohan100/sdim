"""
The key of a sampler stream and the threads of a call.

They have a module of their own because the first call of a circuit's sampler needs them, and `sdim.dem` takes several
milliseconds to import.
"""

from __future__ import annotations

import threading

import numpy as np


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

    These are plain Python threads, started for this call and joined before it
    returns. numba's `parallel=True` thread pool is not used: under the GNU
    OpenMP layer it aborts processes forked after it has run, and under the
    workqueue layer it aborts when two Python threads use it at once.

    Raises:
        BaseException: The first exception a task raised. The other threads
            stop taking tasks, and all of them are joined first.
    """
    n_threads = min(n_threads, n_tasks)
    if n_threads <= 1:
        for i in range(n_tasks):
            task(i)
        return
    lock = threading.Lock()
    next_task = [0]
    failures = []

    def work():
        try:
            while True:
                with lock:
                    i = next_task[0]
                    if i >= n_tasks or failures:
                        return
                    next_task[0] = i + 1
                task(i)
        except BaseException as e:
            with lock:
                failures.append(e)

    threads = []
    for _ in range(n_threads - 1):
        thread = threading.Thread(target=work, name="sdim-dem-worker", daemon=True)
        try:
            thread.start()
        except RuntimeError:
            # No more threads can be started (for example at interpreter shutdown). The threads
            # already running and this one share the remaining tasks.
            break
        threads.append(thread)
    try:
        work()
    finally:
        try:
            for thread in threads:
                thread.join()
        except BaseException as e:
            # Interrupted while waiting: make the workers stop after their current task.
            with lock:
                failures.append(e)
            raise
    if failures:
        raise failures[0]
