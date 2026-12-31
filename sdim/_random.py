"""
NumPy's legacy integer draws, with the same bytes on every platform.

`np.random.randint` without a dtype draws NumPy's default integer type, a C long: 64 bits on
Linux and macOS, 32 bits on Windows. The draws then differ between platforms, and on Windows an
upper bound above 2**31 raises "high is out of bounds for int32" (q**2 for the qudit dimension q
passes 2**31 from q = 46341 on). sdim draws its random Pauli exponents through `randint` below,
which always asks for int64.
"""

import os as _os
import sys as _sys

import numpy as np

from . import _extension


def surely_a_distribution(p, size: int) -> bool:
    """Whether NumPy's `choice` surely takes p as the probabilities of `size` values. It also takes a sum that is less exact."""
    return (type(p) is np.ndarray and p.dtype == np.float64 and p.shape == (size,)
            and bool((p >= 0).all()) and bool(abs(p.sum() - 1) < 1e-9))


class _UnreadDraws:
    """
    The calls of a np.random.RandomState that a build makes, for draws that nobody reads: fixed values, so that a build
    does not load `numpy.random`. A call that NumPy may refuse goes to NumPy, for its error.
    """

    def uniform(self, low, high, size=None):
        return np.zeros(size)

    def randint(self, low, high, size=None, dtype=np.int64):
        if type(low) is int and type(high) is int and 0 <= low < high <= 1 << 63 and dtype is np.int64:
            return np.full(size, high - 1, dtype)       # not 0, which a two-qudit gate draws again
        return np.random.RandomState(0).randint(low, high, size=size, dtype=dtype)

    def choice(self, a, size=None, p=None):
        if surely_a_distribution(p, a):
            return np.zeros(size, dtype=np.int64)
        return np.random.RandomState(0).choice(a=a, size=size, p=p)


_UNREAD = _UnreadDraws()


def unread_draws():
    """
    A stand-in for a np.random.RandomState, for draws that nobody reads, such as the noise shot of a build that
    needs the circuit's operations only. NumPy's global generator is left alone. Saving its state and putting
    it back after the draws would make a thread that drew in between draw the same numbers again.
    """
    return _UNREAD


# Without the extension every sampler draws with NumPy's generator, and numba asks for it too, so numpy.random is
# loaded now. A first load at a first shot could be asked for again by a signal handler while it runs, which
# NumPy answers with a RecursionError.
if _extension.absent():
    import numpy.random  # noqa: F401


def draw_seed() -> int:
    """
    64 bits that seed a sampler: int(np.random.randint(0, 2 ** 64, dtype=np.uint64)), one draw of NumPy's
    global generator.

    While `numpy.random` is not loaded, nobody can have seeded that generator or drawn from it, and its
    state would come from the system when it loads. The bits then come from the system directly, with the
    same law, and a new process does not pay for the import. NumPy releases that load `numpy.random` with
    `import numpy` always take the draw.
    """
    if "random" not in vars(np):
        return int.from_bytes(_os.urandom(8), "little")
    return int(np.random.randint(0, 2 ** 64, dtype=np.uint64))


def randint(low, high, size=None, rng=None):
    """
    `np.random.randint(low, high, size, dtype=np.int64)` from NumPy's global generator.

    int64 is the default on Linux and macOS, so the draws there are the ones sdim always made.
    On Windows they are now the same as on Linux and macOS (before, they were 32-bit draws, a
    different stream, which raised for bounds above 2**31).

    Args:
        low (int): The smallest value.
        high (int): One more than the largest value, at most 2**63 - 1.
        size (int or tuple, optional): The output shape, None for one value.
        rng (optional): A np.random.RandomState to draw from instead of the global generator.

    Returns:
        numpy.ndarray or numpy.int64: The draws.
    """
    return (np.random if rng is None else rng).randint(low, high, size=size, dtype=np.int64)
