"""
The product of two matrices of integers modulo q, for every q below 2**31.

Only integers enter it, in native/src/matmul_mod.cpp and here.  A product of float matrices would go through the BLAS
that NumPy was built with, and then the values depend on that library.
"""
from __future__ import annotations

import operator

import numpy as np

from . import _backend
from ._lazy_jit import thread_count

# Each thread has at least this many products of two entries.
_PRODUCTS_PER_THREAD = 1 << 23
# Without the extension long sums are taken in parts of this many terms.
_PART = 1 << 15


def matmul(a, b, q: int) -> np.ndarray:
    """a @ b mod q for int64 arrays of one or two axes with entries in [0, q), 2 <= q < 2**31."""
    q = operator.index(q)
    if a.ndim == 1:
        return matmul(a[None], b, q)[0]
    if b.ndim == 1:
        return matmul(a, b[:, None], q)[:, 0]
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"a has {a.shape[1]} columns but b has {b.shape[0]} rows.")
    if b.shape[1] < min(a.shape[0], 8):
        return np.ascontiguousarray(matmul(b.T, a.T, q).T)      # the kernel takes several columns of b at a time
    native = _backend._native()
    if native is None:
        return _matmul_plain(a, b, q)
    a, b = (np.require(m, np.int64, ("C", "A")) for m in (a, b))
    out = np.empty((a.shape[0], b.shape[1]), dtype=np.int64)
    threads = min(1 + a.size * b.shape[1] // _PRODUCTS_PER_THREAD, 1 << 10)
    threads = threads if threads == 1 else min(threads, thread_count())
    native.matmul_mod(a, b, operator.index(q), out, threads, _backend.native_isa())
    return out


def _matmul_plain(a, b, q: int) -> np.ndarray:
    """The same without the extension."""
    q = operator.index(q)       # the bound below can wrap in a NumPy integer
    n = a.shape[1]
    largest = n * (q - 1) ** 2
    # einsum accumulates in the operand type. Choose it from the bound, even for int32 inputs.
    dtype = np.int32 if largest < 1 << 31 else np.int64
    a = np.asarray(a, dtype=dtype)
    b = np.ascontiguousarray(b.T, dtype=dtype)       # einsum adds along rows, which is faster
    if largest < 1 << 31:
        return np.einsum("ij,kj->ik", a, b).astype(np.int64) % q
    if largest < 1 << 63:
        return np.einsum("ij,kj->ik", a, b) % q
    # Each sum has at most 2**15 products of 16 and 31 bits.
    out = np.zeros((a.shape[0], b.shape[0]), dtype=np.int64)
    for first in range(0, n, _PART):
        x, y = a[:, first:first + _PART], b[:, first:first + _PART]
        high = np.einsum("ij,kj->ik", x >> 16, y) % q
        out = (out + (high << 16) % q + np.einsum("ij,kj->ik", x & 0xFFFF, y) % q) % q
    return out
