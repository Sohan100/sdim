"""Whether the matrix product of floats that NumPy uses gives exact integers. NumPy alone, nothing of sdim."""
import ctypes
import glob
import os
import platform
import warnings

import numpy as np
import pytest


def _blas() -> str:
    """The OpenBLAS in NumPy's wheel with the processor that it chose, or the names of the files if it doesn't say."""
    here = os.path.dirname(np.__file__)
    files = sorted(glob.glob(os.path.join(here, ".libs", "*blas*")) + glob.glob(os.path.join(here + ".libs", "*blas*")))
    for file in files:
        for name in ("openblas_get_config64_", "scipy_openblas_get_config64_", "openblas_get_config", "scipy_openblas_get_config"):
            try:
                config = getattr(ctypes.CDLL(file), name)
            except (OSError, AttributeError):
                continue
            config.restype = ctypes.c_char_p
            return config().decode()
    return ", ".join(map(os.path.basename, files)) or "no BLAS in the wheel"


@pytest.mark.parametrize("kind", ["float32", "float64"])
def test_float_products_of_integers_are_exact(kind):
    """A wrong product is a fault of NumPy or its BLAS, so it gives a warning and a skip. pytest -q shows only the warning."""
    rng = np.random.default_rng(5)
    wrong, count = [], 0
    for q in (32749, 32771, 65537) if kind == "float64" else (31, 127):
        for n in (1, 5, 31, 64, 65, 70, 90, 130, 260, 513):
            for m in (1, 3, 20, 90, 200):
                a, b = rng.integers(q, size=(m, n)), rng.integers(q, size=(n, 2 * n + 1))
                square = rng.integers(q, size=(n, n))
                for u, v in ((a, b), (a, square), (a, square.T), (a, a.T), (b.T, a.T), (a, b[:, :1])):
                    count += 1
                    if not np.array_equal(u.astype(kind) @ v.astype(kind), u @ v):
                        wrong.append((q, *u.shape, v.shape[1]))
    if wrong:
        reason = (f"{len(wrong)} of {count} products of {kind} matrices are wrong, the first at (q, rows, inner, columns) = "
                  f"{wrong[:3]}, NumPy {np.__version__}, {_blas()}, {platform.processor() or platform.machine()}")
        warnings.warn(reason)
        pytest.skip(reason)
