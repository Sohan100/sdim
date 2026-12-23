"""
The native per-gate kernels of ExtendedTableau give the arrays and outcomes of the reference code, on
random tableaux and on unreduced entries, at every size of q.
"""
import random

import numpy as np
import pytest

from sdim import _backend
from sdim.tableau.tableau_prime import ExtendedTableau

from .test_native_text import QS

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")


def _tableau(n, q):
    tableau = ExtendedTableau(n, q)
    if tableau._fast_params() is None:
        pytest.skip("the kernels do not run here")
    return tableau


def _calls(rng, n, q):
    calls = []
    for _ in range(120):
        name = rng.choice(["hadamard", "hadamard_inv", "phase", "phase_inv", "cnot", "cnot_inv", "multiply",
                           "_fast_pauli", "measure", "measure"])
        a = rng.randrange(n)
        if name.startswith("cnot"):
            calls.append((name, rng.sample(range(n), 2)))
        elif name == "multiply":
            calls.append((name, (a, rng.randrange(1, q))))
        elif name == "_fast_pauli":
            calls.append((name, (a, rng.randrange(q), rng.randrange(q))))
        else:
            calls.append((name, (a,)))
    return calls


def _run(n, q, calls, seed):
    random.seed(seed)
    tableau = _tableau(n, q)
    seen = []
    for name, args in calls:
        out = getattr(tableau, name)(*args)
        if name == "measure":
            seen.append((out.deterministic, int(out.measurement_value)))
        seen.append([array.tobytes() for array in tableau._arrays()])
    return seen


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("n", [2, 5, 9])
def test_random_gates(q, n):
    for seed in range(4):
        calls = _calls(random.Random(seed * 31 + n + q), n, q)
        native = _run(n, q, calls, seed)
        with _backend._without_native():
            numba = _run(n, q, calls, seed)
        assert native == numba


@pytest.mark.parametrize("q", QS)
def test_unreduced_entries(q):
    rng = np.random.default_rng(q)
    states = []
    for use_native in (True, False):
        rng = np.random.default_rng(q)
        tableau = _tableau(4, q)
        for array in tableau._arrays():
            array[...] = rng.integers(-3 * q, 3 * q, size=array.shape)
        random.seed(1)
        calls = _calls(random.Random(q), 4, q)[:40]

        def run():
            out = []
            for name, args in calls:
                result = getattr(tableau, name)(*args)
                if name == "measure":
                    out.append(int(result.measurement_value))
                out.append([array.tobytes() for array in tableau._arrays()])
            return out

        if use_native:
            states.append(run())
        else:
            with _backend._without_native():
                states.append(run())
    assert states[0] == states[1]


def test_read_only_arrays_fall_back():
    tableau = _tableau(3, 3)
    tableau.hadamard(0)
    tableau.phase_vector.flags.writeable = False
    with pytest.raises(ValueError):
        tableau.hadamard(1)
