"""
The native fault-count and replay kernels give what the numba ones give, bit for bit, and with
sdim._native the first calls of these routes do not load numba.
"""
import dataclasses
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sdim
from sdim import Circuit, _backend, fault_count
from sdim.dem import DetectorErrorModel, ErrorMechanism

from .test_native_text import QS

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")


def _model(q, probabilities, table=False):
    """A model whose mechanisms have the given probabilities, on a few detectors, and one table mechanism."""
    n = 6
    c = Circuit(n, q)
    for k in range(len(probabilities)):
        c.add_gate("N1", k % n, noise_channel="f" if k % 3 else "d", prob=0.3)
        if k % 7 == 3:
            c.add_gate("N2", k % n, (k + 1) % n, prob=0.3)
    if table:
        c.add_gate("N1", 0, pauli_probs={(1, 0): 0.02, (1, 1): 0.01, (0, 1): 0.03})
    c.add_gate("M", list(range(n)))
    for k in range(n - 1):
        c.add_gate("DETECTOR", expr=f"rec[{k}] - rec[{k + 1}]" if q > 2 else f"rec[{k}] + rec[{k + 1}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
    # The probabilities a circuit cannot give, 1 and those above full mixing, go straight into the model.
    model = DetectorErrorModel.from_circuit(c, merge=False)
    given = len(model.mechanisms) - (3 if table else 0)
    model.mechanisms[:given] = [dataclasses.replace(m, probability=probabilities[i % len(probabilities)])
                                for i, m in enumerate(model.mechanisms[:given])]
    return model


PROBABILITIES = {
    "equal": [0.01] * 40,
    "groups": [0.001, 0.002, 0.3, 0.9999, 0.5] * 12,
    "spread": list(np.random.default_rng(1).random(60) ** 3 + 1e-9),
    "tiny": [1e-12, 1e-9, 0.4, 1.0] * 6,
}


def _both(call):
    native = call()
    with _backend._without_native():
        python = call()
    return native, python


def _same(a, b):
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()
    else:
        assert a == b and type(a) is type(b)


@pytest.mark.parametrize("name", PROBABILITIES)
@pytest.mark.parametrize("q", [2, 5])
def test_distribution(name, q):
    model = _model(q, PROBABILITIES[name])
    for window in ({"kmax": 0}, {"kmax": 5}, {"kmin": 3, "kmax": 200}):
        _same(*_both(lambda: tuple(model.fault_count_distribution(**window))))


@pytest.mark.parametrize("q,branch", [(q, None) for q in QS]
                         + [(q, branch) for q in (2, 5) for branch in ("rejection", "groups", "poisson")])
@pytest.mark.parametrize("name", PROBABILITIES)
def test_shots_with_k_mechanisms(q, branch, name, monkeypatch):
    model = _model(q, PROBABILITIES[name], table=q in (3, 5))
    monkeypatch.setattr(fault_count, "_FORCE_BRANCH", branch)
    for k in (0, 1, 2, 7):
        def draw():
            sampler = model.compile_sampler(seed=12)
            try:
                first = sampler.sample_with_fault_count(k, 700, return_fired=True)
                second = sampler.sample_with_fault_count(k, 3)
            except (ValueError, RuntimeError) as error:
                return type(error).__name__, str(error)
            det, obs, fired = first
            replayed = sampler.apply_fired(fired) + model.apply_fired(fired, dtype=np.uint32 if q < 2 ** 31 else None)
            return det, obs, tuple(fired), tuple(second), tuple(replayed)

        _same(*_both(draw))


@pytest.mark.parametrize("q", [2, 3, 65537, 2147483629])
def test_apply_fired_in_every_dtype(q):
    model = _model(q, PROBABILITIES["groups"])
    fired = model.compile_sampler(seed=3).sample(50, return_fired=True)[2]
    for dtype in (np.uint8, np.uint16, np.uint32, np.int8, np.int16, np.int32, np.int64, np.uint64):
        if q - 1 > np.iinfo(dtype).max:
            continue
        _same(*_both(lambda: tuple(model.apply_fired(fired, dtype=dtype))))


_FIRST_CALL = '''
import sys
import numpy as np
from sdim import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism
q = int(sys.argv[1])
c = Circuit(3, q)
c.add_gate("N1", 0, noise_channel="f", prob=0.01)
c.add_gate("N1", 1, noise_channel="d", prob=0.02)
c.add_gate("M", [0, 1, 2])
c.add_gate("DETECTOR", expr="rec[0] - rec[1]" if q > 2 else "rec[0] + rec[1]")
model = DetectorErrorModel.from_circuit(c)
model.fault_count_distribution(kmax=2)
sampler = model.compile_sampler(seed=1)
fired = sampler.sample_with_fault_count(1, 16, return_fired=True)[2]
sampler.apply_fired(fired)
model.apply_fired(fired)
print("numba" in sys.modules)
'''


@pytest.mark.parametrize("q", [2, 5, 65537])
def test_first_calls_without_numba(q):
    env = dict(os.environ, PYTHONPATH=str(Path(sdim.__file__).parents[1]))
    env.pop("SDIM_NO_NATIVE", None)
    done = subprocess.run([sys.executable, "-c", _FIRST_CALL, str(q)], env=env, capture_output=True, text=True,
                          check=True)
    assert done.stdout.strip() == "False"


def test_a_group_table_larger_than_a_small_array():
    """A table of 3000 groups by 301 counts is made another way than a small one."""
    model = DetectorErrorModel(5, 4, 0, [ErrorMechanism(0.001 + 1e-7 * i, [{i % 4: 1}], "") for i in range(3000)])
    for k in (100, 300):
        _same(*_both(lambda: tuple(model.compile_sampler(seed=1).sample_with_fault_count(k, 300))))


def test_the_values_are_the_same_on_every_platform(monkeypatch):
    """The hash was taken on x86-64 Linux, and sdim without these kernels gives it too."""
    digest = hashlib.sha256()

    def add(x):
        if isinstance(x, (tuple, list)):
            for y in x:
                add(y)
        elif isinstance(x, np.ndarray):
            digest.update(x.dtype.str.encode())
            digest.update(repr(x.shape).encode())
            digest.update(x.tobytes())
        else:
            digest.update(repr(x).encode())

    for name in PROBABILITIES:
        for q in (2, 3, 5, 7, 65537, 2147483629):
            model = _model(q, PROBABILITIES[name], table=True)
            add(tuple(model.fault_count_distribution(kmax=8)))
            for branch in (None, "rejection", "groups", "poisson", "listed"):
                monkeypatch.setattr(fault_count, "_FORCE_BRANCH", branch)
                for k in (0, 1, 3, 7):
                    try:
                        sampler = model.compile_sampler(seed=11)
                        add(tuple(sampler.sample_with_fault_count(k, 300, return_fired=True)))
                        add(tuple(sampler.sample_with_fault_count(k, 3)))
                    except ValueError as error:
                        add(type(error).__name__ + str(error))
            monkeypatch.setattr(fault_count, "_FORCE_BRANCH", None)
    assert digest.hexdigest() == "db8ac2057ebd292ed26f6f6933011a6910f03fb37ce9fcba3c8d9dd98fdc38b4"
