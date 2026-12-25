"""Seeded rows at several dimensions, one after the other in one process, against a new process for each dimension."""

import hashlib
import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest

LARGE = 2147483629
SHOTS = 1, 5, 130, 700
# Every M and MR has random outcomes, some of them only with noise. The last detector is constant without it.
TEXT = """R 0 1 2 3 4 5
H 0 1 2 3 4 5
M 0 1 2 3 4 5
DEPOLARIZE1(0.2) 0 1 2 3 4 5
H 0 2 4
CX 0 1 2 3 4 5
DEPOLARIZE2(0.2) 0 1 2 3 4 5
MR 0 1 2
M 3 4 5
CX 0 3 1 4 2 5
DEPOLARIZE1(0.2) 0 1 2 3 4 5
MR 0 1 2 3 4 5
DETECTOR rec[-1]
DETECTOR rec[-7] rec[-8]
DETECTOR rec[-6]
OBSERVABLE_INCLUDE(0) rec[-3]
"""


def digest(*arrays) -> str:
    made = hashlib.sha256()
    for a in map(np.asarray, arrays):
        made.update(f"{a.dtype} {a.shape}".encode() + a.tobytes())
    return made.hexdigest()


def rows(q: int) -> dict:
    """
    Digests of the rows of each kind of output with sdim._streams.EVENTS. The raw records come once from the tables and once
    from the forward run.
    """
    from sdim import Program, _frame_forward, _streams
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    from sdim.stim_io import from_stim

    _streams.EVENTS = True
    calls = {
        "records": lambda p, shots: (p.sample_measurements(shots),),
        "records without RESET": lambda p, shots: (p.sample_measurements(shots, _reset_columns=False),),
        "detectors": lambda p, shots: p.sample_detectors(shots),
    }
    circuit, found, usual = from_stim(TEXT, q), {}, _frame_forward._LONG
    ring = [ErrorMechanism(0.2, [{i % 6: 1, (i + 1 + i // 6) % 6: q - 1}], f"m{i}") for i in range(18)]
    model = DetectorErrorModel(q, 6, 0, ring)
    for shots in SHOTS:
        for limit in usual, 0:
            _frame_forward._LONG = limit
            for name, call in calls.items():
                random.seed(7)
                np.random.seed(7)
                made = call(Program(circuit), shots)
                assert shots < 100 or min(len(np.unique(column)) for column in made[0].T) > 1 or name == "records"
                found[f"{name}, {shots} shots, limit {limit}"] = digest(*made)
        _frame_forward._LONG = usual
        detectors, observables, fired = model.compile_sampler(seed=7).sample(shots, return_fired=True)
        found[f"fired, {shots} shots"] = digest(detectors, observables, *fired)
    return found


def in_a_new_process(*dimensions) -> list:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = "import json, sys; from tests.test_dimensions_in_turn import rows; print(json.dumps([rows(int(q)) for q in sys.argv[1:]]))"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH")))))
    out = subprocess.run([sys.executable, "-c", code, *map(str, dimensions)], env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.splitlines()[-1])


@pytest.mark.parametrize("dimensions", ((2, 3, 5), (7, 257, 2), (LARGE, 65537, 3)))
def test_an_earlier_dimension_changes_no_rows(dimensions):
    """The kernels keep their arrays between calls, and a new process has none."""
    alone = [in_a_new_process(q)[0] for q in dimensions]
    twice = in_a_new_process(*dimensions, *dimensions)
    assert twice == alone + alone
