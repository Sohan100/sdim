"""
A process that forks while another thread makes what an object of the extension makes in its first call, and keeps.

In libc++, the C++ library of macOS, the child waited forever for a std::once_flag that the other thread had taken.
"""
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from sdim import _backend

pytestmark = [pytest.mark.skipif(_backend._native() is None, reason="needs the extension"),
              pytest.mark.skipif(not hasattr(os, "fork") or not hasattr(signal, "alarm"), reason="needs fork and an alarm")]

# `new()` gives an object that has made nothing yet, and `call(object)` its rows. The forks are spread over the first call.
FORKS = """
import os, signal, threading, time, warnings
warnings.simplefilter("ignore")

def forks(new, call, rounds=24):
    expected = call(new())
    spans = []
    for _ in range(3):
        used = new()
        start = time.perf_counter()
        call(used)
        spans.append(time.perf_counter() - start)
    for k in range(rounds):
        used, rows, begun = new(), [], threading.Event()
        other = threading.Thread(target=lambda: (begun.set(), rows.append(call(used))))
        other.start()
        begun.wait()
        time.sleep(min(spans) * k / rounds)
        child = os.fork()
        if child == 0:
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(20)        # ends a child that waits forever
            os._exit(0 if (call(used) == expected).all() else 1)
        other.join()
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0, k
        assert (rows[0] == expected).all()
"""


def _run(code):
    # sdim first, which tests/conftest.py puts there, and then the folder of `tests`.
    path = os.pathsep.join([p for p in [os.environ.get("PYTHONPATH")] if p] + [str(Path(__file__).resolve().parents[1])])
    done = subprocess.run([sys.executable, "-P", "-c", FORKS + textwrap.dedent(code)], env=dict(os.environ, PYTHONPATH=path),
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]


@pytest.mark.parametrize("shifts", (0, 1))
@pytest.mark.parametrize("q", (3, 257))
def test_records(q, shifts):
    """The blocks of columns of a large plan, and its sums by shifts."""
    if shifts and not {"avx2", "avx512"} & set(_backend.native_supported_isas()):
        pytest.skip("needs AVX2")
    _run(f"""
    import random
    import numpy as np
    from sdim import _backend
    from tests.test_record_shifts import random_relations, small_type
    native, isa = _backend._native(), _backend.native_isa()
    count = 30000
    relations = random_relations(random.Random(1), {q}, count)

    def new():
        made = native.RecordRows({q}, count, 8, *relations)
        made._choose_shifts({shifts})
        return made

    def call(made):
        out = np.empty((64, count), dtype=small_type({q}))
        made.sample(9, 7, 0, 64, None, out, False, isa, False)
        return out

    forks(new, call)
    """)


@pytest.mark.parametrize("q", (2, 3, 6, 257))
def test_frames(q):
    """The map over the fills that a circuit does not have."""
    _run(f"""
    import numpy as np
    from sdim import Circuit
    from sdim._frame_forward import plan_of
    from tests.test_frame_forward import rows
    circuit = Circuit(3, {q})
    for k in range(3):
        circuit.add_gate("H", k)
        circuit.add_gate("N1", k, prob=0.1, noise_channel="d")
        circuit.add_gate("M", k)
        circuit.add_gate("DETECTOR", records=[-1], coefficients=[1])

    forks(lambda: plan_of([circuit], 3, {q}), lambda plan: rows(plan, 5, 0, 300, threads=1)[0], 60)
    """)
