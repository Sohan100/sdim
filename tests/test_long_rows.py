"""
Noise that reaches many detectors is added with whole rows in the extension (native/src/long_rows.hpp, and BitRows in
native/src/poisson_rows.hpp). The samples are those of the numba kernels, which add one entry after the other.
"""

import numpy as np
import pytest

from sdim import Circuit, _backend, _streams
from sdim._frame_forward import ForwardShots, plan_of
from sdim.dem import DetectorErrorModel, ErrorMechanism

DIMENSIONS = (2, 3, 5, 7, 127, 131, 257, 32749, 32771, 65537, 536870923, 2147483629)
ISAS = _backend.native_supported_isas()

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")


@pytest.fixture(autouse=True)
def events(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)


def model(q, width, reach, p, seed):
    """Mechanisms of 1 to 3 generators, most of them with `reach` of the `width` columns and some with two."""
    rng = np.random.default_rng(seed)
    mechanisms = []
    for i in range(40):
        gens = []
        for _ in range(1 + i % 3):
            size = 2 if rng.random() < 0.2 else reach
            columns = rng.choice(width, size=size, replace=False).tolist()
            gens.append(dict(zip(columns, (int(v) for v in rng.integers(1, q, size=size)))))
        mechanisms.append(ErrorMechanism(1.0 if i % 13 == 5 else p, gens))
    return DetectorErrorModel(q, width - 1, 1, mechanisms)


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("width, reach", [(20, 16), (64, 33), (70, 60), (150, 40), (601, 300)])
def test_a_dense_model_has_the_rows_of_the_numba_kernel(q, width, reach, monkeypatch):
    for seed, p in enumerate((0.01, 0.4)):
        dem = model(q, width, reach, p, seed)
        samples = {}
        for isa in (None, *ISAS):
            if isa is not None:
                monkeypatch.setenv("SDIM_NATIVE_ISA", isa)
            sampler = dem.compile_sampler(seed=5, dtype="auto")
            # The later calls have the rows, since the first ones were worth them.
            calls = [2500, 1, 70, 2048, 700]
            if isa is None:
                with _backend._without_native():
                    samples[isa] = [sampler.sample(n) for n in calls]
            else:
                samples[isa] = [sampler.sample(n) for n in calls]
        for isa in ISAS:
            for one, other in zip(samples[None], samples[isa]):
                assert all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(one, other)), isa


def dense_circuit(q, n, layers, columns, seed):
    """Layers of pairs with noise, and detectors that add up most records, and fills that reach them."""
    rng = np.random.default_rng(seed)
    c = Circuit(n, q)
    for _ in range(layers):
        order = rng.permutation(n).tolist()
        for a, b in zip(order[::2], order[1::2]):
            c.add_gate("CNOT", a, b)
        for a in range(n):
            c.add_gate("N1", a, noise_channel="d", prob=0.05)
        c.add_gate("N2", 0, 1, prob=0.3)
    c.add_gate("M", list(range(n)))
    for _ in range(columns):
        terms = [f"{int(f)}*rec[{a - n}]" for a, f in enumerate(rng.integers(0, q, size=n)) if f]
        c.add_gate("DETECTOR", expr=" + ".join(terms or ["rec[-1]"]))
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("columns", [18, 63, 200])
def test_a_dense_table_has_the_rows_of_the_run_through_the_gates(q, columns):
    n = 16
    circuit = dense_circuit(q, n, 3, columns, q % 11)
    plan = plan_of([circuit], n, q)
    draws = {}
    for table in (None, "places"):
        assert table is None or plan.make_table(table)
        for isa in ISAS:
            for dtype in (np.int64, np.uint32):
                source = ForwardShots(plan, 9, 5000, isa, from_table=table is not None)
                for k, shots in enumerate((3, 61, 2000, 1500)):
                    outs = tuple(np.empty((shots, w), dtype=dtype) for w in plan.widths)
                    source.fill(source.next(shots), outs, False, None)
                    for i, out in enumerate(outs):
                        assert np.array_equal(out, draws.setdefault((k, i), out))


@pytest.mark.parametrize("q", (3, 7, 65537))
def test_the_table_is_left_out_where_its_events_cost_more_than_the_gates(q):
    """Whether a call takes the table never changes a row, so only the choice is tested here."""
    def takes(p):
        c = Circuit(64, q)
        for a in range(64):
            c.add_gate("N1", a, noise_channel="d", prob=p)
        c.add_gate("M", list(range(64)))
        for _ in range(64):
            c.add_gate("DETECTOR", expr=" + ".join(f"rec[{-1 - a}]" for a in range(64)))
        return plan_of([c], 64, q).make_table()

    assert takes(1e-5) and not takes(1.0)
