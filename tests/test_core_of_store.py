"""The circuit object made from the arrays of a store runs like the one made from the calls."""
import pathlib
import random
import sys

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._circuit_core import core_of_store, counted_shot, frame_shots, held_of, noiseless_shot
from sdim._frame_forward import ForwardShots, plan_of
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_noisy_core_shot import PRIMES, compare, random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


def store_of(circuit):
    return circuit.__dict__["operations"]


def core_of(circuit):
    return core_of_store(store_of(circuit), circuit.num_qudits, circuit.dimension)


def add_sums(c, rng, q, seen, loop):
    for _ in range(rng.randrange(4)):
        records = rng.sample(range(seen), min(seen, rng.randrange(1, 6)))
        terms = [(r, rng.randrange(1, min(q, 1000))) for r in records]
        back = loop or rng.random() < 0.7        # a record counted from the start has no form in a loop
        text = " + ".join(("" if f == 1 else f"{f}*") + (f"rec[-{seen - r}]" if back else f"rec[{r}]") for r, f in terms)
        if rng.random() < 0.3:
            text = "-" + text
        if rng.random() < 0.6:
            c.add_gate("DETECTOR", expr=text)
        else:
            c.add_gate("LOGICAL_OBSERVABLE", expr=text)


def named(circuit):
    """The circuit with the factors of its MUL as `a`, the only name that the frame sampler knows here."""
    out = Circuit(circuit.num_qudits, circuit.dimension)
    for op in circuit.copy().operations:
        params = dict(op.params or {})
        if op.gate_id == 22:
            params = {"a": params.get("a", params.get("scalar"))}
        out.add_gate(op.gate_name, *(x for x in (op.qudit_index, op.target_index) if x is not None), **params)
    return out


def frames_of(circuit, shots, seed, dtype):
    """The rows of the frame sampler of today, or None if it gives up."""
    plan = plan_of([named(circuit)], circuit.num_qudits, circuit.dimension)
    if plan is None:
        return None
    rows = [np.empty((shots, width), dtype=dtype) for width in plan.widths]
    source = ForwardShots(plan, seed, shots)
    source.fill(source.next(shots), rows, False)
    return rows


def equal(circuit):
    """The runs of both objects. The arrays and totals too, but for TICK and the names, which the one of a store leaves out."""
    core, objects = found = core_of(circuit)
    held = held_of(circuit)
    assert core.totals()[1:] == held.core.totals()[1:]
    for seed in 1, 2 ** 64 - 1:
        got, want = noiseless_shot(core, seed), noiseless_shot(held.core, seed)
        assert (got is None) == (want is None)
        np.testing.assert_array_equal(got, want)
        got, want = counted_shot(core, seed, objects), counted_shot(held.core, seed, held.objects)
        assert want is not None
        np.testing.assert_array_equal(got, want)
        for shots in 1, 5, 300:
            got = frame_shots(core, shots, seed, "auto", objects)
            want = frame_shots(held.core, shots, seed, "auto", held.objects)
            if want is None and got is not None:
                # The calls keep a sum with a record counted from the start as text, which the frames don't take.
                want = frames_of(circuit, shots, seed, got[0].dtype)
            assert (got is None) == (want is None)
            if want is not None:
                for x, y in zip(got, want):
                    assert x.dtype == y.dtype and x.shape == y.shape
                    np.testing.assert_array_equal(x, y)
    return found


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", PRIMES)
def test_random_circuits(q, tables):
    rng = random.Random(q)
    for k in range(25):
        n = rng.choice([2, 3, 6])
        circuit = random_circuit(rng, q, n, rng.choice([10, 60, 200]), tables)
        add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], k % 3 == 0)
        if k % 3 == 0:
            circuit = circuit * rng.randrange(2, 9)
        elif k % 3 == 1:
            circuit = circuit + random_circuit(rng, q, n, 20, tables)
        core, objects = equal(circuit)
        compare(circuit, core, [k], objects)


@pytest.mark.parametrize("q", [2, 3])
def test_loops_of_a_text(q):
    text = ("R 0 1 2\nH 0\nREPEAT 9 {\nREPEAT 3 {\nCX 0 1\nDEPOLARIZE2(0.05) 0 1\nMR 1\n}\nDETECTOR(1) rec[-1] rec[-3]\n"
            "X_ERROR(0.1) 2\nM 2\nDETECTOR rec[-1]\nTICK\n}\nM 0 1 2\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-3]\n")
    circuit = from_stim(text, q)
    equal(circuit)
    core, _ = core_of(circuit)
    assert core.rows() < 25


def test_neighbouring_calls_are_one_row():
    c = Circuit(50, 3)
    for a in range(50):
        c.add_gate("H", a)
    for a in range(49):
        c.add_gate("CNOT", a, a + 1)
    for a in range(50):
        c.add_gate("N1", a, prob=0.25, noise_channel="d")
    for a in range(50):
        c.add_gate("N1", a, prob=0.001 * a, noise_channel="f")
    assert core_of(c)[0].rows() == 53
    equal(c)


def test_a_table_that_changes_counts():
    table = {(1, 0): 1.0}
    c = Circuit(1, 3)
    c.add_gate("N1", 0, pauli_probs=table)
    c.add_gate("M", 0)
    core, objects = core_of(c)
    assert counted_shot(core, 1, objects).tolist() == [[1]]
    kept = objects[0]["pauli_probs"]
    del kept[1, 0]
    kept[2, 0] = 1.0
    assert counted_shot(core, 1, objects).tolist() == [[2]]


def test_what_the_other_ways_take():
    def made(gate, *args, n=3, **params):
        c = Circuit(n, 3)
        c.add_gate("M", 0)
        c.add_gate(gate, *args, **params)
        return core_of(c)
    assert made("H", 0) is not None
    assert made("T", 0) is None
    assert made("H", -1) is None
    # Another sum still runs without the frames.
    core, _ = made("DETECTOR", expr="rec[-1] * rec[-1]")
    assert noiseless_shot(core, 1).shape == (1, 1) and frame_shots(core, 1, 1) is None
    # A record counted from the start is another one in each round of a loop.
    c = Circuit(1, 3)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    assert core_of(c) is not None
    d = Circuit(1, 3) + c * 3
    if type(store_of(d)) is not list and store_of(d).folded:
        assert core_of(d) is None


@pytest.mark.parametrize("q", [2, 3, 5])
def test_sums_that_name_a_record_twice(q):
    c = Circuit(3, q)
    for a in range(3):
        c.add_gate("N1", a, prob=0.5, noise_channel="d")
    c.add_gate("M", [0, 1, 2])
    for text in "rec[-1] + rec[-1]", "rec[-3] + rec[-2] - rec[-3]", f"{q}*rec[-1]", "rec[0] + rec[-1]", "2*rec[2] - rec[1]":
        c.add_gate("DETECTOR", expr=text)
    core, _ = core_of(c)
    det, _ = frame_shots(core, 50, 3, np.int64)
    values = counted_shot(core, 3)[0]
    x, y, z = values
    assert det[0].tolist() == [2 * z % q, y, 0, (x + z) % q, (2 * z - y) % q]
    assert len(np.unique(det, axis=0)) >= q
