"""One tableau shot at composite q while sdim._streams.COMPOSITE is set, by every way to run it: a seed has one shot."""
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend

NATIVE = [False] + [True] * _backend.native_available()
BLOCKS = "z_block", "x_block", "phase_vector"


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    monkeypatch.setattr("sdim._streams.COMPOSITE", True)


def random_circuit(q, n, gates, rng):
    c = Circuit(n, q)
    for _ in range(gates):
        g, a = rng.choice(["H", "P", "X", "MUL", "CNOT", "CNOT", "SWAP", "M", "M_X", "RESET", "RESET", "N1", "N1", "N2", "TICK", "DECISION"]), rng.randrange(n)
        if g in ("CNOT", "SWAP", "N2"):
            b = rng.choice([i for i in range(n) if i != a])
            c.add_gate(g, a - n * (rng.random() < .2), b, **({"prob": .5} if g == "N2" else {}))
        elif g == "N1":
            c.add_gate(g, a, **rng.choice([{"prob": .5}, {"prob": .3, "noise_channel": "f"}, {"prob": .3, "noise_channel": "p"},
                                           {"pauli_probs": {(1, 0): .4, (q - 1, 1): .3}}]))
        elif g == "MUL":
            c.add_gate(g, a, a=q - 1)
        elif g == "TICK":
            c.add_gate(g)
        elif g == "DECISION":
            c.add_gate("M", a)
            c.add_gate(g, index=0, rec=-1)
        else:
            c.add_gate(g, a)
    c.add_gate("M", list(range(n)))
    return c


def split(c, parts):
    """The circuits of a program that runs the operations of c."""
    operations, cuts = list(c.operations), [len(c.operations) * i // parts for i in range(parts + 1)]
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        own = Circuit(c.num_qudits, c.dimension)
        own.operations = operations[lo:hi]
        out.append(own)
    return out


def program_of(circuits):
    p = Program(circuits[0])
    for own in circuits[1:]:
        p.append_circuit(own)
    return p


def shots(circuits, seed, verbose=False):
    """What the calls for one shot give and leave for a seed. Each starts from the same generators."""
    out = []
    for call in (lambda p: [(r.qudit_index, r.deterministic, r.measurement_value) for r in p.simulate()],
                 lambda p: [(r.qudit_index, r.deterministic, r.measurement_value) for r in p.simulate(record_tableau=True)],
                 lambda p: p.sample_measurements(1, method="tableau").tolist(),
                 lambda p: p.sample_measurements(1, method="tableau", dtype=np.uint64).tolist(),
                 lambda p: p.sample_measurements(3, method="tableau")[:1].tolist()):
        random.seed(seed)
        np.random.seed(seed)
        p = program_of(circuits)
        got = call(p)
        left = None
        if len(out) < 4:        # the last call leaves the last of its shots
            left = ([[r.measurement_value for one in own for r in one] for own in p.measurement_results],
                    [getattr(p.stabilizer_tableau, name).tolist() for name in BLOCKS], random.getstate(), np.random.get_state()[1].tolist())
        out.append((got, left))
    assert out[0] == out[1] and out[2] == out[3] and out[2][0] == out[4][0] and out[0][1] == out[2][1]
    return out


@pytest.mark.parametrize("q", [4, 6, 12, 5])
def test_the_shot_of_a_seed_is_the_same_by_every_way(q, monkeypatch):
    rng, values = random.Random(q), set()
    small = Circuit(1, q)
    small.add_gate("H", 0)
    small.add_gate("M", 0)
    cases = [small] * 8 + [random_circuit(q, 2 + k % 3, 30, rng) for k in range(12)]
    for seed, c in enumerate(cases):
        found = []
        for native in NATIVE:
            with monkeypatch.context() as patch:
                if not native:
                    patch.setattr(_backend, "_native", lambda: None)
                found += [shots([c], seed), shots(split(c, 2), seed), shots(split(c, 5), seed)]
        assert all(one == found[0] for one in found)
        if c is small:
            values.add(found[0][2][0][0][0])
    assert len(values) > 2
