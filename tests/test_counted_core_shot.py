"""The noisy shot of the circuit object with counter based numbers: the errors of the forward frames and the fills of records."""
import hashlib
import random

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._circuit_core import core_of_text, counted_records, counted_shot, held_of, new_core, noiseless_shot, noisy_shot
from sdim._frame_forward import ForwardShots, plan_of
from sdim.dem import _stream_key
from sdim.stim_io import from_stim
from tests.test_noisy_core_shot import LONG, PRIMES, random_circuit, states, tableau_of

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")

MASK = (1 << 64) - 1


def fills(q, seed, count):
    """Values 0 .. count - 1 of shot 0 by docs/design/measurement-records.md, in plain Python."""
    start, gamma = map(int, _stream_key(seed))
    per_word = 1
    while q ** (per_word + 1) <= 1 << 32:
        per_word += 1

    def mix(z):
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & MASK
        z = (z ^ z >> 27) * 0x94D049BB133111EB & MASK
        return z ^ z >> 31

    def words(block):
        first = (6 << 61) + 32 * block
        lanes = [[mix(start + (first + 4 * lane + k + 1) * gamma & MASK) for k in range(4)] for lane in range(8)]
        while True:
            for s in lanes:
                x = s[0] + s[3] & MASK
                yield ((x << 23 | x >> 41) & MASK) + s[0] & MASK
                t = s[1] << 17 & MASK
                s[2] ^= s[0]
                s[3] ^= s[1]
                s[1] ^= s[2]
                s[0] ^= s[3]
                s[2] ^= t
                s[3] = (s[3] << 45 | s[3] >> 19) & MASK

    from sdim._frame_forward import _digits
    size = _digits(q)[1]
    out = []
    while len(out) < count:
        source = words(len(out) // 1024)
        for _ in range(min(1024, count - len(out))):
            if q == 2:
                out.append(next(source) & 1)
            else:
                out.append([next(source) for _ in range(size)][0] * q >> 64)
    return out


@pytest.mark.parametrize("q", PRIMES)
def test_random_outcomes_are_the_fills_in_order(q):
    n = 50
    c = Circuit(n, q)
    for _ in range(45 if q < 200 else 3):
        c.add_gate("H", list(range(n)))
        c.add_gate("M", list(range(n)))
        c.add_gate("M", [0, 1])     # fixed ones have no fill
    core = held_of(c).core
    for seed in 0, 12345, MASK:
        row = counted_shot(core, seed).reshape(-1, n + 2)
        assert row[:, :n].reshape(-1).tolist() == fills(q, seed, row.shape[0] * n)
        assert np.array_equal(row[:, n:], row[:, :2])


def add_noise(c, rng, q, a, b, p):
    kind = rng.randrange(9)
    if kind < 3:
        c.add_gate("N1", [a, b], prob=rng.choice((p, p / 2, 0.99 * p)), noise_channel="fpd"[kind])
    elif kind < 5:
        c.add_gate("N2", a, b, prob=rng.choice((p, p / 3)))
    elif kind == 5:
        c.add_gate("N1", a, pauli_probs={(1, 0): p, (q - 1, 1): p / 2})
    elif kind == 6:
        c.add_gate("N2", a, b, pauli_probs={"X*,Z*": p, "Z*,X*": p / 2})
    elif kind == 7:
        c.add_gate("N1", a, prob=rng.choice((0.97, 1.0)), noise_channel="d")
    elif q < 4:
        dist = [1 / p] + [rng.random() / q ** 4 for _ in range(q ** 4 - 1)]
        c.add_gate("N2", a, b, prob_dist=[x / sum(dist) for x in dist])


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("tables", (False, True))
def test_errors_are_those_of_the_forward_frames(q, tables):
    """Without H every record is fixed, so its shift is a detector, and the batch sampler gives it."""
    hits = 0
    for size in range(12):
        rng = random.Random(100 * size + q)
        n, p = rng.choice((3, 8, 70)), rng.choice((0.01, 0.3))
        c, quiet, kept = Circuit(n, q), Circuit(n, q), []       # kept: which records aren't those of RESET
        for _ in range(rng.choice((40, 400))):
            a, b = rng.sample(range(n), 2)
            name = rng.choice(["CNOT", "CNOT_INV", "SWAP", "MUL", "X", "P", "M", "RESET", "noise", "noise"])
            if name == "noise":
                if tables:
                    add_noise(c, rng, q, a, b, p)
                else:
                    c.add_gate("N1", a, prob=p, noise_channel=rng.choice("fpd"))
                    c.add_gate("N2", a, b, prob=p / 2)
                continue
            params = {"a": rng.randrange(1, q)} if name == "MUL" else {}
            for circuit in c, quiet:
                circuit.add_gate(name, a, *([b] if name in ("CNOT", "CNOT_INV", "SWAP") else []), **params)
            if name in ("M", "RESET"):
                kept.append(name == "M")
        core, base = held_of(c), noiseless_shot(held_of(quiet).core, 1).reshape(-1)
        watched = Circuit(n, q)
        watched.operations = list(c.operations)
        for k in range(1, sum(kept) + 1):
            watched.add_gate("DETECTOR", expr=f"rec[-{k}]")
        plan = plan_of([watched], n, q)
        for seed in range(4):
            shots = ForwardShots(plan, seed, 1)
            out = [np.empty((1, w), np.int64) for w in plan.widths]
            shots.fill(shots.next(1), out, False)
            row = counted_records(core.core, seed, core.objects).row().reshape(-1)
            assert row.size == len(kept)
            shifts = (row.astype(object) - base.astype(object)) % q
            assert shifts[np.array(kept, bool)].tolist() == out[0][0, ::-1].tolist()
            hits += int(np.count_nonzero(out[0]))
    assert hits > 50


def test_detectors_of_a_memory():
    stim = pytest.importorskip("stim")
    for d in (3, 5, 7):
        text = str(stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=3 * d, after_clifford_depolarization=0.004,
                                          before_measure_flip_probability=0.02, after_reset_flip_probability=0.03))
        core, convert = core_of_text(text), stim.Circuit(text).compile_m2d_converter()
        circuit = from_stim(text)
        plan = plan_of([circuit], core.num_qudits, 2)
        kept = np.array([o.gate_id != 16 for o in circuit.operations if o.gate_id in (14, 15, 16)])
        for seed in range(20):
            want = [np.empty((1, w), np.uint8) for w in plan.widths]
            shots = ForwardShots(plan, seed, 1)
            shots.fill(shots.next(1), want, False)
            row = counted_shot(core, seed).reshape(1, -1)[:, kept].astype(bool)
            got = convert.convert(measurements=row, separate_observables=True)
            for a, b in zip(got, want):
                assert np.array_equal(a, b)


# From row 0 of sample_measurements(n) with sdim._streams.EVENTS, by the sampler in batches.
DIGESTS = {2: "df91768dab246eef", 3: "868b5c3b3b6556a0", 131: "dfd72d0e0ccdd6a9", 2147483629: "a8499cb88cd5da23"}


@pytest.mark.parametrize("q", DIGESTS)
def test_rows_of_the_batch_sampler(q):
    assert digest(q, lambda c, seed: counted_records((h := held_of(c)).core, seed, h.objects).row()) == DIGESTS[q]


def digest(q, shot):
    found = hashlib.sha256()
    for k in range(12):
        c = random_circuit(random.Random(k), q, 7, 200, tables=k % 2 == 1)
        found.update(repr(np.asarray(shot(c, 10 ** 15 + k)).reshape(-1).tolist()).encode())
    return found.hexdigest()[:16]


@pytest.mark.parametrize("q", PRIMES)
def test_the_tableau_and_the_generators(q):
    """The tableau runs the shot again and raises for another outcome or flag. No generator moves."""
    for k in range(6):
        h = held_of(random_circuit(random.Random(k), q, 6, 150, tables=k % 2 == 1))
        before = states()
        records = counted_records(h.core, k, h.objects)
        row = records.row()
        tableau_of(h.core, records)
        assert states() == before
        assert np.array_equal(counted_shot(h.core, k, h.objects), row)
    core, circuit = core_of_text(LONG, q), from_stim(LONG, q)
    assert np.array_equal(counted_shot(core, 5), counted_shot(held_of(circuit).core, 5))


def test_what_the_shot_leaves_to_others():
    core = new_core(2, 2)
    core.append_row(23, 1, [0])
    assert counted_records(core, 1) is None
    core = new_core(2, 2)
    core.open_loop(3)
    assert counted_records(core, 1) is None
    core = new_core(2, 2)
    core.append_row(17, 1, [0], "t", 0.0, 0, 0, 0)
    assert counted_records(core, 1) is None                                     # the table is missing
    assert counted_records(core, 1, [{"pauli_probs": {(1, 0): 1.5}}]) is None   # and here it isn't valid
    for empty in new_core(0, 3), new_core(2, 3):
        assert counted_shot(empty, 1).shape == noisy_shot(empty).shape == (1, 0)


def test_a_plan_of_another_circuit():
    from sdim._circuit_core import _facts, _plan_of
    table = [{"pauli_probs": {(1, 0): 0.5}}]
    cores = []
    for count in 1, 2:
        core = new_core(3, 3)
        for _ in range(count):
            core.append_row(17, 1, [0, 1], "t", 0.0, 0, 0, 0)
        core.append_row(14, 1, [0, 1])
        cores.append(core)
    plan = _plan_of(cores[0], table, False)
    facts = _facts(3, "auto")[2]
    assert cores[0].counted_shot(1, facts, plan.native, "scalar") is not None
    assert cores[1].counted_shot(1, facts, plan.native, "scalar") is None
