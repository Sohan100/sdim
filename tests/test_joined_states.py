"""
Carried states whose joined circuit has no model, since its T gates do not commute or a fault stands between two that would
have to merge. A state vector draws them. Exact laws come from the simulator of `_random_programs`, and at q = 2 from
xtim too.
"""
from __future__ import annotations

import collections
import random
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim._born_decisions import DrawnSampler
from sdim.magic import MagicCircuitError, carried_model, compile_sampler_from_carried_state, input_state_of

from . import _random_programs as rp
from .test_born_parts import _exact, _framed, _quiet, version  # noqa: F401

CODES = ("NONCOMMUTING_T_GATES", "FAULT_BETWEEN_MERGED_GATES")


def _parts(d: int, seed: int) -> tuple:
    """(n, producer, body of the consumer, its declarations) with T gates about two axes, on n ports."""
    rng = random.Random(f"joined states {d} {seed}")
    n = rng.choice([1, 2]) if d < 5 else 1
    producer = [("H", 0), ("T", 0), *rp.gates(rng, d, n, rng.randint(0, 4), 0, 0)[0]]
    noise = {(1, 0): 0.15, (0, 1): 0.1}
    if rng.random() < 0.3:
        # A fault between two gates that would have to merge, since their axis does not commute with that of the producer.
        body = [("H", 0), ("T", 0), ("N1", 0, noise), ("T_INV", 0)]
    else:
        body = [(rng.choice(["H", "H_INV"]), 0), ("N1", 0, noise), ("T", 0)]
    more, records = rp.gates(rng, d, n, rng.randint(1, 5), 1, 0)
    body += [*more, (rng.choice(["M", "M_X"]), rng.randrange(n)), ("H", 0), ("M", 0)]
    records += 2
    declared = rp.checks(rng, d, n, producer + body, 1, records)
    declared += [("DECISION", [(1, 1 + k)], k) for k in range(rng.choice([1, 2]))]
    return n, producer, body, declared


@pytest.mark.parametrize("d", (2, 3, 5, 7))
def test_the_laws_are_exact(version, d):  # noqa: F811
    seen = collections.Counter()
    for seed in range({2: 80, 3: 50, 5: 30, 7: 12}[d]):
        n, producer, body, declared = _parts(d, seed)
        state, consumer = input_state_of(rp.circuit(d, n, producer), range(n)), rp.circuit(d, n, body + declared)
        try:
            carried_model(consumer, state, range(n))
            continue
        except MagicCircuitError as error:
            if error.code not in CODES:
                continue
            code = error.code
        sampler = compile_sampler_from_carried_state(consumer, state, range(n), seed=seed)
        still = compile_sampler_from_carried_state(rp.circuit(d, n, _quiet(body) + declared), state, range(n))
        rng = np.random.default_rng(seed)
        frames = [[0] * (2 * n), *rng.integers(d, size=(2, 2 * n)).tolist()]
        which = rng.integers(len(frames), size=3000)
        rows = np.concatenate(sampler.sample(3000, input_frame=np.array(frames)[which]), axis=1)
        for i, frame in enumerate(frames):
            if isinstance(still, DrawnSampler):
                rp.assert_same(_exact(still, frame), _framed(d, n, producer, _quiet(body) + declared, frame))
                seen["exact"] += 1
            assert rp.p_value(rows[which == i], _framed(d, n, producer, body + declared, frame)) > 1e-7
        seen[code] += 1
    assert seen["exact"] > 15 and all(seen[code] for code in CODES), seen


@pytest.mark.parametrize("d", (2, 3, 5))
def test_frames_that_no_model_serves_are_drawn(version, d):  # noqa: F811
    """The rows of a sampler with a model follow the exact law for every frame, and only these frames leave the models."""
    drawn = 0
    for seed in range({2: 60, 3: 40, 5: 25}[d]):
        rng = random.Random(f"lost frames {d} {seed}")
        n = rng.choice([1, 2]) if d < 5 else 1
        producer = [("H", 0), ("T", 0), *rp.gates(rng, d, n, rng.randint(0, 3), 0, 0, 0, 0)[0]]
        # The T gates of qudit 0 merge across its port, and then a T gate about another axis comes.
        body = rp.undone(producer, 0)[:-1] + [("H", 0), ("T", 0), *rp.gates(rng, d, n, rng.randint(0, 3), 0, 1, 0, 0)[0]]
        body += [("M", 0), ("H", n - 1), ("M", n - 1), ("DECISION", [(1, 1)], 0), ("DECISION", [(1, 2)], 1)]
        state = input_state_of(rp.circuit(d, n, producer), range(n))
        try:
            model = carried_model(rp.circuit(d, n, body), state, range(n))
        except MagicCircuitError:
            continue
        sampler = model.compile_sampler(seed=seed)
        frames = np.random.default_rng(seed).integers(d, size=(4, 2 * n)).tolist()
        which = np.random.default_rng(seed).integers(4, size=3000)
        rows = np.concatenate(sampler.sample(3000, input_frame=np.array(frames)[which]), axis=1)
        for i, frame in enumerate(frames):
            assert rp.p_value(rows[which == i], _framed(d, n, producer, body, frame)) > 1e-7
            try:
                model.for_frame(frame)
            except MagicCircuitError:
                drawn += 1
        # A frame that some model serves is never taken for one that none serves, and the other way round.
        every = np.random.default_rng(seed).permutation(np.array(list(np.ndindex(*(d,) * (2 * n)))))[:120]
        lost, found = np.zeros(len(every), dtype=bool), True
        left = np.flatnonzero(model._failed(every) >= 0)
        while len(left) and found is not None:
            gone, found = sampler._look_up(every[left])
            lost[left[gone]] = True
            left = left[~gone]
            left = left[1:] if len(left) else left  # the first one has a model
        for frame, gone in zip(every.tolist(), lost):
            try:
                model.for_frame(frame)
                assert not gone, frame
            except MagicCircuitError:
                assert gone, frame
    assert drawn > 10


def test_what_is_refused():
    d = 3
    state = input_state_of(rp.circuit(d, 1, [("H", 0), ("T", 0)]), [0])
    s = compile_sampler_from_carried_state(rp.circuit(d, 1, [("H", 0), ("T", 0), ("H", 0), ("M", 0)]), state, [0], decisions=[-1])
    with pytest.raises(ValueError, match="NONCOMMUTING_T_GATES"):
        s.sample(1, return_fired=True)
    # A detector that is random without noise.
    with pytest.raises(MagicCircuitError, match="NONDETERMINISTIC_DETECTOR"):
        compile_sampler_from_carried_state(
            rp.circuit(d, 1, [("H", 0), ("T", 0), ("H", 0), ("M", 0), ("DETECTOR", [(1, 1)])]), state, [0])


def _peak() -> int:
    """The most memory that the process used, in KiB. 0 on Windows, which has no `resource`."""
    if sys.platform == "win32":
        return 0
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak // 1024 if sys.platform == "darwin" else peak       # macOS gives bytes


@pytest.mark.parametrize("d, n", ((2, 40), (3, 24), (5, 16)))
def test_a_state_that_is_too_large_is_refused_before_it_is_made(version, d, n):  # noqa: F811
    producer = [(name, a) for a in range(n) for name in ("H", "T")]
    body = [("CZ", a, b) for a in range(n) for b in range(a)]
    body += [(name, a) for a in range(n) for name in ("H", "T")]
    body += [("CZ", a, b) for a in range(n) for b in range(a)] + [(name, a) for a in range(n) for name in ("H", "T", "H", "M")]
    consumer = rp.circuit(d, n, body)
    state = input_state_of(rp.circuit(d, n, producer), range(n))
    before = _peak()
    with pytest.raises(MagicCircuitError, match=rf"\d+ (open )?qudits of dimension {d}") as info:
        compile_sampler_from_carried_state(consumer, state, range(n), decisions=range(-n, 0))
    assert info.value.code == "STATE_TOO_LARGE"
    assert _peak() - before < 200_000        # KiB, and the limit is 1 GiB


def test_live_xtim_has_the_same_laws():
    from ._xtim import run_xtim
    jobs, laws, lost = [], [], []
    for seed in range(200):
        n, producer, body, declared = _parts(2, seed)
        kept = [op for op in declared if op[0] != "LOGICAL_OBSERVABLE"]
        frame = np.random.default_rng(seed).integers(2, size=2 * n).tolist()
        jobs.append((n, producer, body + kept, frame))
    # A model that needs a merge across the port, and the frames that do not pass it.
    for frame in ([0, 0], [1, 0], [0, 1], [1, 1]):
        lost.append(len(jobs))
        jobs.append((1, [("H", 0), ("T", 0)], [("T_INV", 0), ("H", 0), ("T", 0), ("M", 0), ("DECISION", [(1, 1)], 0)], frame))
    for n, producer, body, frame in jobs:
        laws.append(_framed(2, n, producer, body, frame))
    ports = [" ".join(map(str, range(n))) for n, *_ in jobs]
    theirs = run_xtim("""
        out, n = [], 3000
        bits = lambda a, m: np.unpackbits(np.asarray(a, np.uint8), axis=1, bitorder='little')[:, :m].astype(int)
        for producer, text, frame in _args['jobs']:
            try:
                s = xtim.compile_twirl_sampler_from_ideal_state(text, ideal_state=xtim.input_state_of(producer), decisions=True)
                r = s.sample(n, seed=1, input_pauli=np.tile(np.array(frame, np.uint8), (n, 1)))
            except Exception as error:
                out.append(str(error)[:200])
                continue
            values = np.concatenate([bits(r.dets, s.num_detectors), bits(r.decisions, s.num_decisions)], axis=1)
            keys, counts = np.unique(values, axis=0, return_counts=True)
            out.append([keys.tolist(), counts.tolist()])
        _out(out)
    """, jobs=[(rp.stim_text(producer) + f"OUTPUT_QUBITS out {q}\n", f"INPUT_QUBITS in {q}\n" + rp.stim_text(body), frame)
               for q, (_, producer, body, frame) in zip(ports, jobs)])
    compared = 0
    for (n, producer, body, frame), law, found in zip(jobs, laws, theirs):
        if not isinstance(found, str):
            compared += 1
            assert rp.p_value(np.repeat(np.array(found[0]), found[1], axis=0), law) > 1e-7, (producer, body, frame)
    assert compared > 10, collections.Counter(found if isinstance(found, str) else "served" for found in theirs)
