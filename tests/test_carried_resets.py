"""Consumers that reset an input qudit before any other use, which throws a part of the carried state away."""
from __future__ import annotations

import collections
import random

import numpy as np
import pytest

from sdim.magic import MagicCircuitError, carried_model, compile_sampler_from_carried_state, input_state_of

from . import _random_programs as rp

# The most qudits of a part.
WIDE = {2: 2, 3: 2, 5: 2}


def _parts(d: int, seed: int) -> tuple:
    """(producer, consumer, its declarations): both on the same qudits, all of them ports, the first ones reset at once."""
    rng = random.Random(f"resets {d} {seed}")
    n = WIDE[d]
    producer, _ = rp.gates(rng, d, n, rng.randint(2, 6), 0, 0)
    producer = [("H", 0), ("T", 0), ("CNOT", 0, 1), *producer]
    gone = rng.sample(range(n), rng.choice([1, 1, 2]))
    body, records = rp.gates(rng, d, n, rng.randint(2, 7), 2, 1)
    consumer = [("RESET", a) for a in gone] + body + [(rng.choice(["M", "M_X"]), rng.randrange(n))]
    declared = rp.checks(rng, d, n, producer + consumer, 2, records + 1)
    return producer, consumer, [*declared, ("DECISION", [(1, rng.randint(1, records + 1))], 0)]


def _with_frame(d: int, producer, consumer, frame) -> dict:
    """The law of the consumer with the noise, after the Pauli `frame` on the ports."""
    n = WIDE[d]
    port = [("N1", a, {(frame[a], frame[n + a]): 0.5}) for a in range(n) if frame[a] or frame[n + a]]
    laws = rp.Run(d, n, producer + port + consumer).laws()
    law = rp.added(part for noise, part in laws.items() if all(noise[:len(port)]))
    return {key: p / sum(law.values()) for key, p in law.items()}


@pytest.mark.parametrize("d", (2, 3, 5))
def test_the_law_is_that_of_the_circuits_in_a_row(d):
    n, seen = WIDE[d], collections.Counter()
    for seed in range({2: 120, 3: 80, 5: 40}[d]):
        producer, consumer, declared = _parts(d, seed)
        state = input_state_of(rp.circuit(d, n, producer), range(n))
        body = rp.circuit(d, n, consumer + declared)
        try:
            model = carried_model(body, state, range(n))
        except MagicCircuitError:
            continue
        sampler = compile_sampler_from_carried_state(body, state, range(n), seed=seed)
        for frame in ([0] * (2 * n), np.random.default_rng(seed).integers(d, size=2 * n).tolist()):
            try:
                served = model.for_frame(frame)
            except MagicCircuitError:
                continue
            law = _with_frame(d, producer, consumer + declared, frame)
            rp.assert_same(rp.model_law(served, frame), law)
            rows = np.concatenate(sampler.sample(1000, input_frame=np.tile(frame, (1000, 1))), axis=1)
            assert rp.p_value(rows, law) > 1e-7
            seen["turned" if any(frame) else "plain"] += 1
    assert seen["plain"] > 15 and seen["turned"] > 10, seen


def test_live_xtim_has_the_same_laws():
    from ._xtim import run_xtim
    jobs, laws = [], []
    for seed in range(120):
        producer, consumer, declared = _parts(2, seed)
        frame = np.random.default_rng(seed).integers(2, size=4).tolist()
        # xtim's sampler of a carried state gives the detectors and the decisions.
        kept = [op for op in declared if op[0] != "LOGICAL_OBSERVABLE"]
        jobs.append({"producer": rp.stim_text(producer) + "OUTPUT_QUBITS out 0 1\n", "frame": frame,
                     "text": "INPUT_QUBITS in 0 1\n" + rp.stim_text(consumer + kept)})
        laws.append(_with_frame(2, producer, consumer + kept, frame))
    theirs = run_xtim("""
        out, n = [], 3000
        bits = lambda a, m: np.unpackbits(np.asarray(a, np.uint8), axis=1, bitorder='little')[:, :m].astype(int)
        for job in _args['jobs']:
            try:
                s = xtim.compile_twirl_sampler_from_ideal_state(
                    job['text'], ideal_state=xtim.input_state_of(job['producer']), decisions=True)
                r = s.sample(n, seed=1, input_pauli=np.tile(np.array(job['frame'], np.uint8), (n, 1)))
            except Exception as error:
                out.append(str(error)[:200])
                continue
            values = np.concatenate([bits(r.dets, s.num_detectors), bits(r.decisions, s.num_decisions)], axis=1)
            keys, counts = np.unique(values, axis=0, return_counts=True)
            out.append([keys.tolist(), counts.tolist()])
        _out(out)
    """, jobs=jobs)
    compared = 0
    for job, law, found in zip(jobs, laws, theirs):
        if not isinstance(found, str):
            compared += 1
            assert rp.p_value(np.repeat(np.array(found[0]), found[1], axis=0), law) > 1e-7, job
    assert compared > 60, theirs
