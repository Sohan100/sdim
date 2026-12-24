"""
Circuits made of parts against exact laws: joined circuits, loops, segments that hand on a state, and decisions with
noise. The laws come from the simulator of `_random_programs`, which knows nothing of sdim, and at q = 2 from xtim too.
"""
from __future__ import annotations

import collections
import itertools
import random

import numpy as np
import pytest

from sdim.circuit_io import read_circuit, write_circuit
from sdim.magic import MagicCircuitError, compile_partitioned_sampler, compile_sampler_from_carried_state, decision_model
from sdim.magic import BranchedCircuit, carried_model, expectation_model, input_state_of
from sdim.port import Consume, compile_segment
from sdim.stim_io import from_stim
from sdim._loop_text import to_stim_loops

from . import _random_programs as rp

BORN = ("QUBIT_ROTATED_DECISION", "BORN_DECISION")
# The most qudits and records, so that a state vector follows all outcomes.
SIZE = {2: (3, 6), 3: (2, 4), 5: (2, 3)}
COUNT = {2: 60, 3: 50, 5: 35}


def _rng(kind: str, d: int, seed: int) -> random.Random:
    return random.Random(f"{kind} {d} {seed}")


def _declarations(rng, d: int, n: int, program: list, records: int, index: int) -> list:
    """Checks of the last records, a decision and at times the expectation of a Pauli."""
    out = rp.checks(rng, d, n, program, rng.randint(0, 2))
    out.append(("DECISION", [(1, rng.randint(1, min(records, 4)))], index))
    if rng.random() < 0.6:
        paulis = {a: rng.choice([(1, 0), (0, 1), (1, 1)]) for a in rng.sample(range(n), rng.randint(1, min(n, 2)))}
        out.append(("PAULI_EXPECTATION", index, paulis, [(rng.randrange(1, d), 1)] if rng.random() < 0.4 else []))
    return out


def _compare(c, d: int, n: int, program: list, seen) -> dict | None:
    """The circuit c against the program: the models exactly, and samples of both routes of the port."""
    run = rp.Run(d, n, program)
    law = run.law()
    try:
        rp.assert_same(rp.model_law(decision_model(c)), law)
        seen["served"] += 1
    except MagicCircuitError as error:
        if error.code not in BORN:
            seen["refused"] += 1
            return None
        seen["born"] += 1
    for groups in (False, True):
        r = compile_segment(c, Consume(detectors=True, observables=True, decisions=True, groups=groups)).run(1500, seed=1)
        assert rp.p_value(np.concatenate([r.detectors, r.observables, r.decisions], axis=1), law) > 1e-7
    np.testing.assert_allclose(rp.model_expectations(expectation_model(c)), run.expectations(), atol=1e-9)
    return law


def joined(d: int, seed: int, seen) -> tuple | None:
    """Two or three circuits of different widths and from different readers, joined and repeated."""
    rng = _rng("joined", d, seed)
    kept, parts = 0 if rng.random() < 0.7 else None, rng.choice([2, 2, 3])
    whole, program, width, records = None, [], 1, 0
    for i in range(parts):
        n, rounds = rng.randint(1, SIZE[d][0]), rng.choice([1, 2]) if i == 1 else 1
        part, made = rp.gates(rng, d, n, rng.randint(3, 7), max(1, SIZE[d][1] // 3), 1, records, kept)
        if i == 0:
            part = [("H", 0), ("T", 0), *part]
        width, last = max(width, n), i == parts - 1
        if last:
            part += rp.undone(program + part * rounds, 0) if kept == 0 and rounds == 1 else [("M", 0)]
            made += 1
        if rounds == 1 and records + made:
            index = sum(op[0] == "DECISION" for op in program)
            part += _declarations(rng, d, width, program + part, records + made, index)
            n = width
        text = d == 2 and rng.random() < 0.7
        try:
            c = from_stim(rp.stim_text(part)) if text else rp.circuit(d, n, part)
        except ValueError as error:                 # a text cannot name a record before its start
            assert "does not exist" in str(error)
            c = rp.circuit(d, n, part)
        c = c * rounds
        if whole is None:
            whole = c
        elif rng.random() < 0.5:
            whole = whole + c
        else:
            whole += c
        program, records = program + part * rounds, records + made * rounds
    return whole, width, program


def looped(d: int, seed: int, seen, tmp_path=None) -> tuple | None:
    """A loop, at times with one inside: literal REPEAT blocks at q = 2, and circuits times a number at odd q."""
    rng = _rng("looped", d, seed)
    n, kept = rng.randint(1, SIZE[d][0]), 0 if rng.random() < 0.7 else None
    room = SIZE[d][1] - 1
    first, a = rp.gates(rng, d, n, rng.randint(0, 4), 1, 1, 0, kept)
    first = [("H", 0), ("T", 0), *first]
    inner, b = rp.gates(rng, d, n, rng.randint(1, 3), 0, 0, a, kept) if rng.random() < 0.4 else ([], 0)
    rounds = 2 if inner else rng.choice([2, 3])
    body, b = rp.gates(rng, d, n, rng.randint(2, 6), max(1, (room - a) // rounds), 1, a, kept)
    body = body or [("T", 0)]
    found = rp.checks(rng, d, n, first + inner * 2 + body, 1, max(b, 1)) if b else []
    found = [("DETECTOR", terms) for _, terms in found]
    if rp.Run(d, n, first + (inner * 2 + body + found) * rounds).laws() is None:
        found = []                                  # fixed in the first round only
    body = body + found
    program = first + (inner * 2 + body) * rounds
    last = rp.undone(program, 0) if kept == 0 else [("M_X", 0)]
    last += _declarations(rng, d, n, program + last, a + b * rounds + 1, 0)
    program = program + last
    if d == 2:
        nested = f"REPEAT 2 {{\n{rp.stim_text(inner)}}}\n" if inner else ""
        text = f"{rp.stim_text(first)}REPEAT {rounds} {{\n{nested}{rp.stim_text(body)}}}\n{rp.stim_text(last)}"
        c = from_stim(text)
        if seed % 2:
            c = from_stim(to_stim_loops(c))
        seen["texts"].append(text)
    else:
        inside = rp.circuit(d, n, inner) * 2 + rp.circuit(d, n, body) if inner else rp.circuit(d, n, body)
        c = rp.circuit(d, n, first) + inside * rounds + rp.circuit(d, n, last)
        if seed % 2 and tmp_path is not None:
            write_circuit(c, str(tmp_path / "loop.chp"))
            c = read_circuit(str(tmp_path / "loop.chp"))
    return c, n, program


def noisy(d: int, seed: int, seen) -> tuple | None:
    """Two to four decisions of one circuit with up to three noise gates."""
    rng = _rng("noisy", d, seed)
    n, kept = rng.randint(1, SIZE[d][0]), 0 if rng.random() < 0.7 else None
    program, records = rp.gates(rng, d, n, rng.randint(6, 14), SIZE[d][1] - 1, 3 if d < 5 else 2, 0, kept)
    program = [("H", 0), ("T", 0), *program]
    program += rp.undone(program, 0) if kept == 0 else [("M_X", 0)]
    out = _declarations(rng, d, n, program, records + 1, 0)
    out += [("DECISION", [(1, rng.randint(1, records + 1))], k) for k in range(1, rng.randint(2, 4))]
    return rp.circuit(d, n, program + out), n, program + out


@pytest.mark.parametrize("d", (2, 3, 5))
@pytest.mark.parametrize("make", (joined, looped, noisy))
def test_models_and_samples_have_the_exact_law(make, d, tmp_path):
    seen = collections.defaultdict(int, texts=[])
    more = {"tmp_path": tmp_path} if make is looped else {}
    for seed in range(COUNT[d]):
        try:
            c, n, program = make(d, seed, seen, **more)
            _compare(c, d, n, program, seen)
        except rp.TooLarge:
            continue
    assert seen["served"] > COUNT[d] // 2 and seen["served"] + seen["born"] + seen["refused"] > COUNT[d] * 0.9, dict(seen)


def _segments(d: int, seed: int) -> tuple:
    """(producer, consumer, its declarations, qudits of the consumer in the composite) with a T state on qudit 0."""
    rng = _rng("segments", d, seed)
    wide = 2 if d < 5 else 1
    producer, _ = rp.gates(rng, d, wide, rng.randint(1, 5), 1, 1, 0, 0)
    producer = [("H", 0), ("T", 0), *producer]
    # The consumer has the T state on its last qudit, and a fresh qudit before it.
    name_of = {1: 0, 0: wide}
    consumer, records = rp.gates(rng, d, 2, rng.randint(2, 7), 2, 2 if d < 5 else 1, 0, 1)
    back = {0: 1}
    consumer += rp.undone([(op[0], back.get(op[1], -1)) for op in producer] + consumer, 1)
    quiet = [op for op in producer if op[0] != "N1"] + rp.renamed(consumer, name_of)
    declared = rp.checks(rng, d, wide + 1, quiet, 2, records + 1)
    declared += [("DECISION", [(1, rng.randint(1, records + 1))], 0)]
    return producer, consumer, declared, name_of, wide


@pytest.mark.parametrize("d", (2, 3, 5))
def test_a_segment_hands_its_state_to_the_next_one(d):
    """
    The law of a consumer on a carried state for a Pauli on its port. The residual Pauli of a run of the producer
    through `sdim.port` is such a Pauli, and with it the consumer has the law of the two circuits in a row.
    """
    seen = collections.Counter()
    for seed in range(COUNT[d]):
        producer, consumer, declared, name_of, wide = _segments(d, seed)
        placed, n = rp.renamed(consumer, name_of) + declared, wide + 1
        try:
            model = carried_model(rp.circuit(d, 2, consumer + declared), input_state_of(rp.circuit(d, wide, producer), [0]), [1])
            sampler = compile_sampler_from_carried_state(rp.circuit(d, 2, consumer + declared),
                                                         input_state_of(rp.circuit(d, wide, producer), [0]), [1], seed=seed)
        except MagicCircuitError:
            continue
        # The first faults of the whole are those of the producer.
        laws, held = rp.Run(d, n, producer + placed).laws(), sum(op[0] == "N1" for op in producer)
        for noise in {key[:held] for key in laws}:
            law = rp.added(part for key, part in laws.items() if key[:held] == noise)
            law = {key: p / sum(law.values()) for key, p in law.items()}
            taken = iter(noise)
            sure = [op if op[0] != "N1" else ("N1", op[1], {list(op[2])[k - 1]: 1.0} if k else {(1, 0): 0.0})
                    for op, k in ((op, next(taken) if op[0] == "N1" else 0) for op in producer)]
            c = rp.circuit(d, wide, sure)
            c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
            try:
                segment = compile_segment(c, Consume(groups=True, output=True))
            except MagicCircuitError as error:
                assert error.code == "RF_RECORD_ON_OUTPUT"
                continue
            r = segment.run(1, seed=0)
            if len(segment.plan_structure(r.group_keys[0]).axes):
                seen["rotated"] += 1
                continue                            # more than a Pauli
            frame = r.group_prefix[0].tolist()
            try:
                served = model.for_frame(frame)
            except MagicCircuitError:
                continue
            rp.assert_same(rp.model_law(served, frame), law)
            rows = np.concatenate(sampler.sample(1000, input_frame=np.tile(frame, (1000, 1))), axis=1)
            assert rp.p_value(rows, law) > 1e-7
            seen["turned" if any(frame) else "plain"] += 1
    assert seen["plain"] > 10 and seen["turned"] > 5, seen


def branched(d: int, seed: int) -> tuple:
    """A T state through three blocks, of which the second and the third run for one value of an input each."""
    rng = _rng("branched", d, seed)
    n, blocks = rng.randint(1, 2), []
    for k in range(4):
        block, records = rp.gates(rng, d, n, rng.randint(1, 5), 1, 1 if k else 0, 0, 0)
        if k == 0:
            block = [("H", 0), ("T", 0), *block]
        elif k < 3:
            block += rp.undone(block, 0)[:-1]       # a block that can be left out leaves the T state alone
        else:
            block += [*rp.undone(blocks[0] + block, 0), ("DECISION", [(1, 1)], 0)]
        if records and k < 3:
            block += [("DETECTOR", terms) for _, terms in rp.checks(rng, d, n, block, 1, 1)]
        blocks.append(block)
    return n, blocks, [None, (0, 1), (1, rng.randrange(1, d)), None]


def _taken(blocks, conditions, pattern) -> list:
    return [op for block, on in zip(blocks, conditions) if on is None or pattern[on[0]] == on[1] for op in block]


@pytest.mark.parametrize("d", (2, 3, 5))
def test_every_pattern_of_the_blocks_has_the_exact_law(d):
    compared = 0
    for seed in range(COUNT[d] // 2):
        n, blocks, conditions = branched(d, seed)
        c = BranchedCircuit(n, d, 2)
        for block, on in zip(blocks, conditions):
            c.add(rp.circuit(d, n, block)) if on is None else c.add_if(on[0], rp.circuit(d, n, block), on[1])
        sampler = compile_partitioned_sampler(c, seed=seed)
        for pattern in itertools.product((0, 1, d - 1), repeat=2):
            run = rp.Run(d, n, _taken(blocks, conditions, pattern))
            if run.laws() is None:
                continue                            # a detector that another block makes random
            try:
                model = sampler.model_for_pattern(pattern)
            except MagicCircuitError:
                continue
            rp.assert_same(rp.model_law(model), run.law())
            compared += 1
    assert compared > COUNT[d]


def test_live_xtim_has_the_same_laws():
    """The same programs at q = 2 through xtim, the loops as the same text and the segments through its ports."""
    from ._xtim import run_xtim
    jobs, laws = [], []

    def add(law, program, **job):
        # xtim's port gives no observables.
        sizes = [sum(op[0] == name for op in program) for name in rp.RECORDS]
        jobs.append(job)
        laws.append(rp.added({key[:sizes[0]] + key[sizes[0] + sizes[1]:]: p} for key, p in law.items()))

    for make in (joined, looped, noisy):
        for seed in range(60):
            seen = collections.defaultdict(int, texts=[])
            _, n, program = make(2, seed, seen)
            text = seen["texts"][0] if seen["texts"] else rp.stim_text(program, False)
            text = "".join(line for line in text.splitlines(True) if "PAULI_EXPECTATION" not in line)
            add(rp.Run(2, n, program).law(), program, text=text)
    for seed in range(120):
        producer, consumer, declared, name_of, wide = _segments(2, seed)
        producer = [op for op in producer if op[0] != "N1"]
        if any(op[0] in ("M", "M_X", "FEEDBACK") for op in producer):
            continue
        frame = [seed & 1, seed >> 1 & 1]
        port = [("N1", 0, {tuple(frame): 0.5})] if any(frame) else []
        program = producer + port + rp.renamed(consumer, name_of) + declared
        sets = rp.Run(2, wide + 1, program).laws()
        law = rp.added(part for key, part in sets.items() if not port or key[0])
        law = {key: p / sum(law.values()) for key, p in law.items()}
        # xtim's sampler of a carried state gives the detectors and the decisions.
        add(law, program, text="INPUT_QUBITS in 1\n" + rp.stim_text(consumer + declared), frame=frame,
            producer=rp.stim_text(producer) + "OUTPUT_QUBITS out 0\n")
    theirs = run_xtim("""
        import xtim.port as port
        out, n = [], 3000
        bits = lambda a, m: np.unpackbits(np.asarray(a, np.uint8), axis=1, bitorder='little')[:, :m].astype(int)
        for job in _args['jobs']:
            try:
                if 'frame' in job:
                    s = xtim.compile_twirl_sampler_from_ideal_state(
                        job['text'], ideal_state=xtim.input_state_of(job['producer']), decisions=True)
                    r = s.sample(n, seed=1, input_pauli=np.tile(np.array(job['frame'], np.uint8), (n, 1)))
                    parts = [bits(r.dets, s.num_detectors), bits(r.decisions, s.num_decisions)]
                else:
                    r = port.compile(job['text'], port.Consume(dets=True, decisions=True)).run(n, seed=1)
                    parts = [np.asarray(a).astype(int).reshape(n, -1) for a in (r.dets, r.decisions)]
            except Exception as error:
                out.append(str(error)[:200])
                continue
            keys, counts = np.unique(np.concatenate(parts, axis=1), axis=0, return_counts=True)
            out.append([keys.tolist(), counts.tolist()])
        _out(out)
    """, jobs=jobs)
    compared = collections.Counter()
    for job, law, found in zip(jobs, laws, theirs):
        if not isinstance(found, str):
            compared["segments" if "frame" in job else "circuits"] += 1
            assert rp.p_value(np.repeat(np.array(found[0]), found[1], axis=0), law) > 1e-7, job
    assert compared["circuits"] > 150 and compared["segments"] > 20, (compared, theirs)
