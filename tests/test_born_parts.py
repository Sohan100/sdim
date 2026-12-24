"""
Decisions with any law (xtim's `BORN` columns) on a carried state and in `IF` blocks, against exact laws. The laws come
from the simulator of `_random_programs`, which knows nothing of sdim, and at q = 2 from xtim too.
"""
from __future__ import annotations

import collections
import itertools
import pickle
import random

import numpy as np
import pytest

from sdim import _backend
from sdim._born_decisions import DrawnSampler
from sdim.magic import BranchedCircuit, MagicCircuitError, carried_model, compile_partitioned_sampler
from sdim.magic import compile_sampler_from_carried_state, input_state_of
from sdim.reports import report

from . import _random_programs as rp

NATIVE = _backend._native()
CODE = {2: "QUBIT_ROTATED_DECISION", 3: "BORN_DECISION", 5: "BORN_DECISION"}


@pytest.fixture(params=["native", "python"])
def version(request, monkeypatch):
    if request.param == "native":
        if NATIVE is None:
            pytest.skip("the C++ extension is not built")
    else:
        monkeypatch.setattr(_backend, "_native_module", False)
    return request.param


def _exact(sampler, frame=None) -> dict:
    """The law of a sampler of a circuit without noise, by the walk of its engine over all outcomes."""
    state = sampler._sampler
    held = len(state._engine.fault_rows)
    rows = np.zeros(held + sampler.num_detectors + sampler.num_observables + sampler.num_decisions, dtype=np.int64)
    if frame is not None:
        rows = np.asarray(frame, dtype=np.int64) @ state._frame % state.dimension
    law = np.asarray(state._engine.law(*(part.astype(np.uint32) for part in (rows[:held], rows[held:]))))
    keys = itertools.product(range(state.dimension), repeat=len(rows) - held)
    return {key: p for key, p in zip(keys, law.tolist()) if p > 0}


def _carried(d: int, seed: int) -> tuple:
    """(producer, consumer, declarations) on n qudits, all of them ports, with a T state read in the X basis."""
    rng = random.Random(f"born carried {d} {seed}")
    n = 2 if d < 5 or seed % 2 else 1
    producer = [("H", 0), ("T", 0)] + ([("CNOT", 0, 1)] if n == 2 and rng.random() < 0.5 else [])
    producer += rp.gates(rng, d, n, rng.randint(0, 4), 0, 0, 0, 0)[0]
    body, records = rp.gates(rng, d, n, rng.randint(1, 6), 1, 1, 0, 0)
    body += [(rng.choice(["M_X", "H"]), 0), (rng.choice(["M", "M_X"]), 0)]
    records += sum(op[0] in ("M", "M_X") for op in body[-2:])
    declared = rp.checks(rng, d, n, producer + body, 1, records)
    declared += [("DECISION", [(1, rng.randint(1, records))], k) for k in range(rng.choice([1, 2]))]
    return n, producer, body, declared


def _framed(d: int, n: int, producer, consumer, frame) -> dict:
    port = [("N1", a, {(frame[a], frame[n + a]): 0.5}) for a in range(n) if frame[a] or frame[n + a]]
    laws = rp.Run(d, n, producer + port + consumer).laws()
    law = rp.added(part for noise, part in laws.items() if all(noise[:len(port)]))
    return {key: p / sum(law.values()) for key, p in law.items()}


def _quiet(program) -> list:
    return [op for op in program if op[0] != "N1"]


@pytest.mark.parametrize("d", (2, 3, 5))
def test_born_decisions_on_a_carried_state(version, d):
    seen = collections.Counter()
    for seed in range({2: 70, 3: 50, 5: 24}[d]):
        n, producer, body, declared = _carried(d, seed)
        state = input_state_of(rp.circuit(d, n, producer), range(n))
        consumer = rp.circuit(d, n, body + declared)
        try:
            carried_model(consumer, state, range(n))
            continue
        except MagicCircuitError as error:
            if error.code != CODE[d]:
                continue
        sampler = compile_sampler_from_carried_state(consumer, state, range(n), seed=seed)
        still = compile_sampler_from_carried_state(rp.circuit(d, n, _quiet(body) + declared), state, range(n))
        rng = np.random.default_rng(seed)
        frames = [[0] * (2 * n), *rng.integers(d, size=(3, 2 * n)).tolist()]
        for frame in frames:
            law = _framed(d, n, producer, _quiet(body) + declared, frame)
            if isinstance(still, DrawnSampler):
                rp.assert_same(_exact(still, frame), law)
                seen["exact"] += 1
        # One call with another frame in every shot, and the noise.
        which = rng.integers(len(frames), size=4000)
        rows = np.concatenate(sampler.sample(4000, input_frame=np.array(frames)[which]), axis=1)
        for i, frame in enumerate(frames):
            assert rp.p_value(rows[which == i], _framed(d, n, producer, body + declared, frame)) > 1e-7
        seen["sampled"] += 1
    assert seen["exact"] > 20 and seen["sampled"] > 7, seen


def _blocks(d: int, seed: int) -> tuple:
    """Three blocks on n qudits, the second one for one value of an input, and a T state read in the X basis."""
    rng = random.Random(f"born blocks {d} {seed}")
    n = rng.randint(1, 2)
    first = [("H", 0), ("T", 0), *rp.gates(rng, d, n, rng.randint(0, 3), 0, 1, 0, 0)[0]]
    second = rp.gates(rng, d, n, rng.randint(1, 4), 0, 1, 0, 0)[0] + [(rng.choice(["P", "Z", "H", "X"]), 0)]
    last = [("M_X", 0), ("H", 0), ("M", 0), ("DECISION", [(1, 2)], 0), ("DECISION", [(1, 1)], 1)]
    return n, [first, second, last], [None, (0, rng.randrange(1, d)), None]


@pytest.mark.parametrize("d", (2, 3, 5))
def test_born_decisions_in_blocks(version, d):
    seen = collections.Counter()
    for seed in range({2: 40, 3: 30, 5: 16}[d]):
        n, blocks, conditions = _blocks(d, seed)
        c, still = BranchedCircuit(n, d, 1), BranchedCircuit(n, d, 1)
        for block, on in zip(blocks, conditions):
            for to, part in ((c, block), (still, _quiet(block))):
                part = rp.circuit(d, n, part)
                to.add(part) if on is None else to.add_if(on[0], part, on[1])
        sampler, quiet = compile_partitioned_sampler(c, seed=seed), compile_partitioned_sampler(still, seed=seed)
        inputs = np.random.default_rng(seed).integers(d, size=(4000, 1))
        rows = np.concatenate(sampler.sample(inputs)[:3], axis=1)
        for taken in (False, True):
            program = blocks[0] + (blocks[1] if taken else []) + blocks[2]
            mine = (inputs[:, 0] == conditions[1][1]) == taken
            assert rp.p_value(rows[mine], rp.Run(d, n, program).law()) > 1e-7
            pattern = [conditions[1][1] if taken else 0]
            one = quiet.sampler_for_pattern(pattern)
            if isinstance(one, DrawnSampler):
                rp.assert_same(_exact(one), rp.Run(d, n, _quiet(program)).law())
                with pytest.raises(MagicCircuitError, match=CODE[d]):
                    quiet.model_for_pattern(pattern)
                seen["born"] += 1
        assert all(sum(p["decisions"].values()) == 2 for p in report(sampler)["patterns"])
    assert seen["born"] > 20, seen


@pytest.mark.parametrize("d", (2, 3))
def test_the_rows_do_not_depend_on_the_calls_or_the_version(d, monkeypatch):
    producer, body = [("H", 0), ("T", 0)], [("N1", 0, {(1, 0): 0.2}), ("P", 0), ("M_X", 0), ("DECISION", [(1, 1)], 0)]
    state, consumer = input_state_of(rp.circuit(d, 1, producer), [0]), rp.circuit(d, 1, body)
    frame = np.random.default_rng(1).integers(d, size=(1500, 2))

    def rows(*sizes):
        s, at, out = compile_sampler_from_carried_state(consumer, state, [0], seed=5), 0, []
        for n in sizes:
            out.append(np.concatenate(s.sample(n, input_frame=frame[at:at + n]), axis=1))
            at += n
        return np.concatenate(out)

    whole = rows(1500)
    assert (rows(3, 0, 253, 300, 944) == whole).all()
    # A frame of zeros is no frame, and only the shots with a frame change.
    plain = compile_sampler_from_carried_state(consumer, state, [0], seed=5).sample(1500)[2]
    zero = compile_sampler_from_carried_state(consumer, state, [0], seed=5).sample(1500, input_frame=0 * frame)[2]
    assert (plain == zero).all() and (plain == whole)[~frame.any(axis=1)].all() and (plain != whole).any()
    monkeypatch.setattr(_backend, "_native_module", False)
    assert (rows(1500) == whole).all()


def test_what_a_born_sampler_refuses():
    state = input_state_of(rp.circuit(3, 1, [("H", 0), ("T", 0)]), [0])
    s = compile_sampler_from_carried_state(rp.circuit(3, 1, [("M_X", 0)]), state, [0], decisions=[-1], dtype=np.int8)
    assert s.sample(2)[2].dtype == np.int8 and (s.num_detectors, s.num_observables, s.num_decisions) == (0, 0, 1)
    for option in ("return_fired", "return_coins"):
        with pytest.raises(ValueError, match="BORN_DECISION"):
            s.sample(1, **{option: True})
    with pytest.raises(ValueError, match=r"shape \(2, 2\)"):
        s.sample(2, input_frame=np.zeros((2, 1), dtype=int))
    with pytest.raises(TypeError, match="pickled"):
        pickle.dumps(s)


def test_live_xtim_has_the_same_laws():
    from ._xtim import run_xtim
    jobs, laws = [], []
    for seed in range(80):
        n, producer, body, declared = _carried(2, seed)
        kept, frame = [op for op in declared if op[0] != "LOGICAL_OBSERVABLE"], [seed & 1, 0, seed >> 1 & 1, 0]
        ports = " ".join(map(str, range(n)))
        jobs.append({"producer": rp.stim_text(producer) + f"OUTPUT_QUBITS out {ports}\n", "frame": frame[:1] + [0] * (n - 1)
                     + frame[2:3] + [0] * (n - 1), "text": f"INPUT_QUBITS in {ports}\n" + rp.stim_text(body + kept)})
        laws.append(_framed(2, n, producer, body + kept, jobs[-1]["frame"]))
    for seed in range(40):
        n, blocks, _ = _blocks(2, seed)
        text = [rp.stim_text(block) for block in blocks]
        for bit in (0, 1):
            jobs.append({"text": f"INPUT_BITS b 1\n{text[0]}IF b[0] {{\n{text[1]}}}\n{text[2]}", "bit": bit})
            laws.append(rp.Run(2, n, blocks[0] + blocks[1] * bit + blocks[2]).law())
    theirs = run_xtim("""
        out, n = [], 3000
        bits = lambda a, m: np.unpackbits(np.asarray(a, np.uint8), axis=1, bitorder='little')[:, :m].astype(int)
        for job in _args['jobs']:
            try:
                if 'bit' in job:
                    s = xtim.compile_twirl_sampler(job['text'], selfcheck=0, decisions=True)
                    r = s.sample(n, seed=1, decision_bits=np.full((n, 1), job['bit'], np.uint8), return_mask=True)
                else:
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
    compared = collections.Counter()
    for job, law, found in zip(jobs, laws, theirs):
        if not isinstance(found, str):
            compared["blocks" if "bit" in job else "carried"] += 1
            assert rp.p_value(np.repeat(np.array(found[0]), found[1], axis=0), law) > 1e-7, job
    assert compared["blocks"] > 40 and compared["carried"] > 40, (compared, theirs)
