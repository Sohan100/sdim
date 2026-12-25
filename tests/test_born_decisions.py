"""
Decisions with a Born law through `sdim.port` and `sdim.attempts`: exact laws against the state vector and against
xtim, the totals of the groups against the other route, and the streams.
"""
from __future__ import annotations

import numpy as np
import pytest

from sdim import Circuit, _backend, _born_decisions
from sdim._born_decisions import BornDecisions, _entries, port_decisions
from sdim.attempts import compile_attempts, sample_until_accept
from sdim.magic import MagicCircuitError, decision_model
from sdim.port import Consume, compile_segment
from sdim.stim_io import to_stim

from . import _statevector as sv
from .test_magic_small_calls import _free, _LockWithoutMemory
from .test_port_decisions import _p_value
from .test_port_tables import _declared, _random, _record_law

NATIVE = _backend._native()


@pytest.fixture(params=["python", "native"])
def version(request, monkeypatch):
    if request.param == "native":
        if NATIVE is None:
            pytest.skip("the C++ extension is not built")
    else:
        monkeypatch.setattr(_backend, "_native_module", False)
    return request.param


def _refused(c):
    """The error of `decision_model`, or None."""
    try:
        decision_model(c)
    except MagicCircuitError as error:
        return error
    return None


def _noisy(d, p=0.3):
    """A checked T state, two records with Born laws that hang together, a coin and a record that is fixed."""
    c, places = Circuit(4, d), 0
    for op in (("H", 0), ("T", 0), ("N1", 0), ("T_INV", 0), ("H_INV", 0), ("M", 0), ("H", 1), ("T", 1), ("N1", 1), ("H_INV", 1),
               ("CNOT", 1, 2), ("M", 1), ("N1", 2), ("M", 2), ("H", 3), ("M", 3), ("M", 3)):
        places += op[0] == "N1"
        # At q = 5 without the last noise gate, so that the state vector has few branches.
        if op[0] != "N1" or d < 5 or places < 3:
            c.add_gate(*op, **({"prob": p} if op[0] == "N1" else {}))
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[3] + {d - 1}*rec[4]")
    for k, rec in enumerate((-4, -3, -2, -5)):
        c.add_gate("DECISION", index=k, rec=rec)
    return c


def _full_law(c):
    """The exact law of (detector, observable, decisions) with the noise."""
    d = c.dimension
    plain = Circuit(c.num_qudits, d)
    plain.operations.extend(op for op in c.operations if op.name != "DECISION")
    out: dict = {}
    for rec, p in sv.record_law(plain, max_branches=1_000_000).items():
        r = [int(v) % d for v in rec]
        key = (r[0], (r[3] - r[4]) % d, r[1], r[2], r[3], r[0])
        out[key] = out.get(key, 0.0) + p
    return out


@pytest.mark.parametrize("d", (2, 3, 5))
def test_all_routes_follow_the_state_vector(version, d):
    c = _noisy(d)
    assert _refused(c).code in ("QUBIT_ROTATED_DECISION", "BORN_DECISION")
    law, shots = _full_law(c), 6_000 if version == "python" else 60_000
    rows = []
    for groups in (False, True):
        segment = compile_segment(c, Consume(detectors=True, observables=True, decisions=True, groups=groups))
        assert [row.kind for row in segment.decision_table][2:] == ["coin", "deterministic"]
        assert "born" in [row.kind for row in segment.decision_table][:2]
        r = segment.run(shots, seed=d)
        rows.append(np.concatenate([r.detectors, r.observables, r.decisions], axis=1))
        assert rows[-1].dtype == np.int64 and _p_value(rows[-1], law) > 1e-6
    # The groups take nothing from the stream.
    np.testing.assert_array_equal(*rows)
    np.testing.assert_array_equal(r.group_decisions, r.decisions[r.group_first_shot])
    assert r.counters["shots"] == shots and r.counters["groups"] == r.num_groups > 3 and r.counters["rotating_shots"] > 0
    assert r.counters["state_bytes"] == 16 * d ** r.counters["state_qudits"]
    for read in (r.group_law, r.group_outcomes):
        with pytest.raises(ValueError, match="kind 'born'"):
            read(0)


@pytest.mark.skipif(NATIVE is None, reason="the C++ extension is not built")
@pytest.mark.parametrize("d", (2, 3, 7))
def test_the_versions_and_the_calls_agree(d, monkeypatch):
    c = _noisy(d)
    consume = Consume(detectors=True, observables=True, decisions=True, groups=True)
    segment = compile_segment(c, consume)
    a, b, short = segment.run(5_000, seed=4), segment.run(5_000, seed=4), segment.run(700, seed=4)
    other = segment.run(5_000, seed=5)
    monkeypatch.setattr(_backend, "_native_module", False)
    slow = compile_segment(c, consume).run(5_000, seed=np.random.SeedSequence(4))
    for r in (b, slow):
        for name in ("detectors", "observables", "decisions", "group_id"):
            np.testing.assert_array_equal(getattr(a, name), getattr(r, name))
        assert a.group_keys == r.group_keys and a.counters == r.counters
    np.testing.assert_array_equal(short.decisions, a.decisions[:700])
    np.testing.assert_array_equal(short.group_id, a.group_id[:700])
    assert not np.array_equal(other.decisions, a.decisions)
    assert segment.run(0, seed=1).decisions.shape == (0, 4) and segment.run(0, seed=1).num_groups == 0


@pytest.mark.parametrize("d, count", ((2, 500), (3, 250), (5, 150)))
def test_exact_laws_of_random_circuits(version, d, count):
    """With sure faults the engine gives the law of the decisions itself, without a sample."""
    seen = 0
    for seed in range(count if version == "native" else count // 4):
        c, records = _random(d, seed, 4 if d == 2 else 3 if d == 3 else 2)
        c = _declared(c, records)
        error = _refused(c)
        if error is None or error.code not in ("QUBIT_ROTATED_DECISION", "BORN_DECISION"):
            continue
        sampler = compile_segment(c, Consume(decisions=True))._decided.compile_sampler(0)
        engine = sampler._engine
        digits = np.zeros(len(engine.fault_rows) + records, dtype=np.uint32)
        _, faults = sampler._whole(0)
        if faults is not None:
            shot, row, value = _entries(faults, d)
            digits[row[shot == 0]] = value[shot == 0]
        held = len(engine.fault_rows)
        found = np.asarray(engine.law(digits[:held].copy(), digits[held:].copy())).reshape((d,) * records)
        want = np.zeros((d,) * records)
        for key, p in _record_law(c, range(records), True).items():
            want[key] = p
        assert np.abs(found - want).max() < 1e-9, seed
        seen += 1
    assert seen > (20 if version == "native" else 4), seen


@pytest.mark.parametrize("d", (2, 3, 5))
def test_the_groups_are_those_of_the_other_route(version, d):
    """On circuits that `decision_model` serves, every shot lies in the law that it gives for the totals of the shot."""
    seen = turned = 0
    for seed in range(60 if version == "native" else 20):
        c, records = _random(d, seed, 3)
        noisy = Circuit(c.num_qudits, d)
        for op in _declared(c, records).operations:
            if op.name == "N1":
                noisy.add_gate("N1", op.qudit_index, prob=0.5)
            else:
                noisy.operations.append(op)
        try:
            exact = decision_model(noisy)
        except MagicCircuitError:
            continue
        born = BornDecisions(noisy, True, MagicCircuitError("BORN_DECISION", "", targets=()))
        x, ptr, key, value = born.record(300, 7, born.record_walk())
        size = exact.num_targets
        for s in range(300):
            totals = dict(zip(key[ptr[s]:ptr[s + 1]].tolist(), value[ptr[s]:ptr[s + 1]].tolist()))
            F = {t: v for t, v in totals.items() if t < size}
            chain = {t - size: v for t, v in totals.items() if t >= size}
            law = exact._law(F, chain)
            diff = [(int(v) - law.offset.get(t, 0)) % d for t, v in enumerate(x[s])]
            rows = [[row.get(t, 0) for t in range(size)] for row in law.basis]
            assert len(sv._row_reduce(rows + [diff], d, size)) == len(rows), (seed, s)
            turned += bool(chain)
        seen += 1
    assert seen > 5 and turned > 100, (seen, turned)


@pytest.mark.parametrize("d", (2, 3, 5))
def test_attempts(version, d):
    c = _noisy(d)
    law = _full_law(c)
    accept = sum(p for k, p in law.items() if k[0] == 0)
    program = compile_attempts(c, [0], decisions=True)
    det, obs, dec = program.compile_sampler(3).sample(6_000)
    assert dec.dtype == det.dtype == np.uint8 and dec.shape == (6_000, 4)
    assert _p_value(np.concatenate([det, obs, dec], axis=1).astype(np.int64), law) > 1e-6
    assert program.accept_lower_bound <= accept + 1e-12
    assert program.accept_lower_bound == compile_attempts(c, [0]).accept_lower_bound
    result = sample_until_accept(program, 1_000, seed=3, min_round="auto")
    total = int(result.attempts.sum())
    assert abs(1_000 / total - accept) < 5 * (accept * (1 - accept) / total) ** 0.5 + 1e-2
    one = sample_until_accept(program, 1, seed=3)
    assert int(np.flatnonzero(det[:, 0] == 0)[0]) + 1 == int(one.attempts[0])


def test_live_xtim_has_the_same_laws():
    """Random circuits with sure faults, and one with noise: xtim's shots and the exact law of the state engine."""
    from ._xtim import run_xtim
    circuits = [_noisy(2)]
    laws = [{}]
    for key, p in _full_law(circuits[0]).items():
        laws[0][key[:1] + key[2:]] = laws[0].get(key[:1] + key[2:], 0) + p      # xtim's port gives no observables
    for seed in range(250):
        c, records = _random(2, seed, 4)
        c = _declared(c, records)
        error = _refused(c)
        if error is not None and error.code == "QUBIT_ROTATED_DECISION":
            circuits.append(c)
            laws.append(_record_law(c, range(records), True))
    theirs = run_xtim("""
        import xtim.port as port
        out = []
        for text in _args['texts']:
            try:
                s = port.compile(text, port.Consume(dets=True, decisions=True))
            except Exception as e:
                assert 'law limitation' in str(e), e
                out.append(None)
                continue
            r = s.run(20000, seed=5)
            x = np.concatenate([np.asarray(a).astype(int).reshape(20000, -1) for a in (r.dets, r.decisions)], axis=1)
            keys, counts = np.unique(x, axis=0, return_counts=True)
            out.append([keys.tolist(), counts.tolist()])
        _out(out)
    """, texts=[to_stim(c) for c in circuits])
    # xtim refuses a fault between two T gates on one axis, sdim does not.
    assert sum(found is not None for found in theirs) > 20
    for c, law, found in zip(circuits, laws, theirs):
        ours = compile_segment(c, Consume(detectors=True, decisions=True)).run(20_000, seed=1)
        ours = np.concatenate([ours.detectors, ours.decisions], axis=1)
        for rows in (ours,) if found is None else (ours, np.repeat(np.array(found[0]), found[1], axis=0)):
            if len(law) > 1:
                assert _p_value(rows, law) > 1e-7
            else:
                assert (rows == next(iter(law))).all()


def test_a_shot_with_too_much_work_is_refused_by_its_name():
    c = Circuit(1, 65537)
    for name in ("H", "T", "H", "M"):
        c.add_gate(name, 0)
    c.add_gate("DECISION", index=0, rec=-1)
    assert _refused(c).code == "BORN_DECISION"
    c2 = Circuit(2, 65537)
    for name, *on in (("H", 0), ("H", 1), ("T", 0), ("T", 1), ("CNOT", 0, 1), ("T", 1), ("H", 0), ("H", 1), ("M", 0), ("M", 1)):
        c2.add_gate(name, *on)
    for k in (0, 1):
        c2.add_gate("DECISION", index=k, rec=k - 2)
    with pytest.raises(MagicCircuitError, match="STATE_TOO_LARGE"):
        compile_segment(c2, Consume(decisions=True))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.int64])
def test_whole_blocks_have_the_dtype_of_the_sampler(d, dtype, version):
    model = port_decisions(_noisy(d), True)
    assert type(model) is BornDecisions
    whole = model.compile_sampler(7, dtype).sample(256)
    parts = model.compile_sampler(7)
    parts = [parts.sample(shots) for shots in (100, 156)]
    for array, first, second in zip(whole, *parts):
        assert array.dtype == dtype
        assert np.array_equal(array, np.concatenate((first, second)))


def test_the_record_route_gives_the_lock_back_without_memory(version, monkeypatch):
    """`with lock:` leaves the lock held when it has no memory for its end, and all samplers of a model share it."""
    model = port_decisions(_noisy(3), True)
    walk = model.record_walk()
    want = model.record(300, 7, walk)
    model._sampler._lock = lock = _LockWithoutMemory()

    def failing(*args):
        raise MemoryError
    with monkeypatch.context() as patch:
        patch.setattr(_born_decisions, "_run", failing)
        with pytest.raises(MemoryError):
            model.record(300, 7, walk)
    assert _free(lock)
    assert all(map(np.array_equal, model.record(300, 7, walk), want))
    assert _free(lock)
