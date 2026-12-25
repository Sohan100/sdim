"""
IF-partitioned circuits and carried states of `sdim._magic_branches`: sections 24.7 and 24.8 of
sdim/tableau/MAGIC.md.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chisquare

from sdim import Circuit
from sdim import magic
from sdim._magic_branches import BranchedCircuit, _compose, bare_state_of, carried_model, \
    compile_partitioned_sampler, compile_sampler_from_carried_state, input_state_of, without_noise
from sdim._magic_decisions import decision_model
from sdim.magic import MagicCircuitError

from . import _statevector as sv
from .test_magic_decisions import _shot_in_law

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


def _seg(d, n, ops):
    c = Circuit(n, d)
    for op in ops:
        if op[0] == "N1":
            c.add_gate("N1", op[1], prob=op[2] if len(op) > 2 else 0.1)
        elif op[0] in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            c.add_gate(op[0], expr=op[1])
        else:
            c.add_gate(op[0], *op[1:])
    return c


def producer(d):
    """T|+> on qudit 0 with noise, a coin on qudit 1, and a Bell pair on qudits 2, 3."""
    return _seg(d, 4, [("H", 0), ("T", 0), ("N1", 0), ("H", 1), ("M", 1), ("H", 2), ("CNOT", 2, 3)])


def consumer(d):
    """Undoes the T gate on input 0, reads it in X, and checks the Bell pair on inputs 1, 2."""
    return _seg(d, 4, [("T_INV", 0), ("N1", 0), ("M_X", 0), ("DETECTOR", "rec[-1]"), ("CNOT_INV", 1, 2), ("N1", 2),
                       ("M", 2), ("DETECTOR", "rec[-1]"), ("H", 3), ("CZ", 3, 1), ("M_X", 3)])


def _raw_rows(comp, ports, decisions):
    from sdim._magic_decisions import _decision_expressions, _with_targets
    from sdim.magic import _analyze
    plain, exprs = _decision_expressions(comp, decisions)
    copy = _with_targets(plain, exprs)
    an, (noise, rp, rt, rv, _) = _analyze(copy, True, check=False, noise=True)
    return an, noise, rp, rt, rv


@pytest.mark.parametrize("d", SMALL)
def test_carried_state_law_matches_the_statevector(d):
    """Every frame on the port and every Pauli at every noise place, against the composite circuit."""
    state = input_state_of(producer(d), [0, 2, 3])
    model = carried_model(consumer(d), state, [0, 1, 2], decisions=["rec[-1]"])
    comp, ports = _compose(state, consumer(d), [0, 1, 2])
    where = {id(op): i for i, op in enumerate(comp.operations)}
    port_places = [(where[id(op)], op.qudit_index) for op in ports]
    noise_places = [(i, op.qudit_index) for i, op in enumerate(comp.operations)
                    if op.name == "N1" and op.params.get("prob")]
    an, noise, rp, rt, rv = _raw_rows(comp, ports, ["rec[-1]"])
    probe_instr = noise.instruction[noise.probe_gate].tolist()
    n_t = model.num_targets
    rng = np.random.default_rng(d)
    frames = [[0] * 6] + [[int(v) for v in rng.integers(d, size=6)] for _ in range(6 if d < 7 else 3)]
    for frame in frames:
        for place in [None] + noise_places[::2 if d == 7 else 1]:
            for x, z in ([(0, 0)] if place is None else [(1, 0), (0, 1), (d - 1, 2)]):
                F, chain = {}, {}
                faults = []
                if place is not None:
                    faults.append(sv.Fault(place[0], place[1], x, z))
                    for kind, coef in ((0, x), (1, z)):
                        r = next(i for i, ins in enumerate(probe_instr)
                                 if ins == place[0] and noise.probe_kind[i] == kind)
                        for e in range(rp[r], rp[r + 1]):
                            t, v = int(rt[e]), int(rv[e])
                            if t < n_t:
                                F[t] = (F.get(t, 0) + coef * v) % d
                            else:
                                chain[t - n_t] = (chain.get(t - n_t, 0) + coef * v) % d
                for p, (pos, q) in enumerate(port_places):
                    n_ports = len(port_places)
                    if frame[p] or frame[n_ports + p]:
                        faults.append(sv.Fault(pos, q, frame[p], frame[n_ports + p]))
                from sdim.magic import _add_row
                for v, (f, ch) in zip(frame, model.port_rows):
                    _add_row(F, f, v, d)
                    _add_row(chain, ch, v, d)
                law = model._law(F, chain)
                truth = _joint(comp, d, faults, model.num_detectors, model.expressions)
                ok, off, bas = sv.flat_on_coset(truth, d)
                assert ok
                n = n_t
                mine = sv._row_reduce([[row.get(j, 0) for j in range(n)] for row in law.basis], d, n)
                assert sorted(map(tuple, mine)) == sorted(bas)
                point = [law.offset.get(j, 0) for j in range(n)]
                diff = [(a - b) % d for a, b in zip(point, off)]
                assert len(sv._row_reduce([list(b) for b in bas] + [diff], d, n)) == len(bas)


def _joint(c, d, faults, n_det, exprs):
    rl = sv.record_law(c, faults, with_noise=False)
    ref = sv.reference_record(c)
    dets, obs = sv.detectors(c)
    fns = [eval("lambda rec: (" + e + ")", {}) for e in exprs]
    out = np.zeros((d,) * (len(dets) + len(obs) + len(fns)))
    for rec, p in rl.items():
        shift = [(v - r) % d for v, r in zip(rec, ref)]
        out[tuple([f(shift) for f in dets + obs] + [int(f(rec)) % d for f in fns])] += p
    return out


@pytest.mark.parametrize("d", (3,) + LARGE)
def test_frames_in_the_sampler_follow_the_law(d):
    """A frame that makes a detector a plain shift gives that shift in every shot."""
    state = input_state_of(producer(d), [0, 2, 3])
    model = carried_model(consumer(d), state, [0, 1, 2])
    s = compile_sampler_from_carried_state(_seg(d, 4, [("T_INV", 0), ("M_X", 0), ("DETECTOR", "rec[-1]"),
                                                       ("CNOT_INV", 1, 2), ("M", 2), ("DETECTOR", "rec[-1]")]),
                                           state, [0, 1, 2], seed=3)
    frame = np.zeros((50, 6), dtype=np.int64)
    frame[:, 3] = 1            # Z on port 0 (xtim's layout: X of ports 0, 1, 2, then Z): shifts the X readout
    frame[::2, 2] = 2          # X^2 on port 2 (qudit 3 of the producer): shifts the parity check
    det, _, _ = s.sample(50, input_frame=frame)
    law0 = model.law(frame=frame[0].tolist())
    assert law0.basis == [] or all(0 not in row for row in law0.basis)
    assert (det[:, 0] == det[0, 0]).all() and det[0, 0] != 0
    assert (det[::2, 1] != 0).all() and (det[1::2, 1] == 0).all()


@pytest.mark.parametrize("d", (2,) + SMALL + LARGE)
def test_carried_ccz_and_tpp_frame(d):
    """CCZ with controls |1,1> cancels Z_INV, TPP_INV cancels T, leaving just the port's Z frame."""
    state = input_state_of(_seg(d, 1, [("H", -1), ("T", -1)]), [0])
    c = _seg(d, 4, [("X", [0, 1]), ("CCZ", [0, 1, -1]), ("Z_INV", 3), ("TPP_INV", "Z3"),
                    ("M_X", -1), ("DETECTOR", "rec[-1]")])
    model = carried_model(c, state, [3])
    frames = np.array([[0, 0], [0, 1], [0, d - 1]])
    for frame in frames:
        law = model.law(frame=frame)
        assert not law.basis and law.offset.get(0, 0) == frame[1]
    sampler = compile_sampler_from_carried_state(c, state, [3], seed=11)
    det, _, _ = sampler.sample(len(frames), input_frame=frames)
    assert np.array_equal(det[:, 0], frames[:, 1])


@pytest.mark.parametrize("d,product,renamed", [
    (2, "Y3*!Z0*X1", "!Y1*Z2*X0"),
    (5, [(3, -1, 2), (0, 2, 2), (1, 0, -2)], "X1^4*Z1^2*Y2^2*Z0^3"),
])
def test_carried_product_operands(d, product, renamed):
    """Ports 3, 1 go to 1, 0; the fresh qudits 0, 2 go to 2, 3. Keep factor and register order."""
    p = Circuit(2, d)
    p.add_gate("OUTPUT_QUBITS", name="old", qudits=[1, 0])
    c = Circuit(4, d)
    gates = ("TPP", "TPP_INV", "SPP", "SPP_INV")
    for gate in gates:
        c.add_gate(gate, pauli=product)
    c.add_gate("CCZ", [2, -1, 1])
    c.add_gate("CNOT", -2, -1)
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[-1, 2, 0])
    before = [dict(op.params) for op in c.operations]
    comp, ports = _compose(input_state_of(p, [1, 0]), c, [3, 1])
    assert [op.params for op in c.operations] == before
    assert [op.qudit_index for op in ports] == [1, 0]
    ops = comp.operations[len(ports):]
    assert [(op.name, op.params["pauli"]) for op in ops[:4]] == [(gate, renamed) for gate in gates]
    assert ops[4].params["qudits"] == (3, 1, 0)
    assert (ops[5].qudit_index, ops[5].target_index) == (3, 1)
    assert ops[6].params == {"name": "out", "qudits": (1, 3, 2)}


def test_carried_ports_count_parameter_gates_but_not_annotations():
    p = _seg(5, 4, [("M", 1), ("M_X", 2), ("CCZ", [0, 1, 3]), ("SPP_INV", "X2*Z0"), ("M", -1), ("N1", 3)])
    p.add_gate("OUTPUT_QUBITS", name="old", qudits=[3])
    assert bare_state_of(p).output_qudits == [0, 1, 2]
    with pytest.raises(ValueError, match=r"output qudits \[3\].*RF_OUTPUT_MEASURED"):
        input_state_of(p, [3])
    state = input_state_of(p, [1, 2])
    c = _seg(5, 4, [("CCZ", [0, 1, 3]), ("TPP", "Z0*Z2"), ("RESET", [1, -2])])
    _compose(state, c, [1, 2])
    reset_first = Circuit(4, 5)
    reset_first.add_gate("OUTPUT_QUBITS", name="out", qudits=[2])
    reset_first.add_gate("N2", 1, 2)
    reset_first.add_gate("RESET", -2)
    # A reset before any other use throws the carried state away, which is no reason to refuse the circuit.
    assert [op.name for op in _compose(state, reset_first, [1, 2])[0].operations[-2:]] == ["N2", "RESET"]


def test_bare_state_and_refusals():
    d = 5
    st = bare_state_of(producer(d))
    assert st.output_qudits == [0, 2, 3]
    with pytest.raises(ValueError):
        input_state_of(producer(d), [1])            # qudit 1 is measured last
    with pytest.raises(ValueError):
        input_state_of(producer(d), [0, 0])


def branched(d):
    b = BranchedCircuit(2, d, 2)
    b.add(_seg(d, 2, [("H", 0), ("T", 0), ("H", 1)]))
    b.add_if(0, _seg(d, 2, [("Z", 0)]))
    b.add_if(1, _seg(d, 2, [("M_X", 1), ("DETECTOR", "rec[-1]")]), value=2)
    b.add(_seg(d, 2, [("T_INV", 0), ("N1", 0, 0.2), ("M_X", 0), ("DETECTOR", "rec[-1]")]))
    return b


@pytest.mark.parametrize("d", (3, 5))
def test_partitioned_sampler(d):
    b = branched(d)
    assert b.driving_inputs == [0, 1] and b.num_detectors == 2
    ps = compile_partitioned_sampler(b, seed=7)
    inputs = np.array([[0, 0], [1, 2], [0, 2], [1, 0], [0, 0]] * 40)
    det, obs, dec, live = ps.sample(inputs)
    assert live[:, 1].all()
    assert (live[:, 0] == (inputs[:, 1] == 2)).all()
    assert (det[~live] == 0).all()
    # Each pattern's law is the law of its resolved circuit.
    for pattern in ([0, 0], [1, 2]):
        model = ps.model_for_pattern(pattern)
        assert model.law() == decision_model(b.resolve(pattern)).law()
    # A call whose shots share one pattern gives the rows of that pattern's sampler.
    one = compile_partitioned_sampler(b, seed=7).sample(np.array([[1, 2]] * 30))
    alone = compile_partitioned_sampler(b, seed=7).sampler_for_pattern([1, 2]).sample(30)
    assert np.array_equal(one[0], alone[0])


@pytest.mark.parametrize("d", LARGE)
def test_partitioned_law_at_large_q(d):
    b = branched(d)
    ps = compile_partitioned_sampler(b, seed=1)
    for pattern in ([0, 0], [1, 2], [2, 2]):
        assert ps.model_for_pattern(pattern).law() == decision_model(b.resolve(pattern)).law()


def test_notes_of_the_review():
    """Noise gates are not a use of a qudit, and partitioned decisions must count back."""
    d = 5
    p = _seg(d, 2, [("H", 0), ("M", 1), ("N1", 1)])
    with pytest.raises(ValueError, match="measured"):
        input_state_of(p, [1])
    state = input_state_of(_seg(d, 1, [("H", 0)]), [0])
    consumer_ = _seg(d, 1, [("N1", 0), ("RESET", 0), ("M", 0)])
    thrown = carried_model(consumer_, state, [0], decisions=[-1])
    assert thrown.classes == ["deterministic"] and thrown.law().offset.get(0, 0) == 0
    with pytest.raises(ValueError, match="count back"):
        compile_partitioned_sampler(branched(d), decisions=[0])
    compile_partitioned_sampler(branched(d), decisions=[-1])


def test_fired_rows_of_a_carried_state_include_the_frame():
    """With return_fired, a frame shows as rows past the fault table, and each shot lies in its law."""
    from .test_magic_decisions import _shot_in_law
    d = 3
    state = input_state_of(producer(d), [0, 2, 3])
    model = carried_model(consumer(d), state, [0, 1, 2])
    s = model.compile_sampler(seed=2)
    rng = np.random.default_rng(0)
    frame = rng.integers(d, size=(200, 6))
    det, obs, dec, hyp = s.sample(200, input_frame=frame, return_fired=True)
    assert (hyp.row >= model.model.num_rows).any()
    values = np.concatenate([det, obs, dec], axis=1)
    for shot in range(200):
        assert _shot_in_law(model, hyp, shot, values[shot])


# ------------------------------------------------------------- the sampler and the law, random circuits
def _random_carried(d, seed):
    """A random producer and consumer on one or two ports, with T gates on both sides and noise in the consumer."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 3))

    def ops(count, noise):
        out = []
        for _ in range(count):
            k = str(rng.choice(["T", "T_INV", "H", "H_INV", "P", "P_INV", "CNOT", "CZ", "CS"],
                               p=[.24, .16, .16, .08, .08, .08, .08, .08, .04]))
            if k in ("CNOT", "CZ", "CS"):
                if n == 2:
                    out.append((k, *(int(q) for q in rng.permutation(2))))
            else:
                out.append((k, int(rng.integers(n))))
            if noise and rng.random() < 0.35:
                out.append(("N1", int(rng.integers(n)), 0.3))
        return out

    made = ops(int(rng.integers(0, 4)), False)
    first = _seg(d, n, [("H", q) for q in range(n)] + made)
    second = [("N1", 0, 0.3)] + ops(int(rng.integers(1, 5)), True)
    if rng.random() < 0.3:
        # Undo the producer first, so that its T gates may merge with those of the consumer across the port.
        inverse = {"T": "T_INV", "H": "H_INV", "P": "P_INV", "CNOT": "CNOT_INV", "CZ": "CZ_INV", "CS": "CS_INV"}
        inverse.update({v: k for k, v in inverse.items()})
        second = ([(inverse[op[0]], *op[1:]) for op in reversed(made)] + [("H_INV", q) for q in range(n)]
                  + ops(int(rng.integers(1, 5)), True))
    for q in range(n):
        second += [(str(rng.choice(["M", "M_X"])), q), ("DETECTOR", "rec[-1]")]
    return first, _seg(d, n, second), list(range(n))


def _coset(law, d, n):
    points = {tuple(law.offset.get(j, 0) for j in range(n))}
    for row in law.basis:
        points = {tuple((v + a * row.get(j, 0)) % d for j, v in enumerate(p)) for p in points for a in range(d)}
    return points


def _refused_as_noise(comp, gates, frame):
    """Whether `sdim.magic` refuses the composite circuit with the frame as a noise gate at the ports."""
    n = len(gates)
    pauli = tuple(v for p in range(n) for v in (frame[p], frame[n + p]))
    c = Circuit(comp.num_qudits, comp.dimension)
    for op in comp.operations:
        if op is gates[0]:
            c.add_gate("N1" if n == 1 else "N2", *(g.qudit_index for g in gates), pauli_probs={pauli: 0.1})
        elif not any(op is g for g in gates):
            c.operations.append(op)
    try:
        magic._analyze(c, True, check=False, noise=True)
    except MagicCircuitError as e:
        assert e.code == "FAULT_BETWEEN_MERGED_GATES"
        return True
    return False


def _follows(rows, truth):
    """Whether rows are a sample of the table `truth`, by a chi-squared test."""
    counts = np.zeros(truth.shape)
    np.add.at(counts, tuple(np.asarray(rows).T), 1)
    live = truth > 1e-12
    assert not counts[~live].any()
    if live.sum() > 1:
        assert chisquare(counts[live], truth[live] / truth[live].sum() * len(rows)).pvalue > 1e-7


@pytest.mark.parametrize("d", (2, 3, 5))
def test_random_carried_states_match_the_statevector(d):
    """
    Every accepted circuit and frame: the law of the frame is that of the Pauli at the port in the composite
    circuit, and the sampler draws every point of it. A model refuses a frame exactly when it does not commute with
    gates that must merge across the port: when the same Pauli as a noise gate at the port is refused. The sampler draws
    these frames too.
    """
    accepted = refused = rotated = served = 0
    for seed in range({2: 900, 3: 900, 5: 700}[d]):
        first, second, ports = _random_carried(d, seed)
        state = input_state_of(first, ports)
        try:
            model = carried_model(second, state, ports)
        except MagicCircuitError:
            continue
        # The same consumer without noise, so that a shot is a draw of the law of its frame.
        quiet = without_noise(second)
        still = carried_model(quiet, state, ports)
        sampler = still.compile_sampler(seed=seed)
        comp, gates = _compose(state, quiet, ports)
        where = {id(op): i for i, op in enumerate(comp.operations)}
        n, n_t = len(ports), model.num_targets
        rng = np.random.default_rng(seed)
        frames = [[0] * (2 * n)] + rng.integers(d, size=(3, 2 * n)).tolist()
        if still._frame_checks:
            every = [list(f) for f in np.ndindex(*(d,) * (2 * n))]
            frames = every if len(every) <= 81 else frames + [every[i] for i in rng.permutation(len(every))[:40]]
            frames += [[int(c == k) for c in range(2 * n)] for k in range(2 * n)]
        for frame in frames:
            faults = [sv.Fault(where[id(op)], op.qudit_index, frame[p], frame[n + p])
                      for p, op in enumerate(gates) if frame[p] or frame[n + p]]
            try:
                law = still.law(frame=frame)
            except MagicCircuitError as e:
                assert e.code == "FAULT_BETWEEN_MERGED_GATES" and any(frame)
                # The model refuses the frame, and the sampler draws its shots all the same.
                truth = _joint(comp, d, faults, still.num_detectors, still.expressions)
                det, _, _ = sampler.sample(1500, input_frame=np.array([frame] * 1500))
                _follows(det, truth)
                assert _refused_as_noise(comp, gates, frame), (seed, frame)
                refused += 1
                continue
            served += bool(still._frame_checks) and any(frame)
            truth = _joint(comp, d, faults, still.num_detectors, still.expressions)
            points = _coset(law, d, n_t)
            assert points == {tuple(int(v) for v in x) for x in np.argwhere(truth > 1e-9)}, (seed, frame)
            assert np.allclose(truth[truth > 1e-9], 1 / len(points))
            det, _, _ = sampler.sample(60 * len(points), input_frame=np.array([frame] * (60 * len(points))))
            values, counts = np.unique(det, axis=0, return_counts=True)
            assert {tuple(v) for v in values.tolist()} == points, (seed, frame)
            assert counts.min() > 20
            accepted += 1
            rotated += len(points) > 1
        # With noise: each shot lies in the law of the rows that fired and its frame.
        frames = rng.integers(d, size=(40, 2 * n))
        noisy = model.compile_sampler(seed=seed)
        try:
            det, _, _, hyp = noisy.sample(40, input_frame=frames, return_fired=True)
        except MagicCircuitError:
            det, _, _, hyp = noisy.sample(40, return_fired=True)
        for shot in range(40):
            assert _shot_in_law(model, hyp, shot, det[shot]), (seed, shot)
    assert accepted > 150 and rotated > 10 and refused > 5 and served > 5


def test_two_t_gates_in_a_consumer_at_q2():
    """T T = P on a carried state: an X between the state and the gates flips the detector (Theorem 19.1, W = 2)."""
    state = input_state_of(_seg(2, 1, [("H", 0), ("P_INV", 0)]), [0])
    c = Circuit(1, 2)
    c.add_gate("N1", 0, pauli_probs={"X": 0.3})
    for name in ("T", "T", "H", "M"):
        c.add_gate(name, 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    det, _, _ = compile_sampler_from_carried_state(c, state, [0], seed=1).sample(20000)
    assert abs(det.mean() - 0.3) < 0.02
    quiet = compile_sampler_from_carried_state(without_noise(c), state, [0], seed=1)
    frame = np.array([[1, 0]] * 50 + [[0, 0]] * 50)
    assert quiet.sample(100, input_frame=frame)[0][:, 0].tolist() == [1] * 50 + [0] * 50


@pytest.mark.parametrize("d", (2,) + SMALL + LARGE)
def test_models_refuse_only_frames_that_do_not_commute_with_the_merge(d):
    """Only port 0 has a merge across it, about Z: every frame on port 1 and Z on port 0 are served."""
    state = input_state_of(_seg(d, 2, [("H", 0), ("T", 0), ("H", 1)]), [0, 1])
    c = _seg(d, 2, [("T_INV", 0), ("H_INV", 0), ("T", 0), ("M", 0), ("H_INV", 1), ("M", 1), ("DETECTOR", "rec[-2]"),
                    ("DETECTOR", "rec[-1]")])
    model = carried_model(c, state, [0, 1])
    sampler = model.compile_sampler(seed=1)
    # H_INV, with H |j> = sum_k w^(jk) |k>, takes Z^a to X^-a and X^a to Z^a. Both ports are read in the X basis.
    for frame, shift in (([0, 1, 0, 0], (0, 0)), ([0, 0, 1, 0], (1, 0)), ([0, 0, 0, 1], (0, 1)),
                         ([0, d - 1, 1, 1], (1, 1)), ([d, 2, 2, 0], (2, 0))):
        law = model.law(frame=frame)
        got = [law.offset.get(j, 0) for j in range(2)]
        assert not law.basis and [v in (s % d, -s % d) for v, s in zip(got, shift)] == [True, True], (frame, got)
        assert (sampler.sample(4, input_frame=np.array([frame] * 4))[0] == got).all()
    for frame in ([1, 0, 0, 0], [1, 1, 0, 1], [d - 1, 0, 3, 0]):
        with pytest.raises(MagicCircuitError, match="input frame") as info:
            model.law(frame=frame)
        assert info.value.code == "FAULT_BETWEEN_MERGED_GATES"
        rows = np.array([[0, 1, 0, 0], frame, [0, 0, 0, 0]])
        if d > 65537:
            # One row that needs too large a state refuses the call, and the rows that commute do not hide it.
            with pytest.raises(MagicCircuitError, match=f"1 .*qudits of dimension {d}") as info:
                sampler.sample(3, input_frame=rows)
            assert info.value.code == "STATE_TOO_LARGE" and info.value.__cause__.code == "FAULT_BETWEEN_MERGED_GATES"
        elif d <= 7:                                # a shot at q = 65537 takes half a minute
            shifts = sampler.sample(3, input_frame=rows)[0]
            # Qudit 1 is read in the X basis, as above.
            assert not shifts[[0, 2]].any() and shifts[1, 1] in (frame[3] % d, -frame[3] % d)


def test_a_decision_is_not_refused_for_an_axis_that_only_the_port_keeps():
    """
    The T before the port and the T after it give an S, so the record is a coin that reads no axis. Kept
    apart by the port, they left an axis under the record, and q = 2 refused the decision. The merged
    model does not serve an X at the port. Another model with the gates apart does, and the record is
    a coin there too.
    """
    state = input_state_of(_seg(2, 1, [("T", 0)]), [0])
    c = _seg(2, 1, [("T", 0), ("H_INV", 0), ("T", 0), ("T", 0), ("M", 0)])
    model = carried_model(c, state, [0], decisions=["rec[-1]"])
    values = model.compile_sampler(seed=3).sample(4000)[2]
    assert 0.45 < values.mean() < 0.55
    assert model.law(frame=[0, 1]).basis == model.law().basis
    assert model._ties is None
    for frame in ([1, 0], [1, 1]):
        other = model.for_frame(frame)
        assert other is not model and other._ties is not None
        assert [dict(row) for row in model.law(frame=frame).basis] == [{0: 1}]
        comp, gates = _compose(state, c, [0])
        at = [i for i, op in enumerate(comp.operations) if op is gates[0]][0]
        truth = _joint(comp, 2, [sv.Fault(at, 0, *frame)], 0, model.expressions)
        assert np.allclose(truth, 0.5)


# A producer and a consumer on two ports whose decisions need one of the merges of the CS gate and its inverse. The
# first model does all three of them. The 12 frames that it does not serve need another choice of merges, or the
# ties of section 24.9 of MAGIC.md, with a decision that is a coin on a T axis.
_CHOICES = {
    "T and T_INV": ([("CS", 0, 1)], [("CS_INV", 0, 1), ("H_INV", 0), ("H_INV", 1), ("T_INV", 0), ("T", 0), ("H", 0),
                                      ("M", 0), ("M", 1)]),
    "two pairs": ([("CS", 1, 0), ("P", 1)], [("P_INV", 1), ("CS_INV", 1, 0), ("H_INV", 0), ("H_INV", 1), ("T", 0),
                                              ("T", 1), ("T_INV", 0), ("T_INV", 1), ("M", 0), ("M_X", 1)]),
    "T twice": ([("CS", 0, 1)], [("CS_INV", 0, 1), ("H_INV", 0), ("H_INV", 1), ("T", 0), ("T", 0), ("M", 0),
                                  ("M_X", 1)]),
    "CNOT": ([("CS", 0, 1)], [("CS_INV", 0, 1), ("H_INV", 0), ("H_INV", 1), ("CNOT", 1, 0), ("T", 1), ("T", 1),
                               ("M_X", 0), ("M", 1)]),
}


def _choice(name, noise=()):
    first, second = _CHOICES[name]
    state = input_state_of(_seg(2, 2, [("H", 0), ("H", 1)] + first), [0, 1])
    return state, _seg(2, 2, second[:-2] + list(noise) + second[-2:])


@pytest.mark.parametrize("name", _CHOICES)
def test_a_frame_is_served_when_some_choice_of_merges_serves_it(name):
    """
    Each frame is refused exactly when the circuit with the frame as a noise gate at the ports is, and the
    law and the shots of the others are those of the state vector.
    """
    state, c = _choice(name)
    model = carried_model(c, state, [0, 1], decisions=[-2, -1])
    sampler = model.compile_sampler(seed=5)
    comp, gates = _compose(state, c, [0, 1])
    where = {id(op): i for i, op in enumerate(comp.operations)}
    served = 0
    for frame in np.ndindex(2, 2, 2, 2):
        noisy = Circuit(comp.num_qudits, 2)
        for op in comp.operations:
            if op is gates[0] and any(frame):
                pauli = (frame[0], frame[2], frame[1], frame[3])
                noisy.add_gate("N2", *(g.qudit_index for g in gates), pauli_probs={pauli: 0.1})
            elif not any(op is g for g in gates):
                noisy.operations.append(op)
        try:
            decision_model(noisy, [-2, -1])
        except MagicCircuitError:
            for refused in (lambda: model.law(frame=frame), lambda: model.for_frame(frame),
                            lambda: sampler.sample(2, input_frame=np.array([frame] * 2))):
                with pytest.raises(MagicCircuitError, match="Frames that commute with it") as info:
                    refused()
                assert info.value.code == "FAULT_BETWEEN_MERGED_GATES"
            continue
        served += model.for_frame(frame) is not model
        faults = [sv.Fault(where[id(op)], op.qudit_index, frame[p], frame[2 + p])
                  for p, op in enumerate(gates) if frame[p] or frame[2 + p]]
        truth = _joint(comp, 2, faults, 0, model.expressions)
        points = _coset(model.law(frame=frame), 2, 2)
        assert points == {tuple(int(v) for v in x) for x in np.argwhere(truth > 1e-9)}, frame
        assert np.allclose(truth[truth > 1e-9], 1 / len(points))
        dec = sampler.sample(400, input_frame=np.array([frame] * 400))[2]
        values, counts = np.unique(dec, axis=0, return_counts=True)
        assert {tuple(v) for v in values.tolist()} == points, frame
        assert abs(counts - 400 / len(points)).max() < 60
    assert served == 12


def _choice_frames(model, shots, seed):
    good = []
    for frame in np.ndindex(*(2,) * len(model.port_rows)):
        try:
            model.for_frame(frame)
        except MagicCircuitError:
            continue
        good.append(frame)
    return np.array(good)[np.random.default_rng(seed).integers(len(good), size=shots)]


def test_the_rows_of_frames_with_other_merges():
    """
    The rows of a seed do not depend on how the shots are split, nor on the calls made on the model, and a shot that some
    model serves has the row that it has when no shot of the call has a frame that no model serves.
    """
    first, second = _CHOICES["CNOT"]
    # A third port with a merge that no frame with an X there passes: the axes of qudit 2 do not commute without it.
    state = input_state_of(_seg(2, 3, [("H", 0), ("H", 1), ("H", 2), ("T", 2)] + first), [0, 1, 2])
    c = _seg(2, 3, [("T_INV", 2), ("H_INV", 2), ("T", 2), ("M", 2)] + second[:-2]
             + [("N1", 0, 0.2), ("N1", 1, 0.2)] + second[-2:])
    ports = [0, 1, 2]
    model = carried_model(c, state, ports, decisions=[-2, -1])
    frames = _choice_frames(carried_model(c, state, ports, decisions=[-2, -1]), 500, 1)
    want = model.compile_sampler(seed=7).sample(500, input_frame=frames)[2]
    own = np.array([model.for_frame(f) is model for f in frames.tolist()])
    assert 50 < own.sum() < 450
    cuts = ((0, 1), (1, 40), (40, 41), (41, 500))
    split = model.compile_sampler(seed=7)
    parts = [split.sample(b - a, input_frame=frames[a:b])[2] for a, b in cuts]
    np.testing.assert_array_equal(np.concatenate(parts), want)
    # Every third shot gets a frame that no model serves, the first shot too. Only these rows change.
    lost = np.arange(500) % 3 == 0
    mixed = frames.copy()
    mixed[lost] = np.random.default_rng(2).integers(2, size=(lost.sum(), 6)) | [0, 0, 1, 0, 0, 0]
    without = model.compile_sampler(seed=7).sample(500, input_frame=np.where(lost[:, None], 0, mixed))
    whole = model.compile_sampler(seed=7).sample(500, input_frame=mixed)
    split = model.compile_sampler(seed=7)
    parts = [split.sample(b - a, input_frame=mixed[a:b]) for a, b in cuts]
    for i in range(3):
        np.testing.assert_array_equal(whole[i][~lost], without[i][~lost])
        np.testing.assert_array_equal(np.concatenate([part[i] for part in parts]), whole[i])
    assert (whole[2][lost] != without[2][lost]).any()
    plain = model.compile_sampler(seed=7).sample(500, input_frame=np.where(own[:, None], frames, 0))[2]
    np.testing.assert_array_equal(plain[own], want[own])


def test_faults_of_a_frame_with_other_merges():
    """The faults of a model are its own, so a call that names or returns them points to `for_frame`."""
    state, c = _choice("CNOT", [("N1", 0, 0.2), ("N1", 1, 0.2)])
    model = carried_model(c, state, [0, 1], decisions=[-2, -1])
    frame = next(f for f in _choice_frames(model, 100, 2).tolist() if model.for_frame(f) is not model)
    rows = np.array([frame] * 60)
    sampler = model.compile_sampler(seed=3)
    for refused in (lambda: sampler.sample(60, input_frame=rows, return_fired=True),
                    lambda: sampler.sample(60, input_frame=rows, return_coins=True),
                    lambda: model.law([(0, [1])], frame=frame)):
        with pytest.raises(MagicCircuitError, match=r"for_frame\(frame\)"):
            refused()
    assert model.law((), frame=frame) == model.for_frame(frame).law(frame=frame)
    # The refused calls drew nothing, and the model of the frame gives its faults.
    np.testing.assert_array_equal(sampler.sample(60, input_frame=rows)[2],
                                  model.compile_sampler(seed=3).sample(60, input_frame=rows)[2])
    other = model.for_frame(frame)
    *_, dec, hyp = other.compile_sampler(seed=4).sample(60, input_frame=rows, return_fired=True)
    assert len(hyp.row) > 60 + sum(frame)  # the rows of the frame in every shot, and faults
    for shot in range(60):
        assert _shot_in_law(other, hyp, shot, dec[shot])


def test_a_copy_of_a_model_serves_the_same_frames():
    import copy
    import pickle
    state, c = _choice("two pairs")
    model = carried_model(c, state, [0, 1], decisions=[-2, -1])
    for twin in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        served = 0
        for frame in np.ndindex(2, 2, 2, 2):
            try:
                other = model.for_frame(frame)
            except MagicCircuitError:
                with pytest.raises(MagicCircuitError):
                    twin.for_frame(frame)
                continue
            assert twin.law(frame=frame) == model.law(frame=frame)
            served += other is not model
        assert served == 12


@pytest.mark.parametrize("kind", (tuple, iter, np.array))
def test_decisions_may_be_any_iterable(kind):
    """
    The second try of a refused decision, and every pattern after the first, read an iterator that was
    empty by then, and the samples had no decisions.
    """
    state = input_state_of(_seg(2, 1, [("T", 0)]), [0])
    c = _seg(2, 1, [("T", 0), ("H_INV", 0), ("T", 0), ("T", 0), ("M", 0)])
    want = carried_model(c, state, [0], decisions=[-1])
    model = carried_model(c, state, [0], decisions=kind([-1]))
    assert model.expressions == want.expressions == ["rec[0]"]
    samples = [m.compile_sampler(seed=3).sample(500)[2] for m in (want, model)]
    assert samples[0].shape == (500, 1) and np.array_equal(*samples)

    b = BranchedCircuit(1, 3, 1)
    b.add_if(0, _seg(3, 1, [("X", 0)]))
    b.add(_seg(3, 1, [("M", 0)]))
    inputs = np.arange(6)[:, None] % 3
    rows = [compile_partitioned_sampler(b, decisions=d, seed=1).sample(inputs)[2] for d in ([-1], kind([-1]))]
    assert rows[0].shape == (6, 1) and np.array_equal(*rows)
    assert compile_partitioned_sampler(b, decisions=[-1]).model_for_pattern(kind([1])).num_decisions == 1


def test_a_refused_decision_merges_only_the_gates_it_reads():
    """The T and T_INV on qudit 1 could merge across port 1, but the decision reads qudit 0 only."""
    state = input_state_of(_seg(2, 2, [("T", 0), ("T", 1)]), [0, 1])
    c = _seg(2, 2, [("T", 0), ("H_INV", 0), ("T", 0), ("T", 0), ("M", 0), ("T_INV", 1), ("M", 1),
                    ("DETECTOR", "rec[-1]")])
    model = carried_model(c, state, [0, 1], decisions=["rec[-2]"])
    detectors, _, decisions = model.compile_sampler(seed=5).sample(2000, input_frame=np.array([[0, 1, 0, 0]] * 2000))
    assert (detectors == 1).all() and 0.4 < decisions.mean() < 0.6
    # An X on port 0 does not pass the merged pair there. The model that serves it keeps the pair apart.
    assert model.for_frame([1, 0, 0, 0]) is not model and model.for_frame([0, 1, 0, 0]) is model
    assert [dict(row) for row in model.law(frame=[1, 0, 0, 0]).basis] == [{1: 1}]


@pytest.mark.parametrize("d", (2, 3))
def test_carried_decisions_are_accepted_when_the_composite_is(d):
    """The composite without ports decides which decisions are accepted, and every law is the statevector's."""
    served = accepted = 0
    for seed in range(400):
        first, second, ports = _random_carried(d, seed)
        records = sum(op.name in ("M", "M_X") for op in second.operations)
        second.operations[:] = [op for op in second.operations if op.name != "DETECTOR"]
        decisions = [f"rec[{-1 - j}]" for j in range(min(records, 2))]
        state = input_state_of(first, ports)
        comp, gates = _compose(state, second, ports)
        try:
            model = carried_model(second, state, ports, decisions=decisions)
        except MagicCircuitError:
            with pytest.raises(MagicCircuitError):
                decision_model(comp, decisions)
            continue
        accepted += 1
        where = {id(op): i for i, op in enumerate(comp.operations)}
        n = len(ports)
        for frame in ([0] * (2 * n), np.random.default_rng(seed).integers(d, size=2 * n).tolist()):
            try:
                law = model.law(frame=frame)
            except MagicCircuitError as error:
                assert any(frame) and error.code == "FAULT_BETWEEN_MERGED_GATES"
                continue
            faults = [sv.Fault(where[id(op)], op.qudit_index, frame[p], frame[n + p]) for p, op in enumerate(gates)
                      if frame[p] or frame[n + p]]
            table = _joint(comp, d, faults, model.num_detectors, model.expressions)
            assert _coset(law, d, model.num_targets) == {tuple(x) for x in np.argwhere(table > 1e-9).tolist()}
            served += 1
    assert accepted > 100 and served > accepted


@pytest.mark.parametrize("d", (2,) + SMALL + LARGE)
def test_gates_merge_across_a_port_only_where_they_must(d):
    """
    T and T_INV cancel across both ports, but only the pair on port 0 has an axis that fails to commute with
    another one. The pair on port 1 stays, so an X on port 1 is served: it gives a random detector.
    """
    state = input_state_of(_seg(d, 2, [("H", 0), ("T", 0), ("H", 1), ("T", 1)]), [0, 1])
    c = _seg(d, 2, [("T_INV", 0), ("H_INV", 0), ("T", 0), ("M", 0), ("T_INV", 1), ("H_INV", 1), ("M", 1),
                    ("DETECTOR", "rec[-2]"), ("DETECTOR", "rec[-1]")])
    model = carried_model(c, state, [0, 1])
    sampler = model.compile_sampler(seed=1)
    assert len(model.law(frame=[0, 1, 0, 0]).basis) == 1 and not model.law().basis
    det, _, _ = sampler.sample(200, input_frame=np.array([[0, 1, 0, 0]] * 200))
    assert not det[:, 0].any() and len(np.unique(det[:, 1])) > 1
    assert not model.law(frame=[0, 0, 1, 1]).basis
    with pytest.raises(MagicCircuitError, match="input frame"):
        model.law(frame=[1, 0, 0, 0])


@pytest.mark.parametrize("d", (2,) + SMALL + LARGE)
def test_a_frame_between_merged_gates(d):
    """The axes commute only once T and T_INV merge across the port: a model without a frame, a state vector with one."""
    state = input_state_of(_seg(d, 1, [("H", 0), ("T", 0)]), [0])
    c = _seg(d, 1, [("T_INV", 0), ("H_INV", 0), ("T", 0), ("M", 0), ("DETECTOR", "rec[-1]")])
    model = carried_model(c, state, [0])
    sampler = model.compile_sampler(seed=1)
    assert not sampler.sample(50)[0].any() and not sampler.sample(5, input_frame=np.zeros((5, 2), dtype=int))[0].any()
    assert model.law(frame=[0, d]).offset == {}
    with pytest.raises(MagicCircuitError, match="input port") as info:
        model.law(frame=[1, 0])
    assert info.value.code == "FAULT_BETWEEN_MERGED_GATES" and len(info.value.gates) == 2
    if d <= 7:
        comp, (port,) = _compose(state, c, [0])
        fault = sv.Fault(next(i for i, op in enumerate(comp.operations) if op is port), 0, 1, 0)
        _follows(model.compile_sampler(seed=2).sample(3000, input_frame=np.array([[1, 0]] * 3000))[0],
                 _joint(comp, d, [fault], 1, []))
        return
    if d == 65537:
        return
    with pytest.raises(MagicCircuitError, match="STATE_TOO_LARGE"):
        sampler.sample(1, input_frame=np.array([[1, 0]]))
    # The next call of the sampler is the one that would have followed without the refusal.
    other = model.compile_sampler(seed=1)
    other.sample(55)
    assert np.array_equal(sampler.sample(10)[0], other.sample(10)[0])


@pytest.mark.parametrize("d", (3, 131, 65537, 2147483629))
def test_frames_of_every_integer_dtype(d):
    """A dimension that does not fit the dtype of the frame (int8 at q = 131) raised OverflowError."""
    state = input_state_of(_seg(d, 1, [("H", 0)]), [0])
    c = _seg(d, 1, [("H_INV", 0), ("M", 0), ("DETECTOR", "rec[-1]")])
    sampler = compile_sampler_from_carried_state(c, state, [0], seed=1)
    want = {v: int(sampler.sample(1, input_frame=np.array([[0, v % d]], dtype=np.int64))[0][0, 0]) for v in (-1, 5)}
    assert len(set(want.values())) == 2 or d == 3
    for dtype in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
        v = 5 if np.issubdtype(dtype, np.unsignedinteger) else -1
        assert sampler.sample(1, input_frame=np.array([[0, v]], dtype=dtype))[0][0, 0] == want[v]
    top = np.iinfo(np.uint64).max
    high = sampler.sample(1, input_frame=np.array([[0, top]], dtype=np.uint64))[0]
    assert high[0, 0] == sampler.sample(1, input_frame=np.array([[0, int(top) % d]]))[0][0, 0]


@pytest.mark.parametrize("seed", (8, 427))
def test_a_frame_is_refused_when_it_is_refused_as_noise(seed):
    """
    An input frame acts as a Pauli fault in place of the input ports. The two seeds had frames that were refused
    although the circuit with that fault is accepted.
    """
    first, second, ports = _random_carried(2, seed)
    second = without_noise(second)
    circuit = Circuit(second.num_qudits, 2)
    circuit.operations.extend(op for op in second.operations if op.name != "DETECTOR")
    records = list(range(-sum(op.name == "DETECTOR" for op in second.operations), 0))
    state = input_state_of(first, ports)
    model = carried_model(circuit, state, ports, records)
    composed, gates = _compose(state, circuit, ports)
    n = len(ports)

    def accepted_as_noise(frame) -> bool:
        pauli = tuple(v for p in range(n) for v in (frame[p], frame[n + p]))
        noisy = Circuit(composed.num_qudits, 2)
        for op in composed.operations:
            if op is gates[0] and any(pauli):
                noisy.add_gate("N1" if n == 1 else "N2", *(g.qudit_index for g in gates), pauli_probs={pauli: 0.1})
            elif not any(op is g for g in gates):
                noisy.operations.append(op)
        try:
            decision_model(noisy, records)
        except MagicCircuitError:
            return False
        return True

    def accepted(frame) -> bool:
        try:
            model.law(frame=frame)
        except MagicCircuitError:
            return False
        return True

    frames = [list(f) for f in np.ndindex(*(2,) * (2 * n))]
    want = [accepted_as_noise(f) for f in frames]
    assert [accepted(f) for f in frames] == want
    assert sum(want) > 1


# The seeds made from a list or an array.
_SEEDS = {
    "list": lambda raw: raw,
    "array": lambda raw: raw,
    "sequence": np.random.SeedSequence,
    "child": lambda raw: np.random.SeedSequence(raw, pool_size=8).spawn(2)[1],
}


def _seeds(kind, raw):
    """The same seed twice, the first with the list or array it was made from."""
    make = (lambda: np.array(raw)) if kind == "array" else (lambda: list(raw))
    held = make()
    return held, _SEEDS[kind](held), _SEEDS[kind](make())


@pytest.mark.parametrize("kind", [*_SEEDS, "sequence of an array"])
@pytest.mark.parametrize("d", (2, 3, 5, 2147483629))
def test_a_partitioned_sampler_keeps_the_seed_it_was_given(d, kind):
    """The rows do not change with the caller's list or array, also for patterns that are used first later."""
    if kind == "sequence of an array":
        held = np.array([5, 9])
        seed, same = np.random.SeedSequence(held), np.random.SeedSequence(np.array([5, 9]))
    else:
        held, seed, same = _seeds(kind, [5, 9])
    b = branched(d)
    p, q = compile_partitioned_sampler(b, seed=seed), compile_partitioned_sampler(b, seed=same)
    start, inputs = np.zeros((50, 2), dtype=np.int64), np.array([[0, 0], [1, 2], [0, 2], [1, 0]] * 60)
    for x, y in zip(p.sample(start), q.sample(start)):
        assert np.array_equal(x, y)
    held[0] = 6
    for x, y in zip(p.sample(inputs), q.sample(inputs)):
        assert np.array_equal(x, y)


@pytest.mark.parametrize("kind", _SEEDS)
def test_the_samplers_of_later_frames_keep_the_seed(kind):
    """A frame that another choice of merges serves gets its sampler at its first use, from the seed as it was."""
    state, c = _choice("CNOT", [("N1", 0, 0.2), ("N1", 1, 0.2)])
    model = carried_model(c, state, [0, 1], decisions=[-2, -1])
    frames = _choice_frames(model, 500, 1)
    held, seed, same = _seeds(kind, [5, 9])
    p, q = model.compile_sampler(seed=seed), model.compile_sampler(seed=same)
    held[0] = 6
    for x, y in zip(p.sample(500, input_frame=frames), q.sample(500, input_frame=frames)):
        assert np.array_equal(x, y)
    assert p._others
