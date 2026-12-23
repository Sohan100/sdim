"""
The correction of a batch as flat arrays, and the distinct coin spaces of its shots: against xtim at q = 2
(stored exports and a live run), and against the per-shot details and the rows of the model at every q.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from sdim import magic
from sdim import _magic_correct as mc
from sdim.magic import Hypothesis

from .test_magic_corrections_q2 import EXPORT
from .test_magic_decoder_loop import canonical_circuit, canonical_circuit_at, random_hypothesis
from .test_magic_xdem_loop import hypothesis, span

XDEM = pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem"


def _row(triple, r) -> dict:
    offsets, ids, values = triple
    a, b = offsets[r], offsets[r + 1]
    return dict(zip(ids[a:b].tolist(), values[a:b].tolist()))


def _file_axes(row: dict, gate_axis, mod: int) -> dict:
    """The exponents of the gates of one row summed over the axes of the file."""
    out: dict = {}
    for g, e in row.items():
        out[int(gate_axis[g])] = (out.get(int(gate_axis[g]), 0) + e) % mod
    return {a: e for a, e in out.items() if e}


def _check_optimal(arrays, theirs: dict, gate_axis, shots: int, no: int):
    lossy = np.array(theirs["lossy"], dtype=bool).reshape(shots, no)
    np.testing.assert_array_equal(arrays.lossy, lossy)
    np.testing.assert_array_equal(arrays.frame, np.array(theirs["frame"], dtype=int).reshape(shots, no))
    np.testing.assert_array_equal(arrays.y, np.array(theirs["y"], dtype=int).reshape(shots, no))
    for s in range(shots):
        for k in range(no):
            assert sorted(_file_axes(_row(arrays.axes, s * no + k), gate_axis, 2)) == theirs["axes"][s][k], (s, k)


@pytest.mark.parametrize("name", sorted(EXPORT["files"]))
def test_optimal_arrays_are_xtims_stored_export(name):
    stored = EXPORT["files"][name]
    xm = magic.read_xdem((XDEM / f"{name}.xdem").read_text())
    corrector = magic.compile_corrector(magic.operator_model(xm), correction="optimal")
    det = np.array(stored["dets"], dtype=np.int64)
    arrays = corrector.correct(det, hypothesis([{j: 1 for j in f} for f in stored["fired"]])).arrays(2)
    assert arrays.kind == "optimal" and arrays.late is arrays.late_tau is arrays.applied is arrays.c is None
    _check_optimal(arrays, stored, xm.virtual_gates()[0], len(det), corrector.num_observables)


@pytest.mark.parametrize("name", ("toy2obs", "rm15rep", "cultivation_d5"))
def test_live_corrections_and_coin_spaces_are_xtims(name):
    from ._xtim import run_xtim
    text = (XDEM / f"{name}.xdem").read_text()
    theirs = run_xtim("""
        s = xtim.XdemSampler(_args['text'])
        det, status = s.sample(600, seed=11, fired=True)
        no = s.num_observables
        bits = lambda a, n: np.unpackbits(np.asarray(a, np.uint8), axis=1, bitorder='little')[:, :n].tolist()
        rows = lambda p, n: [np.asarray(p[1])[p[0][i]:p[0][i + 1]].tolist() for i in range(n)]
        a = s.correction(status, lines=status.fired, correction='optimal')
        b = s.correction(status, lines=status.fired, correction='r2b')
        nest = lambda r: [r[i:i + no] for i in range(0, len(r), no)]
        _out(dict(det=bits(det, s.num_detectors), obs=bits(status.obs, no), fired=rows(status.fired, 600),
                  cspace=status.cspace.tolist(), cspaces=[np.asarray(c).tolist() for c in status.cspaces],
                  axes=nest(rows(a.axes, 600 * no)), pivots=nest(rows(a.pivots, 600 * no)),
                  y=np.asarray(a.y).astype(int).tolist(), frame=np.asarray(a.frame).astype(int).tolist(),
                  lossy=np.asarray(a.lossy).astype(int).tolist(), applied=np.asarray(b.applied).tolist(),
                  c=np.asarray(b.c).astype(int).tolist(), tau=rows(b.late_tau, 600), late=rows(b.late[:2], 600),
                  eta=rows((b.late[0], b.late[2]), 600)))
    """, text=text)
    xm = magic.read_xdem(text)
    gate_axis = xm.virtual_gates()[0]
    loop = magic.compile_loop(magic.operator_model(xm), seed=0)
    no = loop.num_observables
    fired = hypothesis([{j: 1 for j in f} for f in theirs["fired"]])
    status = loop._status_of(np.array(theirs["det"], dtype=np.int64), np.array(theirs["obs"], dtype=np.int64), fired)
    found = status.spaces()
    assert found.spaces[0].shape == (0, no)
    for s in range(600):
        assert span(found.spaces[found.index[s]].tolist(), no) == span(theirs["cspaces"][theirs["cspace"][s]], no)
    # Equal spaces have one index, so the two tables name the same classes of shots.
    pairs = set(zip(found.index.tolist(), theirs["cspace"]))
    assert len(pairs) == len({a for a, _ in pairs}) == len({b for _, b in pairs})
    optimal = loop.correction(status, hypothesis=fired, correction="optimal").arrays(2)
    _check_optimal(optimal, theirs, gate_axis, 600, no)
    assert [[sorted(_row(optimal.pivots, s * no + k)) for k in range(no)] for s in range(600)] == theirs["pivots"]
    r2b = loop.correction(status, hypothesis=fired, correction="r2b").arrays(2)
    assert r2b.kind == "r2b" and r2b.axes is r2b.pivots is r2b.y is r2b.frame is r2b.lossy is None
    assert r2b.applied.tolist() == theirs["applied"] and r2b.c.tolist() == theirs["c"]
    for s in range(600):
        assert sorted(_file_axes(_row(r2b.late_tau, s), gate_axis, 2)) == theirs["tau"][s]
        assert _file_axes(_row(r2b.late, s), gate_axis, 4) == dict(zip(theirs["late"][s], theirs["eta"][s]))
    if name != "cultivation_d5":
        assert sum(map(bool, theirs["late"])) > 20


@pytest.mark.parametrize("d", (3, 5, 7, 65537, 2147483629))
def test_arrays_hold_the_details_at_every_q(d):
    loop = magic.compile_loop(canonical_circuit(d) if d <= 7 else canonical_circuit_at(d), seed=4)
    det, _, status = loop.sample(300)
    hyp, rows = random_hypothesis(loop.operator_model.model, np.random.default_rng(2), len(det), d)
    no, data = loop.num_observables, loop.data()
    optimal = loop.correction(status, hypothesis=hyp, correction="optimal")
    a = optimal.arrays(d)
    np.testing.assert_array_equal((a.frame + optimal.predictions) % d, 0)
    for values in (a.axes[2], a.pivots[2]):
        assert not len(values) or (values.min() >= 1 and values.max() < d)
    for s, dt in enumerate(optimal.details):
        for k in range(no):
            r = s * no + k
            assert _row(a.axes, r) == ((dt["axes"][k] or {}) if dt else {})
            assert _row(a.pivots, r) == ((dt["weights"][k] or {}) if dt else {})
            assert a.y[s, k] == (dt["gamma"].get(data.n_det + k, {}).get(data.n_det + k, 0) if dt else 0)
    r2b = loop.correction(status, hypothesis=hyp, correction="r2b")
    b = r2b.arrays(d)
    late = set(loop.late_axes)
    rotated = 0
    for s, dt in enumerate(r2b.details):
        T = mc.composite(data, rows[s]).T if dt else {}
        T = {g: t % d for g, t in T.items() if g in late and t % d}
        assert _row(b.late_tau, s) == {g: -t % d for g, t in T.items()}
        assert _row(b.late, s) == {g: data.lam * data.sign[g] * t % d for g, t in T.items()}
        rotated += bool(T)
    assert rotated > 20
    np.testing.assert_array_equal(b.c, r2b.predictions)
    found = status.spaces()
    for s in range(len(det)):
        basis = status.open[s] or []
        assert found.spaces[found.index[s]].tolist() == [[row.get(k, 0) for k in range(no)] for row in basis]
        assert len(found.spaces[found.index[s]]) == status.rank[s]
    assert len({x.tobytes() for x in found.spaces}) == len(found.spaces)


def test_no_shots():
    loop = magic.compile_loop(canonical_circuit(3), seed=4)
    det, _, status = loop.sample(0)
    assert len(status.spaces().index) == 0 and len(status.spaces().spaces) == 1
    empty = Hypothesis(np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
    for rule in ("optimal", "r2b"):
        arrays = loop.correction(status, hypothesis=empty, correction=rule).arrays(3)
        rows = arrays.axes if rule == "optimal" else arrays.late
        assert rows[0].tolist() == [0] and len(rows[1]) == len(rows[2]) == 0


def test_dim_of_a_law():
    model = magic.read_xdem((XDEM / "toy2obs.xdem").read_text())
    seen = set()
    for j in range(model.num_lines if hasattr(model, "num_lines") else len(model.lines)):
        law = model.law([j])
        assert law.dim == law.coins.shape[0] == len(law.coins)
        seen.add(law.dim)
    assert len(seen) > 1


@pytest.mark.parametrize("d", [2, 3, 5])
def test_details_keep_their_keys(d):
    from sdim.examples import load_example
    from sdim.magic import compile_loop

    loop = compile_loop(load_example("magic_state_verification", dimension=d), seed=3)
    _, _, status = loop.sample(3000)
    keys = {"r2b": {"late"}, "optimal": {"gamma", "frame", "pivots", "weights", "axes", "phase"}}
    for rule, names in keys.items():
        corr = loop.correction(status, hypothesis=status.faults, correction=rule)
        rows = [set(dt) for dt in corr.details if dt is not None]
        assert rows and all(row == names for row in rows)
