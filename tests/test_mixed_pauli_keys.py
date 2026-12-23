"""
`pauli_probs` tables that mix `*` with fixed exponents, which are off by default: their stored form,
their exact laws at q = 3 and 5 in the frame simulator, the tableau and the error model, and heralded
erasure at odd q.
"""
import itertools
import math
import pickle
import random

import numba
import numpy as np
import pytest

from sdim import Circuit, Program, _backend, pauli_channel, read_circuit, write_circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism, _MixedPauliTable
from sdim.pauli_channel import MixedTableError, canonical_pauli_probs, format_pauli_key, parse_pauli_key
from sdim.stim_io import _erasure_table, from_stim
from tests._law import circuit_law, dem_law
from tests._statevector import detector_law

BIG = 2147483629


@pytest.fixture(autouse=True)
def mixed_keys(monkeypatch):
    monkeypatch.setattr(pauli_channel, "_MIXED_KEYS", True)
    yield
    pauli_channel._RECIPES.clear()


def _erasure(d: int, p: float = 0.4) -> Circuit:
    """A Bell pair of two qudits, a heralded erasure of the first one, and the pair's two sums again."""
    c = Circuit(3, d)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("RESET", 2)
    c.add_gate("N2", 2, 0, pauli_probs=_erasure_table(p, d))
    c.add_gate("M", 2)
    c.add_gate("CNOT_INV", 0, 1)
    c.add_gate("H_INV", 0)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _random_table(rng: random.Random, d: int, width: int) -> dict:
    keys = set()
    while len(keys) < 4 or not any("*" in k and any(e not in (0, "*") for e in k) for k in keys):
        key = tuple(rng.choice([0, "*", rng.randrange(d)]) for _ in range(width))
        if any(key):
            keys.add(key)
    weights = [rng.random() for _ in keys]
    total = sum(weights) / rng.uniform(0.3, 0.9)
    return {k: w / total for k, w in zip(sorted(keys, key=str), weights)}


def _random_circuit(rng: random.Random, d: int) -> Circuit:
    c = Circuit(3, d)
    for _ in range(3):
        for _ in range(3):
            name = rng.choice(["H", "P", "CNOT", "CZ"])
            pair = rng.sample(range(3), 2)
            c.add_gate(name, *(pair if name in ("CNOT", "CZ") else pair[:1]))
    gates = [(op.name, op.qudit_index, op.target_index) for op in c.operations]
    a, b = rng.sample(range(3), 2)
    c.add_gate("N2", a, b, pauli_probs=_random_table(rng, d, 4))
    c.add_gate("N1", a, pauli_probs=_random_table(rng, d, 2))
    for name, q, t in reversed(gates):
        c.add_gate(name + "_INV", *([q] if t is None else [q, t]))
    for q in range(3):
        c.add_gate("M", q)
    for k in (1, 2):
        c.add_gate("DETECTOR", expr=f"rec[-{k}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3]")
    return c


def _counts(rows, d):
    rows = np.asarray(rows).astype(np.int64)
    return np.bincount(rows @ d ** np.arange(rows.shape[1]), minlength=d ** rows.shape[1])


def _p_value(observed, law):
    stats = pytest.importorskip("scipy.stats")
    law = law.transpose().ravel()                    # detector 0 is the lowest digit, as in _counts
    keep = law > 1e-14
    assert observed[~keep].sum() == 0
    expected = law[keep] / law[keep].sum() * observed.sum()
    return stats.chi2.sf(((observed[keep] - expected) ** 2 / expected).sum(), keep.sum() - 1)


def test_off_by_default_and_refused_as_before(monkeypatch):
    monkeypatch.setattr(pauli_channel, "_MIXED_KEYS", False)
    for bad in ({"X,X*": 0.1}, {"X,I": 0.1, "I,X*": 0.1}):
        with pytest.raises(ValueError, match="mixes"):
            Circuit(2, 3).add_gate("N2", 0, 1, pauli_probs=bad)
    with pytest.raises(ValueError, match="line 1: HERALDED_ERASE is a qubit instruction"):
        from_stim("HERALDED_ERASE(0.1) 0\n", dimension=3)


def test_stored_form():
    given = {"X,X*Z*": 0.1, (1, 0, 0, "*"): 0.2, "X,I": 0.05, "I,X*": 0.01, "X2Z*,I": 0.02}
    table = canonical_pauli_probs(given, 5, 2)
    assert dict(table) == {(0, 0, "*", 0): 0.01, (1, 0, 0, 0): 0.05, (1, 0, 0, "*"): 0.2,
                           (1, 0, "*", "*"): 0.1, (2, "*", 0, 0): 0.02}
    assert list(table) == sorted(table, key=lambda k: [9 if e == "*" else e for e in k])
    assert canonical_pauli_probs(table, 5, 2) is table
    assert canonical_pauli_probs(pickle.loads(pickle.dumps(table)), 5, 2) == table
    assert not pauli_channel.is_class_table(table)
    for key in table:
        assert parse_pauli_key(format_pauli_key(key), 5, 2) == key
    # What is left without the zero entries decides the kind.
    assert type(canonical_pauli_probs({"X*": 0.1, "XZ*": 0.0}, 5, 1)) is dict
    with pytest.raises(ValueError, match="twice"):
        canonical_pauli_probs({"XZ*": 0.1, (1, "*"): 0.1}, 5, 1)
    with pytest.raises(ValueError, match="exponent 5"):
        parse_pauli_key("X5Z*", 5, 1)


def test_star_is_one_at_q_2():
    table = canonical_pauli_probs({"X,X*": 0.1, "X,I": 0.2}, 2, 2)
    assert type(table) is dict and table == {(1, 0, 0, 0): 0.2, (1, 0, 1, 0): 0.1}
    with pytest.raises(ValueError, match="twice"):
        canonical_pauli_probs({"X,X*": 0.1, "X,X": 0.2}, 2, 2)
    c = Circuit(2, 2)
    for _ in range(2):
        c.add_gate("N2", 0, 1, pauli_probs={"X,X*": 0.1, "X,I": 0.2})
    assert all(op.params["pauli_probs"] == table for op in c.operations)


@pytest.mark.parametrize("d", [3, 5])
def test_exact_laws(d):
    for seed in range(12 if d == 3 else 4):
        c = _random_circuit(random.Random(seed), d)
        law = dem_law(DetectorErrorModel.from_circuit(c))
        np.testing.assert_allclose(law, circuit_law(c), atol=1e-12, err_msg=str(seed))
        if seed < 3:
            np.testing.assert_allclose(law, detector_law(c, max_branches=2_000_000), atol=1e-9)


@pytest.mark.parametrize("d", [3, 5])
def test_erasure_mixes_the_qudit_and_tells(d):
    law = dem_law(DetectorErrorModel.from_circuit(_erasure(d)))
    expected = np.zeros((d,) * 3)
    expected[0, 0, 0] = 0.6
    expected[1] = 0.4 / d ** 2
    np.testing.assert_allclose(law, expected, atol=1e-12)
    np.testing.assert_allclose(law, detector_law(_erasure(d)), atol=1e-9)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("d", [3, 5])
def test_every_sampler_follows_the_exact_law(d, native):
    # Fewer shots without numba's compiler, where 400,000 take more than ten minutes.
    shots, single = (20_000, 2000) if numba.config.DISABLE_JIT else (400_000, 20_000)
    c = _random_circuit(random.Random(7), d)
    dem = DetectorErrorModel.from_circuit(c)
    law = circuit_law(c)
    np.random.seed(4)
    random.seed(4)
    with _backend._without_native() if not native else np.errstate():
        sampler = dem.compile_sampler(seed=5)
        samples = {
            "frame": Program(c).sample_detectors(shots),
            "frame again": Program(c).sample_detectors(shots, chunk_size=5000),
            "phase space reference": Program(c).sample_detectors(shots, reference="phase_space"),
            "program dem": Program(c).sample_detectors(shots, method="dem"),
            "dem": dem.sample(shots, seed=3),
            "fast": dem.sample(shots, seed=3, fast=True),
            "compiled": sampler.sample(shots),
        }
        fired = sampler.sample(shots, return_fired=True)
        samples["fired"] = fired[:2]
        rows = [r.reshape(shots, -1) for r in dem.apply_fired(fired[2])]
        program = Program(c)
        program.simulate(shots=single)
        results = program.measurement_results
    for a, b in zip(rows, fired[:2]):
        np.testing.assert_array_equal(a, b)
    for name, parts in samples.items():
        assert _p_value(_counts(np.concatenate(parts[:2], axis=1), d), law) > 1e-4, name
    values = np.array([[r.measurement_value for r in results[q][-1]] for q in range(3)]).T
    # Detectors 0 and 1 are the records of qudits 2 and 1, and the observable is that of qudit 0.
    assert _p_value(_counts(values[:, ::-1], d), law) > 1e-4


def test_the_wide_sampler_follows_the_exact_law():
    from sdim.wide import compile_sampler
    d = 3
    c = _random_circuit(random.Random(7), d)
    det, obs = compile_sampler(c, dimension=d, seed=1).sample(30_000)
    assert _p_value(_counts(np.concatenate((det, obs), axis=1), d), circuit_law(c)) > 1e-4


def test_the_tableau_follows_the_exact_law():
    d, shots = 3, 6000
    c = _random_circuit(random.Random(7), d)
    random.seed(8)
    np.random.seed(8)
    rows = []
    for _ in range(shots):
        program = Program(c)
        program.simulate(shots=1)
        out = program.measurement_results
        rows.append([out[q][-1][0].measurement_value for q in (2, 1, 0)])
    assert _p_value(_counts(rows, d), circuit_law(c)) > 1e-4


@pytest.mark.parametrize("d", [7, 65537, BIG])
def test_large_dimensions(d):
    """An erased qudit is uniform and nothing moves without the herald, at a cost without q."""
    c = _erasure(d)
    dem = DetectorErrorModel.from_circuit(c)
    np.random.seed(2)
    random.seed(2)
    for det, obs in (Program(c).sample_detectors(60_000), dem.sample(60_000, seed=1),
                     dem.sample(60_000, seed=1, fast=True)):
        herald = det[:, 0] == 1
        assert abs(herald.mean() - 0.4) < 0.01 and not det[~herald].any() and not obs[~herald].any()
        assert set(np.unique(det[:, 0])) == {0, 1}
        for column in (det[herald, 1], obs[herald, 0]):
            u = column.astype(float) / d
            assert column.max() < d and abs(u.mean() - (d - 1) / (2 * d)) < 0.01
            assert abs(u.var() - (1 - d ** -2.0) / 12) < 0.005


def test_fired_lists_name_the_row_and_the_draws():
    d = 5
    dem = DetectorErrorModel.from_circuit(_erasure(d))
    det, obs, fired = dem.compile_sampler(seed=9).sample(2000, return_fired=True)
    rows = dem.mechanisms[0].table.starred_rows
    assert (np.diff(fired.coefficient_offsets) == 5).all()
    drawn = fired.coefficients.reshape(-1, 5)
    np.testing.assert_array_equal(drawn[:, 1:] != 0, rows[drawn[:, 0]] == -1)
    sparse = dem.compile_sampler(seed=9).sample_sparse(2000)
    np.testing.assert_array_equal(np.diff(sparse[0].offsets), (det != 0).sum(axis=1))
    for change, words in (((1, 5), "outside 0 .. 4"), ((0, 4), "rows 0 .. 3")):
        bad = fired._replace(coefficients=fired.coefficients.copy())
        bad.coefficients[change[0]] = change[1]
        with pytest.raises(ValueError, match=words):
            dem.apply_fired(bad)
    bad = fired._replace(coefficients=fired.coefficients.copy())
    bad.coefficients[1:5] = np.where(bad.coefficients[1:5] == 0, 1, 0)
    with pytest.raises(ValueError, match="of its row, which is"):
        dem.apply_fired(bad)


def test_postselection():
    d = 3
    dem = DetectorErrorModel.from_circuit(_erasure(d))
    det, obs, discarded = dem.compile_sampler(seed=1).sample(100_000, postselect=[0])
    assert not det[:, 0].any() and not obs.any() and abs(discarded / 100_000 - 0.4) < 0.01


@pytest.mark.parametrize("d", [3, 5, BIG])
def test_text_of_the_model_and_the_circuit(d, tmp_path):
    c = _erasure(d)
    c.add_gate("N1", 0, pauli_probs={"X*": 0.1, "X2Z*": 0.2})
    dem = DetectorErrorModel.from_circuit(c)
    assert "0.2:2,*" in str(dem) or len(dem.mechanisms) == 1
    dem.write_to_file(tmp_path / "m.dem")
    again = DetectorErrorModel.read_from_file(tmp_path / "m.dem")
    assert str(again) == str(dem) and [m.table for m in again.mechanisms] == [m.table for m in dem.mechanisms]
    assert pickle.loads(pickle.dumps(dem.mechanisms[0].table)) == dem.mechanisms[0].table
    write_circuit(c, tmp_path / "c.chp")
    read = read_circuit(tmp_path / "c.chp")
    assert [op.params for op in read.operations] == [op.params for op in c.operations]
    assert str(DetectorErrorModel.from_circuit(read)) == str(dem)


def test_text_with_a_star_is_refused_when_off(tmp_path, monkeypatch):
    (tmp_path / "m.dem").write_text(str(DetectorErrorModel.from_circuit(_erasure(3))))
    monkeypatch.setattr(pauli_channel, "_MIXED_KEYS", False)
    with pytest.raises(ValueError, match="bad table row"):
        DetectorErrorModel.read_from_file(tmp_path / "m.dem")


def _shift_probabilities(mech, d):
    """The probability of every non-zero shift of a table mechanism, by listing its Paulis."""
    out = {}
    for row, p in zip(mech.table.starred_rows.tolist(), mech.table.probabilities.tolist()):
        choices = list(itertools.product(*(range(1, d) if c == -1 else (c,) for c in row)))
        for values in choices:
            shift = {}
            for a, g in zip(values, mech.generators):
                for t, v in g.items():
                    shift[t] = (shift.get(t, 0) + a * v) % d
            key = frozenset((t, v) for t, v in shift.items() if v)
            if key:
                out[key] = out.get(key, 0.0) + p / len(choices)
    return out


@pytest.mark.parametrize("d", [3, 5, 7])
def test_first_order_lines(d):
    """Each line has the total probability of the shifts on it, times q / (q - 1)."""
    rng = random.Random(d)
    for trial in range(30):
        table = _MixedPauliTable(4, *zip(*_random_table(rng, d, 4).items()))
        gens = [{t: rng.randrange(1, d) for t in rng.sample(range(3), rng.randrange(3))} for _ in range(4)]
        if trial % 3 == 0:          # generators on one line
            base = {0: 1, 2: rng.randrange(1, d)}
            gens = [{t: v * k % d for t, v in base.items()} for k in [rng.randrange(1, d) for _ in range(4)]]
        model = DetectorErrorModel(d, 3, 0, [ErrorMechanism(table.probability, gens, "", table)])
        expected = {}
        for shift, p in _shift_probabilities(model.mechanisms[0], d).items():
            first = min(shift)
            inverse = pow(first[1], -1, d)
            line = frozenset((t, v * inverse % d) for t, v in shift)
            expected[line] = expected.get(line, 0.0) + p * d / (d - 1)
        got = {frozenset(m.generators[0].items()): m.probability
               for m in model.to_lines(approximate=True).mechanisms}
        assert got == pytest.approx({k: min(1.0, v) for k, v in expected.items()}, rel=1e-9), trial


@pytest.mark.parametrize("d", [3, 65537, BIG])
def test_generator_lines_do_not_depend_on_q(d):
    p = 0.01
    dem = DetectorErrorModel.from_circuit(_erasure(d, p))
    with pytest.raises(ValueError, match="does not support table mechanisms"):
        dem.to_generator_lines()
    lines = dem.to_generator_lines(approximate=True)
    got = {frozenset(m.generators[0]): m.probability for m in lines.mechanisms}
    # The herald comes with probability p, and X and Z have the lines of the depolarizing subgroup.
    assert got == pytest.approx({frozenset({0}): p * d / (d - 1), frozenset({1}): p, frozenset({2}): p}, rel=1e-12)
    if d > 3:
        with pytest.raises(ValueError, match="max_lines_per_mechanism = 1000"):
            dem.to_lines(1000, approximate=True)


def test_one_line_at_any_q():
    """Rows whose shifts are all on one line need no listing."""
    d = BIG
    table = _MixedPauliTable(2, [(1, "*")], [0.25])
    model = DetectorErrorModel(d, 1, 0, [ErrorMechanism(0.25, [{0: 2}, {0: 3}], "", table)])
    line, = model.to_lines(approximate=True).mechanisms
    assert line.probability == pytest.approx(0.25 * (d - 2) / (d - 1) * d / (d - 1), rel=1e-12)


@pytest.mark.parametrize("d", [3, 5, 7, 65537, BIG])
def test_heralded_erasure_in_stim_text(d):
    text = "R 0\nHERALDED_ERASE(0.4) 0\nM 0\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
    c = from_stim(text, dimension=d)
    with _backend._without_native():
        assert str(from_stim(text, dimension=d)) == str(c)
    np.random.seed(1)
    random.seed(1)
    det, _ = Program(c).sample_detectors(50_000)
    herald = det[:, 0] == 1
    assert abs(herald.mean() - 0.4) < 0.01 and not det[~herald].any()
    assert abs((det[herald, 1] == 0).mean() - 1 / d) < 0.01
    if d <= 5:
        law = dem_law(DetectorErrorModel.from_circuit(c))
        np.testing.assert_allclose(law, detector_law(c), atol=1e-9)
    with pytest.raises(ValueError, match="HERALDED_PAULI_CHANNEL_1 is a qubit instruction"):
        from_stim("HERALDED_PAULI_CHANNEL_1(0, 0, 0, 0) 0\n", dimension=d)


def test_erasure_probabilities_add_up():
    rng = random.Random(1)
    for d in (3, 5, 7, 65537, BIG):
        for p in [1.0, 0.5, 1e-3, 5e-324, *(rng.random() for _ in range(200))]:
            total = math.fsum(_erasure_table(p, d).values())
            assert total <= p and total == pytest.approx(p, rel=1e-15)


@pytest.mark.parametrize("route", ["magic", "phase space", "legacy", "chain"])
def test_other_routes_refuse_by_name(route):
    c = _erasure(3)
    with pytest.raises(MixedTableError, match="mixes \\* with fixed exponents"):
        if route == "magic":
            from sdim.magic import model
            model(c)
        elif route == "phase space":
            Program(c).sample_measurements(10, method="phase_space")
        elif route == "chain":
            from sdim.dem_chain import ChainWalk
            ChainWalk.of_model(DetectorErrorModel.from_circuit(c))
        else:
            Program(c)._build_ir([c], 1000, building_error_mechanism=True)


def test_the_switched_streams_leave_mixed_tables_to_the_default_walk(monkeypatch):
    from sdim import dem as dem_module
    model = DetectorErrorModel.from_circuit(_erasure(3))
    plain = model.sample(3000, seed=2), model.compile_sampler(seed=2).sample(3000)
    monkeypatch.setattr(dem_module, "_CHAIN_STREAM", True)
    switched = model.sample(3000, seed=2), model.compile_sampler(seed=2).sample(3000)
    for a, b in zip(plain, switched):
        np.testing.assert_array_equal(a[0], b[0])
    np.random.seed(1)
    det, _ = Program(_erasure(3)).sample_detectors(3000, method="dem")
    assert abs((det[:, 0] == 1).mean() - 0.4) < 0.05
