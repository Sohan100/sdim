"""The split of errors into parts on at most two detectors (sdim/_graphlike.py)."""
import random
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit
from sdim import _backend, _graphlike
from sdim._graphlike import read_split_text, split_circuit, split_model
from sdim.dem import DetectorErrorModel, ErrorMechanism, _merge_pair

PRIMES = (2, 3, 5, 7, 65537, 2147483629)


def _random_model(rng, q):
    """A model of random mechanisms on few detectors, so that the parts of one help to split another."""
    nd, no = rng.randint(2, 9), rng.randint(0, 2)
    mechanisms = []
    for _ in range(rng.randint(1, 14)):
        rank = rng.choice([1, 1, 1, 2, 2, 3, 4] if q <= 7 else [1])
        width = rng.choice([1, 2, 2, 3, 4, 5]) if rank == 1 else rng.choice([1, 2, 2, 3])
        generators = []
        for _ in range(rank):
            targets = rng.sample(range(nd), min(nd, rng.randint(1, width)))
            targets += [nd + k for k in range(no) if rng.random() < 0.25]
            generators.append({t: 1 if rng.random() < 0.5 else rng.randrange(1, q) for t in targets})
        mechanisms.append(ErrorMechanism(rng.choice([0.01, 0.02, 0.3]), generators))
    return DetectorErrorModel(q, nd, no, mechanisms)


def _line(vector, q):
    inv = pow(vector[0][1], -1, q)
    return tuple((t, v * inv % q) for t, v in vector)


def _check_product(split, dem):
    """The parts of the errors add up to the lines of the model, observables included, with the same probabilities."""
    q, nd = dem.dimension, dem.num_detectors
    want, got, large = {}, {}, 0
    for mechanism in dem.to_lines(approximate=True).mechanisms:
        key = _line(sorted(mechanism.generators[0].items()), q)
        want[key] = _merge_pair(want.get(key, 0.0), mechanism.probability)
    for p, parts in split.errors():
        total = {}
        for part in parts:
            assert part
            large += sum(t < nd for t, _ in part) > 2
            for t, v in part:
                total[t] = (total.get(t, 0) + v) % q
        key = _line(sorted((t, v) for t, v in total.items() if v), q)
        got[key] = _merge_pair(got.get(key, 0.0), p)
    assert got.keys() == want.keys()
    assert all(got[k] == pytest.approx(want[k], abs=1e-12) for k in want)
    assert large == split.num_unsplit


def _same(a, b):
    for name in ("probability", "error_ptr", "part_ptr", "target", "value"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and np.array_equal(x, y), name
    assert a.num_unsplit == b.num_unsplit


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("remnant", [True, False])
def test_parts_add_up_in_random_models(q, remnant):
    rng = random.Random(100 * q + remnant)
    for _ in range(60):
        dem = _random_model(rng, q)
        split = split_model(dem, remnant_edges=remnant, ignore_failures=True)
        _check_product(split, dem)
        with _backend._without_native():
            _same(split, split_model(dem, remnant_edges=remnant, ignore_failures=True))
        text = split.to_text()
        again = read_split_text(text)
        assert again.to_text() == text
        assert again.num_unsplit == split.num_unsplit


def test_native_kernel_is_used():
    native = _backend._native()
    if native is None:
        pytest.skip("sdim._native is not built")
    assert hasattr(native, "graphlike_split")


def _noisy_circuit(q, qudits=5, rounds=2, seed=0):
    """A repetition code with noise on every gate, which has lines on three and four detectors."""
    rng = random.Random(seed)
    data, checks = qudits, qudits - 1
    c = Circuit(data + checks, q)
    for r in range(rounds):
        for k in range(checks):
            for a, inverse in ((k, False), (k + 1, True)):
                c.add_gate("CNOT_INV" if inverse else "CNOT", a, data + k)
                c.add_gate("N2", a, data + k, prob=0.01)
        for a in range(data):
            c.add_gate("N1", a, prob=0.02, noise_channel=rng.choice("dfp"))
        for k in range(checks):
            c.add_gate("M", data + k)
            c.add_gate("RESET", data + k)
        for k in range(checks):
            now = f"rec[{k - checks}]"
            c.add_gate("DETECTOR", expr=now if r == 0 else f"{now} - rec[{k - 2 * checks}]")
    c.add_gate("M", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("q", (2, 3, 5, 7))
def test_circuit_and_model_give_the_same_lines(q):
    circuit = _noisy_circuit(q)
    dem = DetectorErrorModel.from_circuit(circuit)
    split = split_circuit(circuit)
    assert split.num_unsplit == 0
    assert np.diff(split.error_ptr).max() > 1
    _check_product(split, dem)
    _check_product(split_model(dem), dem)
    with _backend._without_native():
        _same(split, split_circuit(circuit))


def test_a_chain_where_no_pair_cancels():
    """(1, 1, 1) at q = 3 needs two pairs that share a detector."""
    dem = DetectorErrorModel(3, 3, 0, [ErrorMechanism(0.1, [{0: 1, 1: 2}, {1: 1, 2: 2}])])
    errors = dict((tuple(parts), p) for p, parts in split_model(dem).errors())
    assert ((((0, 1), (1, 2)), ((1, 2), (2, 1)))) in errors
    _check_product(split_model(dem), dem)


def test_known_parts_of_the_model_and_one_new_part():
    lines = [{0: 1, 1: 1}, {0: 1, 1: 1, 2: 1, 3: 1}]
    dem = DetectorErrorModel(2, 4, 0, [ErrorMechanism(0.1, [g]) for g in lines])
    assert "error(0.05) D0 D1 ^ D2 D3" in split_model(dem).to_text()
    with pytest.raises(ValueError, match="1 errors have no split.*D0 D1 D2 D3.*ignore_failures"):
        split_model(dem, remnant_edges=False)
    whole = split_model(dem, remnant_edges=False, ignore_failures=True)
    assert whole.num_unsplit == 1 and "error(0.05) D0 D1 D2 D3" in whole.to_text()


@pytest.mark.parametrize("q", PRIMES)
def test_generator_form(q):
    """One error per basis vector, whose number does not depend on q."""
    circuit = _noisy_circuit(q)
    split = split_circuit(circuit, generators=True)
    assert split.approximate and split.num_unsplit == 0
    lines = DetectorErrorModel.from_circuit(circuit).to_generator_lines()
    _check_product(split, lines)
    assert split.num_errors <= len(lines.mechanisms)
    assert abs(split.num_errors - split_circuit(_noisy_circuit(3), generators=True).num_errors) < 10
    with _backend._without_native():
        _same(split, split_circuit(circuit, generators=True))
    rng = random.Random(q)
    for _ in range(30):
        dem = _random_model(rng, q)
        split = split_model(dem, generators=True, ignore_failures=True)
        _check_product(split, dem.to_generator_lines())
        assert split.approximate == any(m.rank > 1 for m in dem.mechanisms)


def test_line_limit_is_named():
    dem = DetectorErrorModel(65537, 2, 0, [ErrorMechanism(0.1, [{0: 1}, {1: 1}])])
    with pytest.raises(ValueError, match="2 generators has 65538 lines at q = 65537, above max_lines = 4096.*generator form, generators=True"):
        split_model(dem)


def test_a_line_on_thousands_of_detectors():
    n = 3000
    singles = [ErrorMechanism(0.1, [{t: 1}]) for t in range(n)]
    dem = DetectorErrorModel(3, n, 0, singles + [ErrorMechanism(0.1, [{t: 1 for t in range(n)}])])
    split = split_model(dem, remnant_edges=False)
    assert split.num_errors == n + 1 and split.num_unsplit == 0
    assert len(split.errors()[-1][1]) == n
    with _backend._without_native():
        _same(split, split_model(dem, remnant_edges=False))


@pytest.mark.parametrize("p", [float("nan"), -0.1, 1.5])
@pytest.mark.parametrize("generators", [False, True])
def test_bad_probabilities_are_refused(p, generators):
    dem = DetectorErrorModel(3, 2, 0, [ErrorMechanism(0.1, [{0: 1}]), ErrorMechanism(0.1, [{0: 1, 1: 1}])])
    dem.mechanisms[1].probability = p
    with pytest.raises(ValueError, match="mechanism 1 has the probability"):
        split_model(dem, generators=generators)
    with _backend._without_native(), pytest.raises(ValueError, match="mechanism 1 has the probability"):
        split_model(dem, generators=generators)


@pytest.mark.parametrize("text", [
    f"error(0.1) D{2 ** 64}", f"error(0.1) L{2 ** 63}", f"error(0.1) D{2 ** 63 - 1}", f"detector D{'9' * 5000}",
    f"DIMENSION 3\nDETECTORS {2 ** 63}", f"DIMENSION {2 ** 89 - 1}",
])
def test_reader_refuses_numbers_above_64_bits(text):
    with pytest.raises(ValueError, match="64 bits"):
        read_split_text(text)


@pytest.mark.parametrize("text, message", [
    ("error(0.1) D0 ^", "line 1: an empty part"),
    ("error(0.1) ^ D0", "line 1: an empty part"),
    ("error(0.1) D0 ^ ^ D1", "line 1: an empty part"),
    ("error(0.6) D0", "line 1: a flip with probability 0.6"),
    ("error(1.5) D0", r"line 1: probability 1.5 is not in \[0, 1\]"),
    ("error(0.1) D0=1", "line 1: bad target"),
    ("repeat 2 {", "line 1: cannot read"),
    ("DIMENSION 3\nDETECTORS 1\nERROR(0.1) D0", "line 3: bad target"),
    ("DIMENSION 3\nDETECTORS 1\nERROR(0.1) D1=1", "line 3: target 'D1=1' is outside"),
    ("DIMENSION 3\nDETECTORS 2\nERROR(0.1) D0=1 | D1=1", "line 3: bad target"),
    ("DIMENSION 4\n", "DIMENSION 4 is not a prime"),
])
def test_reader_refuses(text, message):
    with pytest.raises(ValueError, match=message):
        read_split_text(text)


# --- against Stim at q = 2 ------------------------------------------------------------------

def _stim_errors(circuit, split=True):
    out = {}
    model = circuit.detector_error_model(decompose_errors=split, flatten_loops=True, approximate_disjoint_errors=True)
    for item in model.flattened():
        if item.type == "error":
            key = tuple(tuple(map(str, group)) for group in item.target_groups())
            out[key] = item.args_copy()[0]
    return out


def _named(split):
    nd = split.num_detectors
    return {tuple(tuple(f"D{t}" if t < nd else f"L{t - nd}" for t, _ in part) for part in parts): p / 2
            for p, parts in split.errors()}


def _products(errors):
    """Errors by the targets they flip in all, with merged probabilities."""
    out = {}
    for parts, p in errors.items():
        total = set()
        for part in parts:
            total ^= set(part)
        if total:
            key = tuple(sorted(total))
            a = out.get(key, 0.0)
            out[key] = a * (1 - p) + p * (1 - a)
    return out


def _close(a, b):
    return a.keys() == b.keys() and all(a[k] == pytest.approx(b[k], abs=1e-12) for k in a)


NOISE = dict(after_clifford_depolarization=0.003, before_round_data_depolarization=0.004,
             before_measure_flip_probability=0.005, after_reset_flip_probability=0.002)


@pytest.mark.parametrize("distance", [3, 5])
@pytest.mark.parametrize("task", ["surface_code:rotated_memory_z", "surface_code:rotated_memory_x",
                                  "surface_code:unrotated_memory_z", "surface_code:unrotated_memory_x",
                                  "repetition_code:memory", "color_code:memory_xyz"])
def test_equals_stim_on_generated_circuits(task, distance):
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    circuit = stim.Circuit.generated(task, distance=distance, rounds=4, **NOISE).flattened()
    split = split_circuit(from_stim(str(circuit)))
    assert _close(_named(split), _stim_errors(circuit))
    # Stim reads the text as the same model.
    read = [item for item in stim.DetectorErrorModel(split.to_text()) if item.type == "error"]
    want = [item for item in circuit.detector_error_model(decompose_errors=True, flatten_loops=True)
            if item.type == "error"]
    assert [item.targets_copy() for item in read] == [item.targets_copy() for item in want]


GRID = Path(__file__).resolve().parents[1] / "benchmarks" / "grid"


@pytest.mark.skipif(not GRID.is_dir(), reason="the benchmark grid is not part of this install")
@pytest.mark.parametrize("name", ["rot-d3", "rot-d5", "rot-d11", "rot-d11-biased", "rep-d9", "rep-d81",
                                  "fresh-rot-d5", "fresh-rot-d11", "quick-rot-d3-r100", "quick-fresh-rot-d3"])
def test_equals_stim_on_the_circuits_of_the_grid(name, monkeypatch):
    stim = pytest.importorskip("stim")
    monkeypatch.syspath_prepend(str(GRID.parent / "compare"))
    monkeypatch.syspath_prepend(str(GRID))
    from adapters.sdim_adapter import to_sdim
    from cells import CIRCUITS
    from circuits import Spec, build, to_stim_text

    circuit = build(Spec(**{"d": 2, **CIRCUITS[name]["spec"]}))
    split = split_circuit(to_sdim(circuit))
    assert split.num_unsplit == 0
    assert _close(_named(split), _stim_errors(stim.Circuit(to_stim_text(circuit))))


def _random_stim_circuit(stim, rng):
    n = rng.randint(2, 5)
    c = stim.Circuit()
    c.append("R", range(n))
    for _ in range(rng.randint(2, 5)):
        for _ in range(rng.randint(1, 5)):
            if rng.random() < 0.4:
                c.append(rng.choice(["H", "S"]), [rng.randrange(n)])
            else:
                c.append("CX", rng.sample(range(n), 2))
            r = rng.random()
            if r < 0.35:
                c.append("DEPOLARIZE2", rng.sample(range(n), 2), 0.01)
            elif r < 0.5:
                c.append("DEPOLARIZE1", [rng.randrange(n)], 0.01)
            elif r < 0.6:
                c.append(rng.choice(["X_ERROR", "Y_ERROR", "Z_ERROR"]), [rng.randrange(n)], 0.02)
            elif r < 0.7:
                c.append("PAULI_CHANNEL_1", [rng.randrange(n)], [rng.choice([0, 0.01, 0.02]) for _ in range(3)])
            elif r < 0.8:
                c.append("PAULI_CHANNEL_2", rng.sample(range(n), 2),
                         [rng.choice([0, 0, 0, 0.003, 0.007]) for _ in range(15)])
        c.append(*(("MR", range(n), 0.01) if rng.random() < 0.5 else ("M", range(n))))
    count = 0
    for flow in c.flow_generators():
        records = flow.measurements_copy()
        if (records and set(str(flow.output_copy())) <= set("+-_")
                and set(str(flow.input_copy())) <= set("+-_Z")):
            targets = [stim.target_rec(r if r < 0 else r - c.num_measurements) for r in records]
            if count % 4:
                c.append("DETECTOR", targets)
            else:
                c.append("OBSERVABLE_INCLUDE", targets, count // 4)
            count += 1
    return c


def test_equals_stim_on_random_circuits():
    """Equal wherever Stim's parts multiply back. Where they do not, only those lines may differ."""
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    rng = random.Random(7)
    seen = {"equal": 0, "refused": 0, "lossy": 0}
    for _ in range(400):
        circuit = _random_stim_circuit(stim, rng)
        if circuit.num_detectors < 2:
            continue
        ours = from_stim(str(circuit))
        try:
            theirs = _stim_errors(circuit)
        except ValueError:
            seen["refused"] += 1
            with pytest.raises(ValueError, match="no split"):
                split_circuit(ours, approximate=True)
            continue
        split = _named(split_circuit(ours, approximate=True))
        if _close(_products(theirs), _products(_stim_errors(circuit, split=False))):
            assert _close(split, theirs), circuit
            seen["equal"] += 1
        else:
            seen["lossy"] += 1
            assert _close(_products(split), _products(_stim_errors(circuit, split=False)))
    assert seen["equal"] > 200 and seen["refused"] > 5


def test_the_observable_that_stim_loses():
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    # The smallest circuit we found, with Stim 1.16.0. The noise can flip the observable alone.
    #     Stim without the split   error(0.00134) D0 D1, error(0.00134) D0 D1 L0
    #     Stim with the split      error(0.00267) D0 ^ D1
    #     sdim                     error(0.00134) D0 ^ D1, error(0.00134) D0 ^ D1 L0
    # Stim splits both errors into D0 and D1 and merges them, so L0 is gone from the second.
    # The other lines are equal.
    small = stim.Circuit("""
        RX 0
        R 1 2
        CX 0 1
        DEPOLARIZE2(0.01) 0 2
        MPP X0*X1 Z0*Z1 Z2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    theirs, ours = _stim_errors(small), _named(split_circuit(from_stim(str(small))))
    assert _close(_products(ours), _products(_stim_errors(small, split=False)))
    assert set(ours) - set(theirs) == {(("D0",), ("D1", "L0"))}
    assert theirs[("D0",), ("D1",)] == pytest.approx(2 * ours[("D0",), ("D1",)] * (1 - ours[("D0",), ("D1",)]))

    # Four lines of the same kind, with observables next to more detectors.
    circuit = stim.Circuit("""
        RX 0 2
        R 1 3
        CX 0 1 2 3
        DEPOLARIZE2(0.01) 0 2
        MPP X0*X1 Z0*Z1 X2*X3 Z2*Z3
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    theirs, plain = _stim_errors(circuit), _stim_errors(circuit, split=False)
    assert not _close(_products(theirs), _products(plain))
    ours = _named(split_circuit(from_stim(str(circuit))))
    assert _close(_products(ours), _products(plain))
    # The lines that differ are the ones that Stim merged with a line without the observable.
    lost = [key for key in ours if key not in theirs]
    assert len(lost) == 4 and all("L0" in key[-1] and len(key) > 1 for key in lost)
    for key in lost:
        kept = key[:-1] + (key[-1][:-1],)
        assert theirs[kept] == pytest.approx(2 * ours[kept] * (1 - ours[kept]))
    assert all(theirs[key] == pytest.approx(ours[key]) for key in ours
               if key not in lost and key[:-1] + (key[-1] + ("L0",),) not in lost)
