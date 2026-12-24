"""
The code circuits of sdim._codes. At q = 2 they are compared with stim.Circuit.generated. At q > 2
the tests check that the detectors are deterministic and that the fault distance is d.
"""
import collections
import re

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import _codes as codes
from sdim._codes import generated
from sdim.dem import DetectorErrorModel

COLOR = "color_code:memory_xyz"
SURFACE = ["surface_code:rotated_memory_z", "surface_code:rotated_memory_x",
           "surface_code:unrotated_memory_z", "surface_code:unrotated_memory_x"]
TASKS = ["repetition_code:memory", *SURFACE, COLOR]

ALL_NOISE = dict(after_clifford_depolarization=0.001, before_round_data_depolarization=0.002,
                 before_measure_flip_probability=0.003, after_reset_flip_probability=0.004)
# All four knobs together, then each alone.
NOISES = [ALL_NOISE, *({name: 0.03} for name in ALL_NOISE)]


# ------------------------------------------------------------------ against Stim at q = 2

def _merge(out, key, p):
    """Adds an independent error of probability p to those with the same symptoms."""
    old = out.get(key, 0.0)
    out[key] = old * (1 - p) + p * (1 - old)


def _sdim_errors(circuit):
    """The detector error model as {symptoms: probability}, observable k counted as num_detectors + k."""
    model = DetectorErrorModel.from_circuit(circuit).to_lines()
    errors = {}
    for mechanism in model.mechanisms:
        (effect,) = mechanism.generators
        # A line adds a uniform multiple of its vector, zero included: at q = 2 half of the time.
        _merge(errors, frozenset(effect), mechanism.probability / 2)
    return model.num_detectors, model.num_observables, errors


def _stim_errors(circuit):
    errors = {}
    for instruction in circuit.detector_error_model().flattened():
        if instruction.type == "error":
            symptoms = set()
            for t in instruction.targets_copy():
                if not t.is_separator():
                    symptoms ^= {t.val if t.is_relative_detector_id() else circuit.num_detectors + t.val}
            _merge(errors, frozenset(symptoms), instruction.args_copy()[0])
    return circuit.num_detectors, circuit.num_observables, errors


def _assert_stim(task, distance, rounds, noise):
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    theirs = stim.Circuit.generated(task, distance=distance, rounds=rounds, **noise)
    ours, info = generated(task, distance=distance, rounds=rounds, return_info=True, **noise)
    detectors, observables, errors = _sdim_errors(ours)
    stim_detectors, stim_observables, stim_errors = _stim_errors(theirs)
    assert (detectors, observables) == (stim_detectors, stim_observables)
    assert errors.keys() == stim_errors.keys()
    for symptoms, p in stim_errors.items():
        assert errors[symptoms] == pytest.approx(p, rel=1e-9)

    _, stim_info = from_stim(str(theirs), return_info=True)
    # The coordinates fix the order of the detectors.
    assert info.detector_coords == stim_info.detector_coords
    assert info.qubit_coords == stim_info.qubit_coords
    assert (ours.num_qudits, info.num_measurements) == (theirs.num_qubits, theirs.num_measurements)


@pytest.mark.parametrize("rounds", [2, 3, 4, 5])
@pytest.mark.parametrize("distance", [3, 5, 7])
@pytest.mark.parametrize("task", TASKS)
def test_error_model_is_stims(task, distance, rounds):
    _assert_stim(task, distance, rounds, ALL_NOISE)


@pytest.mark.parametrize("noise", NOISES[1:], ids=list(ALL_NOISE))
@pytest.mark.parametrize("task", TASKS)
def test_each_noise_argument_is_stims(task, noise):
    _assert_stim(task, 3, 4, noise)


@pytest.mark.parametrize("task, distance", [("repetition_code:memory", 2), (SURFACE[0], 2), (SURFACE[2], 4),
                                            (SURFACE[1], 4), (SURFACE[3], 2)])
def test_even_distance_and_one_round_are_stims(task, distance):
    _assert_stim(task, distance, 1, ALL_NOISE)


def test_to_stim_keeps_the_coordinates():
    stim = pytest.importorskip("stim")
    from sdim.stim_io import to_stim

    circuit, info = generated(SURFACE[0], distance=3, rounds=3, return_info=True)
    written = stim.Circuit(to_stim(circuit, info))
    theirs = stim.Circuit.generated(SURFACE[0], distance=3, rounds=3)
    assert written.get_detector_coordinates() == theirs.get_detector_coordinates()
    assert written.get_final_qubit_coordinates() == theirs.get_final_qubit_coordinates()


# ------------------------------------------------------------------ determinism at every q

def _tableau_values(circuit):
    """
    One noiseless tableau shot: each DETECTOR and LOGICAL_OBSERVABLE of the recorded values
    themselves, not of their differences from a reference.
    """
    results = collections.defaultdict(collections.deque)
    for result in Program(circuit).simulate(shots=1):
        results[result.qudit_index].append(result.measurement_value)
    records, values = [], []
    for op in circuit.operations:
        if op.name in ("M", "M_X", "RESET"):
            value = results[op.qudit_index].popleft()
            if op.name != "RESET":
                records.append(value)
        elif op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            terms = re.findall(r"([+-]?)rec\[-(\d+)\]", op.params["expr"])
            total = sum((-1 if sign == "-" else 1) * records[-int(back)] for sign, back in terms)
            values.append(total % circuit.dimension)
    return values, records


def _color_constants(info, rounds, q):
    """
    What each detector of the colour code adds up to in the recorded values. A detector that compares
    three rounds of a face gives half the number of the face's data qubits, mod q. The first ones
    compare two rounds, and the frame 0 round they leave out is 0. The last ones read the data: with
    one check record they give 0, and with two (rounds % 3 == 2) they are again a sum of three.
    """
    data = {c for c in info.qubit_coords.values() if (round(c[0] - c[1] / 2) + 2 * int(c[1])) % 3 != 2}
    faces = [c[:2] for c in info.detector_coords[:info.num_detectors // rounds]]
    offsets = ((1, 0), (0.5, 1), (0.5, -1), (-1, 0), (-0.5, 1), (-0.5, -1))
    halves = [sum((x + dx, y + dy) in data for dx, dy in offsets) // 2 % q for x, y in faces]
    return halves * (rounds - 1) + (halves if rounds % 3 == 2 else [0] * len(faces))


@pytest.mark.parametrize("q", [2, 3, 5, 7])
@pytest.mark.parametrize("task, rounds", [(t, r) for t in TASKS for r in ([2, 3, 4] if t == COLOR else [1, 3])])
@pytest.mark.parametrize("distance", [3, 5])
def test_detectors_are_deterministic(task, rounds, distance, q):
    circuit, info = generated(task, distance=distance, rounds=rounds, dimension=q, return_info=True)
    expected = _color_constants(info, rounds, q) if task == COLOR else [0] * info.num_detectors
    expected.append(0)
    np.random.seed(q * 100 + distance)
    seen = []
    for _ in range(3):
        values, records = _tableau_values(circuit)
        assert values == expected
        seen.append(records)
    if task != "repetition_code:memory":
        # Some checks are random, so three shots test more than one record.
        assert seen[0] != seen[1] or seen[0] != seen[2]


@pytest.mark.parametrize("q", [2, 3, 7, 65537, 2147483629])
@pytest.mark.parametrize("task", TASKS)
def test_frame_sampler_detectors_are_zero(task, q):
    circuit = generated(task, distance=3, rounds=4, dimension=q)
    _, (detectors, observables) = Program(circuit).simulate(shots=20, raw_detector_output=True)
    assert not detectors.any() and not observables.any()


@pytest.mark.parametrize("q", [3, 7, 2147483629])
@pytest.mark.parametrize("rounds", [1, 3])
@pytest.mark.parametrize("task", ["repetition_code:memory", *SURFACE])
def test_a_fault_changes_its_two_detectors_by_opposite_amounts(task, rounds, q):
    # What a matching decoder relies on. The colour code is not matchable: a fault in one of its
    # measurements changes three detectors by the same amount.
    for noise in ("before_measure_flip_probability", "before_round_data_depolarization",
                  "after_reset_flip_probability"):
        circuit = generated(task, distance=3, rounds=rounds, dimension=q, **{noise: 0.01})
        model = DetectorErrorModel.from_circuit(circuit)
        pairs = 0
        for mechanism in model.mechanisms:
            for generator in mechanism.generators:
                values = [v for target, v in generator.items() if target < model.num_detectors]
                if len(values) == 2:
                    pairs += 1
                    assert sum(values) % q == 0, (noise, generator)
        assert pairs


# ------------------------------------------------------------------ fault distance

def _faults(model):
    """Every non-zero multiple of every line of a model: (detector vectors, observable values)."""
    q = model.dimension
    lines = [m.generators[0] for m in model.to_lines().mechanisms if m.probability]
    detectors = np.zeros((len(lines), model.num_detectors), dtype=np.int64)
    observables = np.zeros(len(lines), dtype=np.int64)
    for i, line in enumerate(lines):
        for target, value in line.items():
            if target < model.num_detectors:
                detectors[i, target] = value
            else:
                observables[i] = value
    powers = np.arange(1, q)[:, None]
    return ((detectors[None] * powers[:, :, None] % q).reshape(-1, model.num_detectors),
            (observables[None] * powers % q).reshape(-1))


def _sums(q, a, b):
    """The distinct sums x + y mod q of a row x of a and a row y of b."""
    out = [np.unique((a + row) % q, axis=0) for row in b]
    return np.unique(np.concatenate(out), axis=0)


def _has_logical(q, a, b):
    """Whether x + y flips the observable and no detector, for some row x of a and row y of b."""
    negated = (q - b) % q    # not -b: the rows are uint8
    both = np.unique(np.concatenate([a, negated]), axis=0)
    syndromes, counts = np.unique(both[:, :-1], axis=0, return_counts=True)
    # Two observable values at one syndrome: the difference of the two fault sets is logical.
    return bool((counts > 1).any())


def _rows(circuit, rng):
    """
    The single faults as rows (sketch of the detectors, observable), with the empty fault. The sketch
    is 40 random linear functions of the detectors, so sums of rows are the rows of sums of faults.
    """
    model = DetectorErrorModel.from_circuit(circuit)
    q = model.dimension
    detectors, observables = _faults(model)
    sketch = detectors @ rng.integers(0, q, (model.num_detectors, 40)) % q
    rows = np.concatenate([sketch, observables[:, None]], axis=1).astype(np.uint8)
    return np.unique(np.concatenate([rows, np.zeros((1, 41), np.uint8)]), axis=0)


@pytest.mark.parametrize("q", [3, 5, 7])
@pytest.mark.parametrize("task", ["repetition_code:memory", *SURFACE])
def test_no_logical_fault_below_three(task, q):
    circuit = generated(task, distance=3, rounds=3, dimension=q, **ALL_NOISE)
    single = _rows(circuit, np.random.default_rng(q))
    # Two faults with one syndrome and two observable values would be a logical of weight <= 2.
    assert not _has_logical(q, single, single)


@pytest.mark.parametrize("task", ["repetition_code:memory", SURFACE[0], SURFACE[1]])
def test_no_logical_fault_below_five(task):
    circuit = generated(task, distance=5, rounds=1, dimension=3, **ALL_NOISE)
    single = _rows(circuit, np.random.default_rng(5))
    pairs = _sums(3, single, single)
    assert not _has_logical(3, pairs, pairs)


@pytest.mark.parametrize("q", [3, 5, 7])
@pytest.mark.parametrize("task", ["repetition_code:memory", *SURFACE, COLOR])
def test_data_errors_give_a_logical_fault_of_weight_three(task, q):
    # Data errors alone already make a logical of weight d, so the distance of the circuit is at most d.
    circuit = generated(task, distance=3, rounds=2, dimension=q, before_round_data_depolarization=0.01)
    single = _rows(circuit, np.random.default_rng(q))
    assert _has_logical(q, _sums(q, single, single), single)


def test_data_errors_give_a_logical_fault_of_weight_five():
    circuit = generated(SURFACE[0], distance=5, rounds=1, dimension=3, before_round_data_depolarization=0.01)
    single = _rows(circuit, np.random.default_rng(1))
    pairs = _sums(3, single, single)
    assert _has_logical(3, _sums(3, pairs, single), pairs)


@pytest.mark.parametrize("q", [2, 3])
def test_colour_code_circuit_faults_are_as_in_stim(q):
    # One measure qubit per face lets errors on it spread along the face, so the circuit's fault
    # distance is below d, in Stim's circuit too: 2 at d = 3 and 3 at d = 5.
    rng = np.random.default_rng(q)
    small = _rows(generated(COLOR, distance=3, rounds=3, dimension=q, **ALL_NOISE), rng)
    assert _has_logical(q, small, small)
    single = _rows(generated(COLOR, distance=5, rounds=3, dimension=q, **ALL_NOISE), rng)
    assert not _has_logical(q, single, single)
    assert _has_logical(q, _sums(q, single, single), single)


# ------------------------------------------------------------------ noise and arguments

def test_noise_gates_at_odd_q():
    circuit = generated(SURFACE[1], distance=3, rounds=2, dimension=3, **ALL_NOISE)
    kinds = collections.Counter((op.name, op.params.get("noise_channel"), op.params.get("prob"))
                                for op in circuit.operations if op.name in ("N1", "N2"))
    assert set(kinds) == {("N1", "d", 0.001), ("N2", None, 0.001), ("N1", "d", 0.002), ("N1", "f", 0.003),
                          ("N1", "p", 0.003), ("N1", "f", 0.004), ("N1", "p", 0.004)}
    assert not any(op.name in ("N1", "N2") for op in generated(SURFACE[1], distance=3, rounds=2).operations)


@pytest.mark.parametrize("arguments, message", [
    (dict(code_task="surface_code:rotated", distance=3, rounds=1), "unknown code task"),
    (dict(code_task=SURFACE[0], distance=1, rounds=1), "at least 2"),
    (dict(code_task=SURFACE[0], distance=3, rounds=0), "at least 1 rounds"),
    (dict(code_task=COLOR, distance=4, rounds=2), "odd distance"),
    (dict(code_task=COLOR, distance=3, rounds=1), "at least 2 rounds"),
    (dict(code_task=SURFACE[0], distance=3, rounds=1, dimension=4), "prime"),
    (dict(code_task=SURFACE[0], distance=3, rounds=1, after_reset_flip_probability=1.5), r"in \[0, 1\]"),
])
def test_refused_arguments(arguments, message):
    task = arguments.pop("code_task")
    with pytest.raises(ValueError, match=message):
        generated(task, **arguments)


@pytest.mark.parametrize("name", ["distance", "rounds", "dimension"])
@pytest.mark.parametrize("value", [3.7, 3.0, "3"])
def test_integer_arguments_are_not_rounded(name, value):
    arguments = dict(distance=3, rounds=3, dimension=3)
    arguments[name] = value
    with pytest.raises(TypeError):
        generated(SURFACE[0], **arguments)


@pytest.mark.parametrize("name, value", [("distance", True), ("rounds", True), ("dimension", True),
                                         *((name, value) for name in ALL_NOISE
                                           for value in (True, np.False_, np.array(True)))])
def test_bools_are_refused(name, value):
    arguments = dict(distance=3, rounds=3, dimension=3)
    arguments[name] = value
    with pytest.raises(ValueError, match=name):
        generated(SURFACE[0], **arguments)


@pytest.mark.parametrize("value", [[0.1], (0.1, 0.2), np.array([0.1]), np.array([0.1, 0.2])])
@pytest.mark.parametrize("name", ALL_NOISE)
def test_a_list_or_array_probability_is_refused_by_name(name, value):
    with pytest.raises(TypeError, match=name):
        generated(SURFACE[0], distance=3, rounds=3, **{name: value})


@pytest.mark.parametrize("value", [1, np.float32(0.5), np.array(0.5)])
def test_a_number_of_another_type_is_a_probability(value):
    generated(SURFACE[0], distance=3, rounds=3, after_clifford_depolarization=value)


@pytest.mark.parametrize("task", TASKS)
def test_the_result_is_a_circuit(task):
    circuit, info = generated(task, distance=3, rounds=3, dimension=5, return_info=True, **ALL_NOISE)
    assert type(circuit) is Circuit and circuit.dimension == 5
    names = collections.Counter(op.name for op in circuit.operations)
    assert names["DETECTOR"] == info.num_detectors == len(info.detector_coords)
    assert names["M"] + names["M_X"] == info.num_measurements
    assert names["LOGICAL_OBSERVABLE"] == info.num_observables == 1


# ------------------------------------------------------------------ rounds kept as a loop

def _instructions(circuit):
    return [(op.name, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


@pytest.mark.parametrize("q", [2, 3, 5, 7, 2147483629])
@pytest.mark.parametrize("task", TASKS)
def test_the_loop_reads_as_the_rounds_written_out(task, q, monkeypatch):
    def written(self, one_round, times):
        for _ in range(times):
            one_round()

    for rounds in (2, 3, 4, 5):
        arguments = dict(distance=3, rounds=rounds, dimension=q, **ALL_NOISE)
        looped = generated(task, **arguments)
        with monkeypatch.context() as patched:
            patched.setattr(codes._Builder, "repeat", written)
            unrolled = generated(task, **arguments)
        assert _instructions(looped) == _instructions(unrolled)


def test_the_rounds_are_kept_as_a_loop():
    short, long = (generated(SURFACE[0], distance=5, rounds=rounds).__dict__["operations"] for rounds in (10, 10**6))
    assert short.folded and long.folded
    assert len(short.rows) == len(long.rows)
