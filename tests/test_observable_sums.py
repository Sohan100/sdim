"""Observables of joined circuits: a Stim index is one observable, for everything that reads the circuit."""

import copy
import importlib
import pickle
import random
import re
import subprocess
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _circuit_pickle, _observable_sums, _streams, circuit_io, magic
from sdim import circuit as _circuit
from sdim.dem import DetectorErrorModel
from sdim.magic import scale_noise
from sdim.program import _linear_form, _resolve_record_references
from sdim.stim_io import from_stim, to_stim
from tests.test_observable_parts import _switch_on

QS = [2, 3, 257]


def build(name: str, q: int = 2) -> Circuit:
    """A and B, from text, add their one record to L0 and L1. S is built by hand and has one observable."""
    if name in "AB":
        return from_stim(f"M 0\nOBSERVABLE_INCLUDE({'AB'.index(name)}) rec[-1]", q)
    circuit = Circuit(1, q)
    circuit.add_gate("M", 0)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


def columns_of(circuits: list) -> list:
    """The records of each observable, counted from the start."""
    seen, found = 0, []
    for circuit in _observable_sums.added_up(circuits):
        for op in circuit.copy().operations:
            seen += op.name in ("M", "M_X")
            if op.name == "LOGICAL_OBSERVABLE":
                source, records = _resolve_record_references(op.params["expr"], seen, "observable")
                found.append(sorted(records[j] for j in _linear_form(source, int(circuit.dimension))[1]))
    return found


def columns(circuit: Circuit) -> list:
    return columns_of([circuit])


JOINS = {"A * 3": [[0, 1, 2]], "A * 2 + B": [[0, 1], [2]], "(A + B) * 2": [[0, 2], [1, 3]], "B + A": [[1], [0]],
         "S * 2": [[0], [1]], "A + S": [[0], [1]], "S + A": [[0], [1]], "A + S + A": [[0, 2], [1]],
         "A + (S + A)": [[0, 2], [1]], "(A + S) * 2": [[0, 2], [1], [3]], "A + S + A + S": [[0, 2], [1], [3]],
         "A + S + B": [[0], [1], [2]], "A + (S + B)": [[0], [1], [2]], "S * 2 + A + A": [[0], [1], [2, 3]],
         "(A * 2 + S) * 2 + B": [[0, 1, 3, 4], [2], [5], [6]]}


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("listed", (False, True))
@pytest.mark.parametrize("joined", JOINS)
def test_an_index_is_one_observable_and_others_are_new(joined, listed, q):
    circuits = {name: build(name, q) for name in "ABS"}
    if listed:
        for circuit in circuits.values():
            assert circuit.operations
    circuit = eval(joined, circuits)
    for same in (circuit, circuit.copy(), copy.deepcopy(circuit), pickle.loads(pickle.dumps(circuit))):
        assert columns(same) == JOINS[joined]
        assert columns(same + build("A", q)) == columns(circuit + build("A", q))
        assert DetectorErrorModel.from_circuit(same).num_observables == len(JOINS[joined])
        assert Program(same).sample_detectors(2)[1].shape == (2, len(JOINS[joined]))
    if "+" in joined and "(" not in joined:
        first, *rest = [eval(part, circuits) for part in joined.split(" + ")]
        total = first.copy()
        for part in rest:
            total += part
        assert columns(total) == JOINS[joined]


def test_a_program_merges_the_observables_of_its_circuits():
    for names in ("AA", "AB", "BA", "ASA", "SAA", "ASBSA"):
        program, joined = Program(build(names[0])), build(names[0])
        for name in names[1:]:
            program.append_circuit(build(name))
            joined += build(name)
        assert columns_of(program.circuits) == columns(joined), names
        for shape in (program, pickle.loads(pickle.dumps(program))):
            assert shape.sample_detectors(3)[1].shape[1] == len(columns(joined))


def test_two_unread_texts_with_the_same_index_are_added_up():
    circuits = [build("A"), build("A")]
    first, last = _observable_sums.added_up(circuits)
    assert first is not circuits[0] and last is not circuits[1]
    assert columns_of([first, last]) == [[0, 1]]


@pytest.mark.parametrize("q", QS)
def test_an_unread_replacement_shares_an_observable_on_the_first_call(q):
    program = Program(build("A", q))
    program.append_circuit(build("B", q))
    program.circuits[1] = build("A", q)
    for _ in range(2):
        assert program.sample_detectors(3)[1].shape == (3, 1)


@pytest.mark.parametrize("q", QS)
def test_a_converter_combines_the_records_of_two_unread_texts(q):
    from sdim._m2d import compile_m2d_converter

    program = Program(build("A", q))
    program.circuits.append(build("A", q))
    converter = compile_m2d_converter(program, skip_reference_sample=True)
    _, observables = converter.convert(np.array([[1, 0], [0, 1], [1, 1]]))
    assert observables.tolist() == [[1], [1], [2 % q]]


def test_circuits_without_a_common_index_are_left_alone():
    circuits = [build("S"), build("A"), build("S")]
    assert _observable_sums.added_up(circuits) is circuits
    joined = build("S") + build("B") + build("S") * 3
    assert _observable_sums.one_added_up(joined) is joined


def test_a_repeated_circuit_keeps_its_loop():
    piece = from_stim("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    circuit = piece * 1000 * 50
    made = _observable_sums.one_added_up(circuit)
    if hasattr(circuit.__dict__["operations"], "rows"):         # without the extension it is a list
        assert max(len(c.__dict__["operations"].rows) >> 5 for c in (circuit, made)) < 20
    assert [len(x) for x in columns(piece * 1000 + piece)] == [1001]


# Edits after a join.


def test_an_index_stays_with_its_instruction():
    circuit = from_stim("M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]")
    del circuit.operations[-2]                              # L0 goes, L1 stays
    assert columns(circuit + from_stim("M 0\nOBSERVABLE_INCLUDE(1) rec[-1]")) == [[0, 2], []]
    circuit = build("A")
    circuit.operations.insert(0, build("S").operations[0])
    circuit.operations.insert(1, build("S").operations[1])  # a new observable in front
    assert columns(circuit + build("A")) == [[0], [1, 2]]
    circuit = build("A")
    circuit.operations = build("S").operations              # another list
    assert columns(circuit + build("A")) == [[0], [1]]


def test_edits_after_a_join_are_seen():
    circuit = build("A") * 2 + build("A")
    program = Program(circuit)
    assert program.sample_detectors(2)[1].shape[1] == 1
    circuit.add_gate("M", 0)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    assert columns(circuit) == [[0, 1, 2], [3]]
    assert program.sample_detectors(2)[1].shape[1] == 2
    circuit.operations.pop()
    assert program.sample_detectors(2)[1].shape[1] == 1
    circuit.operations[-2].params["expr"] = "0*rec[-1]"
    assert columns(circuit) == [[0, 1]]
    program.append_circuit(build("A") + build("B"))
    assert columns_of(program.circuits) == [[0, 1, 4], [5]]
    assert program.sample_detectors(2)[1].shape[1] == 2
    listed = Circuit(1, 2, (build("A") * 2 + build("S")).operations)
    assert columns(listed) == [[0, 1], [2]]
    assert columns(Circuit.from_operation_list((build("A") * 2).operations, 1, 2)) == [[0, 1]]


def test_the_lines_of_each_copy_stay_in_the_list():
    circuit = build("A") * 2 + build("S")
    lines = [(op.name, op.gate_id, op.params) for op in circuit.operations if op.name == "LOGICAL_OBSERVABLE"]
    assert lines == [("LOGICAL_OBSERVABLE", 20, {"expr": "rec[-1]"})] * 3
    before = str(circuit)
    assert columns(circuit) == [[0, 1], [2]] and str(circuit) == before


def test_an_old_pickle_has_new_observables():
    old = build("A")
    for op in old.operations:
        if hasattr(op, "_stim_index"):
            del op._stim_index
    old = pickle.loads(pickle.dumps(old))
    assert columns(old + build("A")) == [[0], [1]] and columns(old * 2) == [[0], [1]]


def test_noise_and_text_keep_the_indices(tmp_path):
    circuit = from_stim("X_ERROR(0.1) 0\nM(0.1) 0\nOBSERVABLE_INCLUDE(1) rec[-1]")
    for made in (circuit.without_noise(), magic.without_noise(circuit), magic.scale_noise(circuit, 0.001)):
        assert columns(made * 2) == [[], [0, 1]]
    assert columns(from_stim(to_stim(circuit * 2)) * 2) == [[], [0, 1, 2, 3]]


def test_a_program_that_was_merged_draws_on_as_before():
    """The merged circuits share the caches and the random streams with the Program."""
    text = "X_ERROR(0.25) 0\nM 0\nREPEAT 3 {\nM 0\n}\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    joined, written = Program(from_stim(text) * 3), Program(from_stim(text * 3))
    split = Program(from_stim(text))
    split.append_circuit(from_stim(text) * 2)
    rows = []
    for program in (joined, written, split):
        random.seed(3)
        np.random.seed(3)
        found = [np.asarray(x) for _ in range(3) for x in program.sample_detectors(200)[:2]]
        found.append(program.sample_measurements(70))
        found += [np.concatenate(x) for x in zip(*program.iter_detectors(100, chunk_size=33))]
        found += list(program.iter_measurements(64, chunk_size=64))
        rows.append(found)
    assert rows[0][1].shape[1] == 1
    for other in rows[1:]:
        assert all(np.array_equal(a, b) for a, b in zip(rows[0], other, strict=True))


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("stream", [None, "events", "chain"])
@pytest.mark.parametrize("method", ["frame", "dem"])
def test_every_way_of_sampling_adds_the_lines_up(stream, method, q, monkeypatch):
    """Flat joins, loops and lists, at the first call and later ones, for few and many shots."""
    if stream:
        _switch_on(monkeypatch, stream)
    text = "X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\nR 0\n"

    def flat():
        total = from_stim(text, q)
        total += from_stim(text, q)
        total += from_stim(text, q)
        return total

    def listed():
        circuit = flat()
        assert circuit.operations
        return circuit

    def apart():
        program = Program(from_stim(text, q))
        program.append_circuit(from_stim(text, q))
        program.append_circuit(from_stim(text, q))
        return program

    ways = [lambda: Program(from_stim(text * 3, q)), lambda: Program(flat()), lambda: Program(listed()),
            lambda: Program(from_stim(text, q) + from_stim(text, q) + from_stim(text, q)),
            lambda: Program(from_stim(text, q) * 3), apart]
    for shots in (1, 3, 64, 300):
        found = []
        for way in ways:
            program = way()
            random.seed(1)
            np.random.seed(1)
            rows = [np.asarray(x) for _ in range(3) for x in program.sample_detectors(shots, method=method)[:2]]
            rows += [np.concatenate(x) for x in zip(*program.iter_detectors(shots, method=method))]
            rows.append(program.sample_measurements(shots))
            found.append(rows)
        assert found[0][1].shape == (shots, 1)
        for rows in found[1:]:
            assert all(np.array_equal(a, b) for a, b in zip(found[0], rows, strict=True)), shots


# Every public function that takes a circuit gives for a joined circuit what it gives for the text written out.

CLIFFORD = ("R 0 1\nX_ERROR(0.125) 0 1\nM 0\nMX 2\nTICK\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-2]\n"
            "M 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nTICK\n")
OUTPUT = "R 0 1\nX_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
T_GATES = ("R 0 1\nH 1\nT 1\nT_DAG 1\nH 1\nX_ERROR(0.125) 0 1\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-1]\n"
           "M 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n")


def arrays(*values) -> list:
    return [np.asarray(v).tolist() for v in values]


def seeded(call):
    random.seed(4)
    np.random.seed(4)
    return call()


def text_of(value) -> str:
    return re.sub(r"0x[0-9a-f]+|@\d+|operation \d+", "", value if isinstance(value, str) else repr(value))


def simulated(circuit):
    return text_of(Program(circuit).simulate(shots=20)[1])


def written(circuit, tmp_path) -> list:
    from sdim.circuit_io import read_circuit, write_circuit
    path = write_circuit(circuit, output_file="made.chp", directory=str(tmp_path))
    return columns(read_circuit(path or str(tmp_path / "made.chp")))


def dems(module):
    # Without the places of the noise, which the lines of the copies move.
    return lambda c, path: text_of(str(importlib.import_module(module).DetectorErrorModel.from_circuit(c)))


def segment(circuit, path):
    from sdim.port import Consume, compile_segment
    made = compile_segment(circuit, Consume(detectors=True, observables=True))
    return made.num_detectors, made.num_observables


def attempts(circuit, path):
    from sdim import attempts as module
    try:
        made = module.compile(circuit, [0] * 3)
    except ValueError as error:
        return type(error).__name__
    return type(made).__name__, getattr(made, "num_observables", None)


def corrected(circuit, path):
    loop = magic.compile_loop(circuit, seed=3)
    return loop.num_detectors, loop.num_observables


def events(circuit, path):
    return arrays(*seeded(lambda: Program(circuit).sample_detectors(100, dtype="auto"))[:2])


ENTRIES = {
    "program.Program": lambda c, path: seeded(lambda: simulated(c)),
    "program.Program.append_circuit": events,
    "circuit_io.write_circuit": written,
    "dem.DetectorErrorModel.from_circuit": dems("sdim.dem"),
    "dem_legacy.DetectorErrorModel.from_circuit": dems("sdim.dem_legacy"),
    "dem.compile_unit_responses": lambda c, path: text_of(
        importlib.import_module("sdim.dem").compile_unit_responses(c).num_observables),
    "stim_io.to_stim": lambda c, path: to_stim(c),
    "wide.compile_sampler": lambda c, path: arrays(*importlib.import_module("sdim.wide").compile_sampler(
        c, dimension=int(c.dimension), seed=5).sample(200)),
    "port.compile_segment": segment,
    "attempts.compile": attempts,
    "attempts.compile_attempts": attempts,
    "magic.absorbed_faults": lambda c, path: text_of(magic.absorbed_faults(c)),
    "magic.canonical_report": lambda c, path: text_of(magic.canonical_report(c)),
    "magic.analyze": lambda c, path: (magic.analyze(c).num_detectors, magic.analyze(c).num_observables),
    "magic.compile_sampler": lambda c, path: arrays(*magic.compile_sampler(c, seed=5).sample(200)),
    "magic.model": lambda c, path: arrays(*magic.model(c).compile_sampler(seed=5).sample(200)),
    "magic.operator_model": lambda c, path: magic.CliffordCorrector(
        magic.operator_model(c), "optimal").num_observables,
    "magic.compile_loop": corrected,
    "magic.MagicLoop": corrected,
    "magic.CliffordCorrector": lambda c, path: magic.CliffordCorrector(c, "optimal").num_observables,
    "magic.to_dem": lambda c, path: text_of(str(magic.to_dem(c))),
    "magic.xdem_from_circuit": lambda c, path: text_of(str(magic.xdem_from_circuit(c))),
    "magic.detector_error_model": lambda c, path: text_of(str(magic.detector_error_model(c))),
    "magic.detector_error_model_text": lambda c, path: text_of(str(magic.detector_error_model_text(c))),
    "magic.detector_error_model_with_reject": lambda c, path: text_of(str(magic.detector_error_model_with_reject(c))),
    "magic.erasure_lines": lambda c, path: text_of(magic.erasure_lines(c)),
    "magic.pattern_lines": lambda c, path: text_of(magic.pattern_lines(c)),
    "magic.postselected_logical_error_rate": lambda c, path: text_of(
        magic.postselected_logical_error_rate(c, p=None, shots=2000)),
}
# What needs an output qudit, on circuits that leave one.
OUTPUTS = {
    "magic.compile_fidelity": lambda c: magic.compile_fidelity(c, [1]).num_observables,
    "magic.OutputFidelity": lambda c: magic.OutputFidelity(c, [1]).num_observables,
    "magic.output_state": lambda c: text_of(magic.output_state(c, [1])),
}
# These don't read observables, or give a circuit back whose instructions keep their indices.
OTHERS = {"circuit.has_gate", "circuit.operations_of", "circuit_io.circuit_to_cirq_circuit", "circuit_io.cirq_statevector_from_circuit",
          "circuit_io.Snapshot", "examples.example_stages", "magic.without_noise", "magic.scale_noise", "magic.extract_frame",
          "magic.output_candidates", "magic.output_is_deterministic"}
# `source`, `program` or `circuit` is something else here.
NOT_CIRCUITS = {"attempts.sample_until_accept", "dem.ErrorMechanism", "dem.NoiseLocation", "dem_chain.ChainWalk.from_core",
                "frame_events.event_frame", "frame_packed.native_setup", "magic.CliffordRecord", "magic.LineForm",
                "magic.ErrorMechanism", "port.Result", "port.Segment"}


# Prints module.name of every public function of sdim with an argument that can be a circuit, under its first name.
PUBLIC = """
import importlib, inspect, pkgutil, sdim
found = {}
for info in pkgutil.iter_modules(sdim.__path__):
    if info.name.startswith("_"):
        continue
    try:
        module = importlib.import_module(f"sdim.{info.name}")
    except ImportError:
        continue                        # an optional dependency
    for name in dir(module):            # also the names that load when they are read
        value = getattr(module, name, None)
        home = str(getattr(value, "__module__", ""))
        if name.startswith("_") or not callable(value) or not home.startswith("sdim") or home.startswith("sdim._observable"):
            continue
        items = [(name, value)]
        if inspect.isclass(value):
            items += [(f"{name}.{k}", getattr(value, k, None)) for k, v in vars(value).items()
                      if not k.startswith("_") and (callable(v) or isinstance(v, (classmethod, staticmethod)))]
        for full, call in items:
            try:
                names = set(inspect.signature(call).parameters)
            except (TypeError, ValueError):
                continue
            if names & {"circuit", "circuits", "source", "template", "consumer", "producer", "program"}:
                home = home.removeprefix("sdim.")
                # Private modules are reached under the public name.
                found.setdefault((home, full), f"{info.name if home.startswith('_') else home}.{full}")
print(*sorted(set(found.values())))
"""


def test_the_table_has_every_public_function_that_takes_a_circuit():
    known = set(ENTRIES) | set(OUTPUTS) | OTHERS | NOT_CIRCUITS
    # In a process of its own, since an import of sdim.frame_chain switches a sampler on.
    out = subprocess.run([sys.executable, "-c", PUBLIC], check=True, capture_output=True, text=True, timeout=300).stdout
    assert "dem.compile_unit_responses" in out.split() and set(out.split()) <= known


@pytest.mark.parametrize("listed", (False, True))
@pytest.mark.parametrize("q", QS)
def test_a_snapshot_keeps_the_indices(q, listed):
    text = "R 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]\n"
    circuit = from_stim(text, q) + from_stim(text, q)
    if listed:
        assert circuit.operations
    found = [op._stim_index for op in circuit_io.Snapshot(circuit).circuit().operations if op.name == "LOGICAL_OBSERVABLE"]
    assert found == [0, 1, 0, 1]


def answer(call, circuit, *more):
    """What a call gives, or the name of its error."""
    try:
        return "value", call(circuit, *more)
    except (ValueError, NotImplementedError) as error:
        return type(error).__name__, re.sub(r"\d+", "", str(error))


def chains(text: str, q: int) -> list:
    """The same three copies, joined in several ways."""
    one = from_stim(text, q)
    grown = one.copy()
    grown += one
    grown += one
    listed = Circuit(one.num_qudits, q, list((one * 3).operations))
    return [one * 3, one + one + one, one + one * 2, grown, listed, pickle.loads(pickle.dumps(one * 3))]


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("text", [CLIFFORD, T_GATES], ids=["clifford", "t"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_every_reader_adds_the_lines_up(entry, text, q, tmp_path):
    if entry == "magic.detector_error_model" and q == 2:
        pytest.importorskip("stim")
    expected = answer(ENTRIES[entry], from_stim(text * 3, q), tmp_path)
    if entry not in ("attempts.compile", "attempts.compile_attempts") and text is CLIFFORD and expected[0] != "value":
        assert q != 2, expected
    for circuit in chains(text, q):
        assert answer(ENTRIES[entry], circuit, tmp_path) == expected


@pytest.mark.parametrize("entry", OUTPUTS)
def test_the_functions_of_an_output_add_the_lines_up(entry):
    expected = answer(OUTPUTS[entry], from_stim(OUTPUT * 3))
    assert expected[0] == "value"
    for circuit in chains(OUTPUT, 2):
        assert answer(OUTPUTS[entry], circuit) == expected


def shots(circuit, path, **options):
    from sdim._shots import sample_to_file
    seeded(lambda: sample_to_file(circuit, 64, path / "made", format="01", **options))
    return (path / "made").read_bytes()


def converted(circuit, path):
    from sdim._m2d import compile_m2d_converter
    made = seeded(lambda: compile_m2d_converter(circuit))
    return made.num_detectors, made.num_observables


def feedback(circuit, path):
    from sdim import _feedback_rewrite
    return text_of(str(_feedback_rewrite.detector_error_model(circuit)))


def internal(module: str, call):
    return lambda c, path: call(importlib.import_module(f"sdim.{module}"), c)


def flips(circuit, path):
    from sdim._flip_simulator import FlipSimulator
    made = FlipSimulator(batch_size=64, num_qubits=3, seed=5, dimension=int(circuit.dimension))
    made.do(circuit)
    made.do(circuit)        # its lines are new observables
    return made.num_observables, made.num_detectors, *arrays(made.get_observable_flips(), made.get_detector_flips())


INTERNAL = {
    "loops": internal("_loop_text", lambda m, c: columns(from_stim(m.to_stim_loops(c))) if c.dimension == 2 else None),
    "regions": internal("_regions", lambda m, c: text_of(dict(m.detecting_regions(c, ignore_anticommutation_errors=True)))),
    "diagram": internal("_diagrams", lambda m, c: m.circuit_text(c)),
    "svg": internal("_diagrams", lambda m, c: m.circuit_svg(c)),
    "shots": lambda c, path: shots(c, path, append_observables=True),
    "feedback": feedback,
    "converter": converted,
    "values": internal("_gate_facts", lambda m, c: text_of(m.reference_values(c))),
    "missing": internal("_fixed_records", lambda m, c: columns(m.missing_detectors(c))),
    "flips": flips,
    "reversed": internal("_time_reverse", lambda m, c: columns(m.time_reversed_for_flows(c)[0])),
    "steps": internal("_diagram_stepper", lambda m, c: m.stepper_html(c)),
    "generators": internal("_circuit_utilities", lambda m, c: columns(m.expand_to_generators(c))),
    "declared": internal("_fixed_records", lambda m, c: m.declared_detectors(c)),
}


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("entry", INTERNAL)
def test_the_internal_readers_add_the_lines_up(entry, q, tmp_path):
    expected = answer(INTERNAL[entry], from_stim(CLIFFORD * 3, q), tmp_path)
    assert expected[0] == "value" or entry == "missing", expected
    for circuit in chains(CLIFFORD, q):
        assert answer(INTERNAL[entry], circuit, tmp_path) == expected


def test_a_reader_that_was_not_changed_refuses():
    from sdim.program import Program as Frame
    circuit = build("A") * 2
    with pytest.raises(ValueError, match="an observable in common"):
        _observable_sums.refuse([circuit], "a reader")
    with pytest.raises(ValueError, match="an observable in common"):
        Frame._build_ir([circuit], 1, sample_noise=False)
    _observable_sums.refuse([build("A") + build("S")], "a reader")


# Random chains against a small model of the rule.


def random_chain(rng: random.Random, q: int, depth: int) -> tuple:
    """(circuit, model): the model lists, record by record, what is written: a record or (index or None, records)."""
    if not depth or rng.random() < 0.3:
        name = rng.choice("AABS")
        lines = {"A": [(0,)], "B": [(0, "empty"), (1,)], "S": [(None,)]}[name]
        return build(name, q), ["M", *[(line[0], () if len(line) > 1 else (-1,)) for line in lines]]
    circuit, model = random_chain(rng, q, depth - 1)
    if rng.random() < 0.4:
        n = rng.randint(1, 4)
        if rng.random() < 0.5:
            return circuit * n, model * n
        circuit = circuit.copy()
        circuit *= n
        return circuit, model * n
    other, more = random_chain(rng, q, depth - 1)
    if rng.random() < 0.2:
        other = pickle.loads(pickle.dumps(other))
    if rng.random() < 0.2:
        assert other.operations is not None
    if rng.random() < 0.5:
        return circuit + other, model + more
    circuit = circuit.copy()
    circuit += other
    return circuit, model + more


def model_columns(model: list) -> list:
    seen, found, places = 0, [], {}
    for item in model:
        if item == "M":
            seen += 1
            continue
        index, records = item
        if index is None or index not in places:
            if index is not None:
                places[index] = len(found)
            found.append([])
            place = len(found) - 1
        else:
            place = places[index]
        found[place] += [seen + k for k in records]
    return found


@pytest.mark.parametrize("q", QS)
def test_random_chains(q):
    rng = random.Random(q)
    for _ in range(60):
        circuit, model = random_chain(rng, q, 4)
        assert columns(circuit) == model_columns(model)


LONG = ("M 0\nREPEAT 40000 {\nX_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\n}\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
        "OBSERVABLE_INCLUDE(3) rec[-2]\n")


@pytest.mark.parametrize("q", (2, 5))
@pytest.mark.parametrize("change", ("pickle", "deepcopy", "copy", "scale_noise", "without_noise"))
@pytest.mark.parametrize("rounds", (3, 60, 40000))
def test_circuits_with_loops_keep_the_indices(rounds, q, change):
    """The rows of a circuit with loops are pickled and changed without its instructions."""
    def noise(p):
        return from_stim(LONG.replace("0.1", str(p)).replace("40000", str(rounds)), q)
    made = {"pickle": lambda c: pickle.loads(pickle.dumps(c)), "deepcopy": copy.deepcopy, "copy": copy.copy,
            "scale_noise": lambda c: scale_noise(c, 0.05, 0.1), "without_noise": lambda c: c.without_noise()}[change]
    one, other = made(noise(0.1)), noise(0.1)
    for circuit in one + other, other + one, one * 2:
        assert _observable_sums.repeat([circuit])
        rows = Program(circuit.without_noise()).sample_detectors(2)
        assert rows[0].shape == (2, 2 * rounds) and rows[1].shape == (2, 4)
    assert pickle.loads(pickle.dumps(one + other)) == one + other
    found = [(one, 1), (other, 1)]
    if rounds < 100:        # observables in the body of a loop
        looped, expected = made(noise(0.1) * 3), noise(0.1) * 3
        assert columns(looped + other) == columns(expected + other)
        found.append((looped, 3))
    for circuit, times in found:
        assert [op._stim_index for op in circuit.operations if op.gate_id == 20] == [0, 1, 2, 3] * times


@pytest.mark.parametrize("row, number", ((0, 1), (-1, -1)))
def test_a_pickle_with_an_index_at_another_gate_or_below_0_is_refused(row, number):
    circuit = from_stim(LONG)
    form = _circuit_pickle.form_of(circuit.__dict__["operations"])
    assert form is not None and _circuit_pickle.store_of(form, 2) is not None
    rows = np.frombuffer(form[1], dtype=np.dtype(_circuit._ROW_TYPE).newbyteorder("<")).copy()
    rows["body"][row] = number
    with pytest.raises(ValueError, match="index of another gate"):
        _circuit_pickle.store_of((form[0], rows.tobytes(), *form[2:]), 2)


@pytest.mark.parametrize("events", ("0", "1"))
@pytest.mark.parametrize("shots", (1, 3, 200))
def test_a_program_sees_each_further_round_of_its_circuit(shots, events, monkeypatch):
    """+= raises the count of a loop that is there already, which changes no other row."""
    monkeypatch.setattr(_streams, "EVENTS", events == "1")
    text = "R 0\nX_ERROR(1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    whole, one = from_stim(text), from_stim(text)
    program = Program(whole)
    for rounds in range(1, 7):
        found = program.sample_detectors(shots)
        assert found[0].shape == (shots, rounds) and (found[1] == rounds % 2).all()
        whole += one
