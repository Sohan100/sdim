"""With tags on, a .chp file keeps the tag of every gate that takes one, and with tags off nothing changes."""
import pytest

import sdim.gatedata as gatedata
from sdim import Circuit, _backend, circuit_io, read_circuit, write_circuit

TAGS = ('a b', 'say "hi"', 'x]y', 'tag="q" # \\ é', '[', '')


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    for name in ("_TAGS", "_SWEEP_VALUES", "_IDENTITY_ERRORS", "_OBSERVABLE_PARTS"):
        monkeypatch.setattr(gatedata, name, True)


def _calls(q):
    """{gate name: (args, kwargs)} of one add_gate call for every gate that q allows."""
    calls = {}
    for name, gate in Circuit(3, q).gate_data.gateMap.items():
        calls[name] = ((0, 1) if gate.arg_count == 2 else (0,), {})
    calls.update({
        "N1": ((0,), {"prob": 0.1}), "N2": ((0, 1), {"prob": 0.1}), "MUL": ((0,), {"a": 1}),
        "TICK": ((), {}), "DETECTOR": ((), {"expr": "rec[-1]"}), "LOGICAL_OBSERVABLE": ((), {"expr": "rec[-1]"}),
        "LOGICAL_OBSERVABLE_PART": ((), {"index": 0, "expr": "rec[-1]"}),
        "CCZ": (([0, 1, 2],), {}), "TPP": (("X0*Z1",), {}), "TPP_INV": (("X0*Z1",), {}), "SPP": (("X0*Z1",), {}),
        "SPP_INV": (("X0*Z1",), {}), "FEEDBACK": ((2,), {"rec": -1, "pauli": "X"}),
        "OUTPUT_QUBITS": ((), {"name": 'tag="n"', "qudits": [0, 2]}), "DECISION": ((), {"index": 0, "rec": "rec[-1]"}),
        "PAULI_EXPECTATION": ((), {"index": 0, "pauli": "X0*Z1", "expr": "rec[-1]"}),
        "I_ERROR": ((), {"qudits": [0, 1], "args": [0.1, 0.2]}), "II_ERROR": ((), {"qudits": [0, 1], "args": []}),
        "SWEEP": ((0,), {"index": 1, "pauli": "X"}),
    })
    return calls


def _takes_a_tag(q):
    """The calls that add_gate accepts with a tag at this q."""
    accepted = {}
    for name, (args, kwargs) in _calls(q).items():
        circuit = Circuit(3, q)
        circuit.add_gate("M", 0)
        try:
            circuit.add_gate(name, *args, tag="t", **dict(kwargs))
        except ValueError:
            continue
        accepted[name] = (args, kwargs)
    return accepted


def _back(circuit, folder):
    write_circuit(circuit, "c.chp", directory=str(folder))
    return read_circuit(str(folder / "c.chp"))


def _facts(circuit):
    return [(op.name, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


@pytest.mark.parametrize("q", [2, 3])
def test_every_tagged_gate_reads_back(q, tmp_path):
    calls = _takes_a_tag(q)
    assert {"CCZ", "TPP", "SPP", "OUTPUT_QUBITS", "DECISION", "I_ERROR", "DETECTOR", "SWEEP", "H"} <= set(calls) or q != 2
    assert {"TPP", "SPP", "FEEDBACK", "OUTPUT_QUBITS", "DECISION", "H"} <= set(calls)
    for name, (args, kwargs) in calls.items():
        for tag in TAGS:
            circuit = Circuit(3, q)
            circuit.add_gate("M", 0)
            circuit.add_gate(name, *args, tag=tag, **dict(kwargs))
            assert circuit.operations[-1].tag == tag, name        # "" leaves no tag
            again = _back(circuit, tmp_path)
            assert _facts(again) == _facts(circuit), (name, tag)


@pytest.mark.parametrize("q", [2, 3])
def test_nothing_changes_with_tags_off(q, tmp_path, monkeypatch):
    circuit = Circuit(3, q)
    circuit.add_gate("M", 0)
    for name, (args, kwargs) in _takes_a_tag(q).items():
        circuit.add_gate(name, *args, **dict(kwargs))
    on = write_circuit(circuit, "on.chp", directory=str(tmp_path))
    monkeypatch.setattr(gatedata, "_TAGS", False)
    off = write_circuit(circuit, "off.chp", directory=str(tmp_path))
    assert open(on, encoding="utf-8").read() == open(off, encoding="utf-8").read()
    # A tag on these lines is refused as it was.
    for line in ('DECISION 0 rec[-1] tag="a"', 'OUTPUT_QUBITS out 0 tag="a"', 'I_ERROR 0 args="0.1" tag="a"'):
        path = tmp_path / "bad.chp"
        path.write_text(f"#\nd {q} qudits=3\nM 0\n{line}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="expected"):
            read_circuit(str(path))


@pytest.mark.parametrize("native", (True, False))
def test_no_tag_is_read_from_a_comment(native, tmp_path, monkeypatch):
    if not native:
        monkeypatch.setattr(_backend, "_native", lambda: None)
    path = tmp_path / "c.chp"
    for line, params in (('n 1 # see tag="a"', {}), ('n 1 # c tag="a" x=1', {}), ('n 1 tag="b" # see tag="a"', {"tag": "b"}),
                         ('n 1 #tag="a"', {}), ('n tag="a"', {"tag": "a", "qudits": ()}), ('#n 1 tag="a # b"', {"name": "#n", "tag": "a # b"})):
        path.write_text(f"#\nd 2 qudits=3\nOUTPUT_QUBITS {line}\n", encoding="utf-8")
        assert read_circuit(str(path)).operations[0].params == {"name": "n", "qudits": (1,), **params}, line


@pytest.mark.parametrize("name, args", [("H", (0,)), ("TPP", ("X0*Z1",))])
def test_a_line_break_in_a_tag_is_refused(name, args, tmp_path):
    circuit = Circuit(2, 3)
    circuit.add_gate(name, *args, tag="two\nlines")
    with pytest.raises(ValueError, match="line break"):
        write_circuit(circuit, "c.chp", directory=str(tmp_path))


@pytest.mark.parametrize("q", [2, 3, 2147483629])
def test_every_tag_is_written_from_the_arrays_and_their_loops(q, tmp_path, monkeypatch):
    """Without a read of `operations`, so that the writer gets the arrays, and as the writer in Python does it."""
    def made(times):
        circuit = Circuit(3, q)
        circuit.add_gate("M", 0)
        for name, (args, kwargs) in _takes_a_tag(q).items():
            for tag in TAGS:
                circuit.add_gate(name, *args, tag=tag, **dict(kwargs))
        return circuit * times

    written = []
    write_native = circuit_io._write_native
    monkeypatch.setattr(circuit_io, "_write_native", lambda *args: written.append(write_native(*args)) or written[-1])
    for times in (1, 60):
        circuit = made(times)
        path = write_circuit(circuit, "c.chp", directory=str(tmp_path))
        if _backend._native() is not None:
            assert type(circuit.__dict__["operations"]) is not list
        assert (written[-1] is None) == (_backend._native() is None)
        text = open(path, encoding="utf-8").read()
        again = read_circuit(path)
        listed = made(times)
        want = [(op.name, op.tag) for op in listed.operations]
        assert [(op.name, op.tag) for op in again.operations] == want
        with monkeypatch.context() as patch:
            patch.setattr(circuit_io, "_write_native", lambda *args: None)
            assert open(write_circuit(listed, "l.chp", directory=str(tmp_path)), encoding="utf-8").read() == text
        assert _facts(again) == _facts(listed)
