"""`python -m sdim sample` finds the measurements of a circuit without making its instructions, and writes the same files."""
import random

import pytest

from sdim import Circuit, _backend, _cli_shots, write_circuit
from sdim.__main__ import main
from sdim.circuit import _OperationStore

TEXTS = {
    "loops": "R 0 1\nREPEAT 30 {\nH 0\nCX 0 1\nDEPOLARIZE2(0.1) 0 1\nMR 1\nMX 0\nR 1\n}\nM 0 1\n",
    "no resets": "H 0\nCX 0 1\nDEPOLARIZE1(0.1) 0 1\nM 0 1\n",
    "no records": "R 0\nH 0\n",
    "no gates": "",
    "unused": "REPEAT 2 {\nMR 0\nTICK\n}\nQUBIT_COORDS(1) 0\nDETECTOR rec[-1]\n",
    "sweep": "R 0 1\nCX sweep[0] 0\nM 0\nMR 1\n",
    "feedback": "R 0 1\nH 0\nM 0\nCX rec[-1] 1\nMR 1\nM 1\n",
}


def written(tmp_path, *args) -> tuple:
    out = tmp_path / "out"
    out.unlink(missing_ok=True)
    code = main(["sample", *map(str, args), "--out", str(out)])
    return code, out.read_bytes() if out.exists() else None


@pytest.mark.parametrize("q", [2, 3, 257])
@pytest.mark.parametrize("name", TEXTS)
def test_files_equal_those_of_the_instructions(name, q, tmp_path, monkeypatch):
    path = tmp_path / "c.stim"
    path.write_text(TEXTS[name])
    formats = ("01", "b8", "dets", "ptb64") if q == 2 else ("01", "dets")
    calls = [("--in", path, "--dimension", q, "--shots", shots, "--seed", 7, "--out_format", fmt)
             for shots in (0, 64, 1024) for fmt in formats]
    got = [written(tmp_path, *call) for call in calls]
    monkeypatch.setattr(_cli_shots, "_records_of", lambda circuit: None)
    assert got == [written(tmp_path, *call) for call in calls]
    assert got[0][0] == 0 or name in ("sweep", "feedback")


def test_files_of_chp(tmp_path, monkeypatch):
    rng = random.Random(3)
    for q in 2, 3, 4, 6, 65537:
        c = Circuit(3, q)
        for _ in range(60):
            gate = rng.choice(["H", "P", "CNOT", "M", "RESET", "M_X", "N1"])
            qudits = rng.sample(range(3), 2 if gate == "CNOT" else 1)
            c.add_gate(gate, *qudits, **({"prob": 0.2, "noise_channel": "d"} if gate == "N1" else {}))
        path = tmp_path / "c.chp"
        write_circuit(c, str(path))
        call = "--in", path, "--shots", 200, "--seed", 11, "--out_format", "dets"
        got = written(tmp_path, *call)
        with monkeypatch.context() as patch:
            patch.setattr(_cli_shots, "_records_of", lambda circuit: None)
            assert got == written(tmp_path, *call) and got[0] == 0


def test_refusals_stay(tmp_path, capsys, monkeypatch):
    path = tmp_path / "c.stim"
    path.write_text("H 0\nT 0\nM 0\n")
    told = []
    for way in _cli_shots._records_of, lambda circuit: None:
        monkeypatch.setattr(_cli_shots, "_records_of", way)
        told.append((written(tmp_path, "--in", path, "--shots", 3), capsys.readouterr().err))
    assert told[0] == told[1] and told[0][0][0] != 0


@pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")
def test_no_instruction_is_made(tmp_path, monkeypatch):
    path = tmp_path / "c.stim"
    path.write_text(TEXTS["loops"])
    monkeypatch.setattr(_cli_shots, "_gate_ids", lambda circuit: pytest.fail("the instructions are made"))
    monkeypatch.setattr(_OperationStore, "materialize", lambda *args: pytest.fail("the instructions are made"))
    assert written(tmp_path, "--in", path, "--shots", 100)[0] == 0
